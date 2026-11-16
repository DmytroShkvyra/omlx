# SPDX-License-Identifier: Apache-2.0
# Fork modification: migrated meeting transcription features from the local prototype.
"""PCM microphone diarization and translation with incremental previews and a final pass.

Fork fix (#preview-slowdown): previews used to snapshot the WHOLE recording
on every tick and re-run Nemotron (audio encoder, prefill and the full
decode, plus translation of every turn) over it. Each preview therefore cost
O(recording length) and the session slowed down steadily the longer it ran.
Previews now decode only the audio added since the previous preview, cut at
a pause, and append the result to the already committed text. The final pass
after Stop still covers the whole recording where cross-chunk consistency
matters (speaker IDs, translation); plain ASR reuses the committed chunks.

Fork modification (#sentence-commit): every non-visual session is scheduled
by SpeechBoundary, whose pause length and loudness adapt to the speaker and
room. Text is committed only at a confirmed sentence end. A window decoded
on its own always looks finished (the model closes it with a period), so a
preview stays provisional until the next preview decodes the same audio plus
the new audio: if the earlier window's last word is still followed by
sentence-final punctuation, that boundary is real and the text up to it is
committed; otherwise the window keeps growing. After MAX_PENDING_SECONDS
the window is cut at the previous preview's pause even without a sentence
end, so re-decoding stays bounded. Provisional text is always shown.

Measured on two real recordings (5 min each) against the whole-recording
transcript: 44-65 % of commit boundaries fall on a sentence end, versus
24-26 % with the earlier fixed 0.6 s pause (a sentence end is ~6 % of words).
"""
import asyncio
import contextlib
import difflib
import json
import re
from pathlib import Path
import tempfile
import time
import wave

from .diarization import DEFAULT_MAX_TOKENS, token_budget, transcription_events
from .nonverbal import annotate, split_raw
from .recordings import store as store_recording
from .streaming_saa import StreamingSpeakerSession
from .speech_boundary import SpeechBoundary

SAMPLE_RATE = 16000
BYTES_PER_SECOND = SAMPLE_RATE * 2
PREVIEW_SECONDS = 15  # visual sessions without translation (whole-recording passes)
LIVE_MAX_SECONDS = 8  # continuous speech without a pause still previews this often
MAX_PENDING_SECONDS = 25  # an unfinished sentence is committed anyway after this much audio
TRANSLATION_SECONDS = 4
TRANSLATION_SILENCE_SECONDS = .6
# A preview chunk is cut at the quietest 20 ms frame inside its last
# QUIET_SEARCH_SECONDS, so words are not split between chunks. Shorter
# windows are decoded whole.
QUIET_SEARCH_SECONDS = 2
MIN_CUT_WINDOW_SECONDS = 4
# Nemotron rejects audio shorter than one STFT hop; ignore crumbs this small.
MIN_DECODE_BYTES = BYTES_PER_SECOND // 10
# Trailing [сміх]-style marks, inline-code raw tags and closing quotes/brackets
# do not hide a sentence end.
_CODE = chr(96)
_TRAILING_MARKS = re.compile(r'(?:\s|\[[^\[\]\n]{1,40}\]|' + _CODE + '[^' + _CODE + r'\n]{1,60}' + _CODE + ')+$')
_SENTENCE_END = re.compile(r'[.!?…]["»”’)\]]*$')


_HEADING = re.compile(r'\*\*Мовець \d+[^*\n]*:\*\*')
_SKIP = re.compile(r'\*\*Мовець \d+[^*\n]*:\*\*|\[[^\[\]\n]{1,40}\]|' + _CODE + '[^' + _CODE + r'\n]{1,60}' + _CODE)
_WORD = re.compile(r"[\w'’-]+")
_END_PUNCT = re.compile(r'^[^\w]*?[.!?…]["»”’)\]]*')


def ends_sentence(text):
    return bool(_SENTENCE_END.search(_TRAILING_MARKS.sub('', text or '')))


def _words(text):
    """[(lowercase word, start, end)] ignoring speaker headings and marks."""
    masked = _SKIP.sub(lambda m: ' ' * len(m[0]), text)
    return [(m[0].lower(), m.start(), m.end()) for m in _WORD.finditer(masked)]


def confirmed_split(previous, current, require_end=True):
    """Character index in current where previous's audio ends at a sentence end, else None.

    previous: text of window [start, e1); current: text of [start, e2), e2 > e1.
    The boundary is confirmed when previous's last word, aligned in current,
    is followed there by sentence-final punctuation and by more words.
    require_end=False returns that position even without punctuation."""
    old, new = _words(previous), _words(current)
    if len(old) < 2 or len(new) <= len(old) // 2:
        return None
    matcher = difflib.SequenceMatcher(a=[w for w, _, _ in old], b=[w for w, _, _ in new], autojunk=False)
    pairs = [(block.a + k, block.b + k) for block in matcher.get_matching_blocks() for k in range(block.size)]
    if len(pairs) < 0.7 * len(old):
        return None  # the two decodes disagree too much to trust any boundary
    tail = [(i, j) for i, j in pairs if i >= len(old) - 2]
    if not tail:
        return None
    i, j = tail[-1]
    if i != len(old) - 1:
        j += len(old) - 1 - i  # previous's last word was transcribed differently
    if j >= len(new) - 1:
        return None  # nothing after it yet: the sentence end is not confirmed
    gap = current[new[j][2]:new[j + 1][1]]
    match = _END_PUNCT.match(gap)
    if not match or _HEADING.search(gap[:match.end()]):
        if require_end:
            return None
        trailing = re.match(r'[^\w*\[\n' + _CODE + ']*', gap)  # keep commas/punctuation with the word
        return new[j][2] + trailing.end()
    return new[j][2] + match.end()


def join_raw(*parts):
    return ' '.join(part.strip() for part in parts if part and part.strip())


def split_turn(text, index):
    """Split readable text; a remainder continuing a speaker turn keeps its heading."""
    head, rest = text[:index], text[index:]
    headings = _HEADING.findall(head)
    if headings and rest.strip() and not _HEADING.match(rest.strip()):
        rest = headings[-1] + ' ' + rest.strip()
    return head.rstrip(), rest.strip()


class PCMRecording:
    """Bounded disk spool; each inference gets an immutable WAV prefix."""
    def __init__(self, directory, max_bytes):
        self.directory = Path(directory)
        self.path = self.directory / 'microphone.pcm'
        self.file = self.path.open('wb', buffering=0)
        self.max_bytes = max_bytes
        self.size = 0

    def append(self, data):
        if len(data) % 2:
            raise ValueError('PCM16 потребує парної кількості байтів.')
        if self.size + len(data) > self.max_bytes:
            raise ValueError('Досягнуто ліміт запису мікрофона. Зупиніть запис і почніть новий.')
        # Unbuffered writes can be short on a shared filesystem. Count only
        # a fully written packet so Stop/snapshot never sees a missing tail.
        remaining = memoryview(data)
        while remaining:
            written = self.file.write(remaining)
            if not written:
                raise RuntimeError('Не вдалося зберегти аудіобуфер мікрофона.')
            remaining = remaining[written:]
        self.size += len(data)

    def read(self, start, end):
        with self.path.open('rb') as source:
            source.seek(start)
            data = source.read(end - start)
        if len(data) != end - start:
            raise RuntimeError('Не вдалося прочитати повний запис мікрофона.')
        return data

    def quiet_cut(self, start, end):
        """Return an even byte offset in (start, end] that falls in a pause."""
        if end - start < MIN_CUT_WINDOW_SECONDS * BYTES_PER_SECOND:
            return end
        import numpy as np
        search_start = end - QUIET_SEARCH_SECONDS * BYTES_PER_SECOND
        samples = np.frombuffer(self.read(search_start, end), dtype='<i2').astype(np.float64)
        frame = SAMPLE_RATE // 50
        count = len(samples) // frame
        if count == 0:
            return end
        energy = (samples[:count * frame].reshape(count, frame) ** 2).mean(axis=1)
        # Latest of the quietest frames keeps the carried-over tail short.
        quietest = count - 1 - int(np.argmin(energy[::-1]))
        cut = search_start + (quietest * frame + frame // 2) * 2
        return min(end, max(start + 2, cut))

    def snapshot(self, size, start=0):
        with tempfile.NamedTemporaryFile(dir=self.directory, suffix='.wav', delete=False) as tmp:
            path = tmp.name
        try:
            with self.path.open('rb') as source, wave.open(path, 'wb') as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(SAMPLE_RATE)
                source.seek(start)
                remaining = size - start
                while remaining:
                    chunk = source.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise RuntimeError('Не вдалося прочитати повний запис мікрофона.')
                    out.writeframesraw(chunk)
                    remaining -= len(chunk)
            return path
        except BaseException:
            Path(path).unlink(missing_ok=True)
            raise

    def close(self):
        self.file.close()


async def run_microphone_session(websocket, engine, model, directory, max_bytes, language=None,
                                 diarize=True, translate=False, target_language="Ukrainian",
                                 translation_model=None, translation_context='', visual=None,
                                 sounds=False, styles=False, raw_tags=False, nonverbal=False):
    sounds, styles = sounds or nonverbal, styles or nonverbal
    if translate:
        from .translation import translation_options
        translation_model, translation_context = translation_options(translation_model, translation_context)
    recording = PCMRecording(directory, max_bytes)
    # Visual sessions without translation keep fixed-interval whole-recording passes.
    boundary = (SpeechBoundary(SAMPLE_RATE, TRANSLATION_SECONDS if translate else LIVE_MAX_SECONDS,
                               TRANSLATION_SILENCE_SECONDS)
                if translate or visual is None else None)
    marks = {'sounds': sounds, 'styles': styles, 'raw_tags': raw_tags}
    changed = asyncio.Event()
    stopping = False
    client_gone = False
    receiver_error = None
    processor = None

    async def receive():
        nonlocal stopping, client_gone, receiver_error
        try:
            while not stopping:
                message = await websocket.receive()
                if message.get('type') == 'websocket.disconnect':
                    client_gone = True
                    return
                if message.get('bytes') is not None:
                    data = message['bytes']
                    if len(data) > 1024 * 1024:
                        raise ValueError('Завеликий пакет аудіо; максимум 1 МіБ.')
                    recording.append(data)
                    if boundary is not None:
                        boundary.feed(data)
                    changed.set()
                elif message.get('text'):
                    value = json.loads(message['text'])
                    if isinstance(value, dict) and value.get('type') == 'visual.frame' and visual is not None:
                        # Bound the frame timeline to audio already received in this session.
                        frame = value.get('frame')
                        if not isinstance(frame, dict):
                            raise ValueError('Некоректний кадр.')
                        if frame.get('time') is not None and frame['time'] > recording.size / BYTES_PER_SECOND + 2:
                            raise ValueError('Час кадру поза аудіозаписом.')
                        visual.enqueue(frame)
                        changed.set()
                    if isinstance(value, dict) and value.get('type') == 'visual.labels' and visual is not None:
                        visual.update_labels(value.get('labels'))
                        changed.set()
                    if isinstance(value, dict) and value.get('type') == 'stop':
                        expected = value.get('audio_bytes')
                        if expected is not None and (type(expected) is not int or expected != recording.size):
                            raise ValueError('Отримано не весь аудіобуфер мікрофона; фіналізацію зупинено.')
                        stopping = True
                        await websocket.send_json({'type': 'status',
                            'detail': 'Увесь аудіобуфер отримано. Завершую обробку запису…',
                            'audio_bytes': recording.size,
                            'audio_seconds': recording.size / BYTES_PER_SECOND})
                        return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            receiver_error = str(exc)
        finally:
            changed.set()
            if (client_gone or receiver_error) and processor is not None:
                processor.cancel()

    def status_detail():
        if stopping:
            if translate and diarize:
                return f'Мікрофон вимкнено. Узгоджую мовців та фіналізую переклад ({target_language}) у всьому записі…'
            if translate:
                return f'Мікрофон вимкнено. Фіналізую переклад ({target_language}) у всьому записі…'
            if diarize:
                return 'Мікрофон вимкнено. Узгоджую мовців у всьому записі…'
            return 'Мікрофон вимкнено. Фіналізую транскрипцію…'
        if translate and diarize:
            return f'Діаризація та переклад ({target_language}): аналізую нову частину запису; текст оновлюється.'
        if translate:
            return f'Переклад ({target_language}): аналізую нову частину запису; текст оновлюється.'
        if diarize:
            return 'Діаризація: аналізую нову частину запису; номери мовців зберігаються протягом запису.'
        return 'Аналізую нову частину запису…'

    separator = '\n\n' if diarize else ('\n' if translate else ' ')

    def joined(*parts):
        return separator.join(part.strip() for part in parts if part and part.strip())

    heading = re.compile(r'\*\*Мовець (\d+):\*\*')

    def appended(committed, chunk):
        """Append a chunk; a turn continuing across the boundary keeps one heading."""
        chunk = chunk.strip()
        if diarize and not translate and committed and chunk:
            previous = heading.findall(committed)
            first = heading.match(chunk)
            if previous and first and first[1] == previous[-1]:
                return committed.rstrip() + ' ' + chunk[first.end():].strip()
        return joined(committed, chunk)

    # One Sortformer state for the whole recording keeps speaker numbers stable
    # across incremental previews. Visual sessions keep whole-recording passes.
    speaker_session = StreamingSpeakerSession() if diarize and visual is None else None

    async def decode(start, size, prefix, report_seconds, session=None, stream_partials=True, donor=None):
        """One model pass over audio bytes [start, size); partials include prefix."""
        snapshot = asyncio.create_task(asyncio.to_thread(recording.snapshot, size, start))
        try:
            path = await asyncio.shield(snapshot)
        except asyncio.CancelledError:
            path = await snapshot
            Path(path).unlink(missing_ok=True)
            raise
        # Bounded by the window length: a looping decode must not stall the session.
        budget = token_budget((size - start) / BYTES_PER_SECOND)
        events = transcription_events(engine, path, model, budget, language, None,
                                      diarize=diarize, translate=translate, target_language=target_language,
                                      translation_model=translation_model, translation_context=translation_context,
                                      **({'visual': visual} if visual is not None else {}),
                                      **({'speaker_session': session} if session is not None else {}),
                                      **({'mark_donor': donor} if donor else {}),
                                      **{k: v for k, v in marks.items() if v})
        text = ''
        sent_at = 0
        result = None
        try:
            async for event in events:
                payload = json.loads(event.removeprefix('data: '))
                if payload['type'] == 'transcript.status':
                    await websocket.send_json({'type': 'status', 'detail': payload['message']})
                if payload['type'] == 'transcript.visual':
                    await websocket.send_json({'type': 'visual.context', 'visual': payload['visual']})
                if payload['type'] == 'error':
                    raise RuntimeError(payload['error']['message'])
                if payload['type'] == 'transcript.text.delta':
                    text += payload['delta']
                    if stream_partials and time.monotonic() - sent_at >= 0.2:
                        await websocket.send_json({'type': 'transcript.partial', 'text': joined(prefix, text),
                            'provisional': True, 'audio_seconds': report_seconds})
                        sent_at = time.monotonic()
                elif payload['type'] == 'transcript.text.done':
                    result = payload
        finally:
            await events.aclose()
        if result is None:
            raise RuntimeError('Обробка завершилася без повного результату.')
        return result

    async def keep_recording(size):
        """Keep the session audio for later voice synthesis; None if that fails."""
        wav = None
        try:
            wav = await asyncio.to_thread(recording.snapshot, size)
            return await asyncio.to_thread(store_recording, wav, True)
        except Exception:
            if wav is not None:
                Path(wav).unlink(missing_ok=True)
            return None

    async def process():
        # Visual timing maps frames onto session time, so it keeps the
        # whole-recording pass. Everything else previews incrementally.
        incremental = visual is None
        # Plain ASR has no cross-chunk state (Nemotron ASR already decodes
        # independent 30 s windows), so its final result reuses the chunks.
        reuse_chunks = incremental and not diarize and not translate
        committed_size = 0
        committed_text = ''
        # Provisional window [committed_size, pending_end) and its text: the
        # sentence end is not confirmed yet, so it is decoded again next time.
        pending_text, pending_end = '', 0
        # Original-language text of the pending window. Sentence ends are
        # confirmed on it: re-translations of a growing window differ too much
        # to align, so comparing translations never confirmed a boundary.
        pending_source = ''
        # Raw model text (speaker + event/style tokens) of the committed audio and
        # of the pending window. Marks survive re-decodes by being merged from
        # the earlier decode (mark_donor), and feed the final pass and TTS metadata.
        committed_model, pending_model = '', ''
        speaker_checkpoint = None  # streaming speaker state for decodes starting at committed_size
        last_size = 0  # scheduling: audio covered by the latest preview
        full_size = -1  # audio covered by the latest whole-recording pass
        last_visual_version = -1
        result = None
        while True:
            await changed.wait()
            changed.clear()
            due = boundary.due(recording.size) if boundary is not None else (
                'interval' if recording.size - last_size >= PREVIEW_SECONDS * BYTES_PER_SECOND else None)
            if not stopping and not due:
                continue
            if recording.size == 0 and stopping:
                await websocket.send_json({'type': 'transcript.done', 'text': '', 'segments': [],
                    'provisional': False, 'audio_bytes': 0, 'audio_seconds': 0})
                return
            size = recording.size

            if stopping and reuse_chunks:
                await websocket.send_json({'type': 'status', 'detail': status_detail(),
                    'trigger': 'stop', 'audio_seconds': size / BYTES_PER_SECOND})
                if size - committed_size >= MIN_DECODE_BYTES:
                    tail = await decode(committed_size, size, committed_text, size / BYTES_PER_SECOND,
                                        donor=pending_model)
                    committed_text = appended(committed_text, tail['text'] if tail['text'].strip() else pending_text)
                    committed_model = join_raw(committed_model, tail.get('model_text') or pending_model)
                elif pending_text:
                    committed_text = appended(committed_text, pending_text)
                    committed_model = join_raw(committed_model, pending_model)
                committed_size, pending_text, pending_model = size, '', ''
                if recording.size != size:
                    continue  # more audio arrived before Stop was processed
                audio_id = await keep_recording(size)
                await websocket.send_json({'type': 'transcript.done', 'text': committed_text,
                    **({'audio_id': audio_id} if audio_id else {}),
                    'model_text': committed_model, 'annotations': annotate(committed_model, False),
                    'segments': [], 'provisional': False,
                    'source_text': committed_text, 'source_segments': [],
                    'diarize': diarize, 'translate': translate, 'target_language': None,
                    'translation_model': None, 'audio_bytes': size, 'audio_seconds': size / BYTES_PER_SECOND,
                    'speaker_scope': None, 'timestamps': False})
                return

            if not stopping and incremental:
                # A pause trigger already ends in silence; continuous speech is
                # cut at the quietest point near the end of the window.
                end = size if due == 'silence' else await asyncio.to_thread(
                    recording.quiet_cut, committed_size, size)
                boundary.snapshot_started(end)
                await websocket.send_json({'type': 'status', 'detail': status_detail(),
                    'trigger': due, 'audio_seconds': end / BYTES_PER_SECOND})
                if speaker_session is not None:
                    if speaker_checkpoint is None:
                        speaker_checkpoint = speaker_session.checkpoint()
                    else:
                        speaker_session.restore(speaker_checkpoint)  # re-decoding from committed_size
                # While re-decoding an unfinished sentence keep showing it
                # instead of letting a restarted decode shrink the preview.
                chunk = await decode(committed_size, end, committed_text, end / BYTES_PER_SECOND,
                                     session=speaker_session, stream_partials=not pending_text,
                                     donor=pending_model)
                text = chunk['text']
                model_text = chunk.get('model_text') or ''
                source = (chunk.get('source_text') or text) if translate else text
                split = confirmed_split(pending_source, source) if pending_source else None
                if split is None and pending_source and end - committed_size >= MAX_PENDING_SECONDS * BYTES_PER_SECOND:
                    # Too long without a sentence end: cut at the previous pause anyway.
                    split = confirmed_split(pending_source, source, require_end=False)
                if not text.strip() or (split is None and end - committed_size >= MAX_PENDING_SECONDS * BYTES_PER_SECOND):
                    # An empty re-decode must not drop the text shown so far.
                    committed_text = appended(committed_text, text if text.strip() else pending_text)
                    committed_model = join_raw(committed_model, model_text if text.strip() else pending_model)
                    committed_size, pending_text, pending_source, pending_model = end, '', '', ''
                    speaker_checkpoint = None
                elif split is not None:
                    if translate:
                        # The previous preview translated exactly [committed_size,
                        # pending_end); the tail's translation arrives with the next preview.
                        done_text, pending_text = pending_text, ''
                        pending_source = split_turn(source, split)[1]
                    else:
                        done_text, pending_text = split_turn(text, split)
                        pending_source = pending_text
                    committed_text = appended(committed_text, done_text)
                    done_model, pending_model = split_raw(model_text, len(_words(source[:split])))
                    committed_model = join_raw(committed_model, done_model)
                    committed_size, pending_end = pending_end, end
                    if speaker_session is not None:
                        # Speaker state already includes audio up to end (a few seconds
                        # past committed_size; the voices repeat harmlessly). The ASR left
                        # context must end exactly where the next decode starts.
                        left = max(0, committed_size - int(speaker_session.left_seconds * BYTES_PER_SECOND))
                        speaker_session.set_tail_pcm16(await asyncio.to_thread(recording.read, left, committed_size))
                        speaker_checkpoint = speaker_session.checkpoint()
                else:
                    pending_text, pending_source, pending_end = text, source, end
                    pending_model = model_text
                last_size = end
                await websocket.send_json({'type': 'transcript.partial',
                    'text': appended(committed_text, pending_text) if pending_text else committed_text,
                    'provisional': True, 'audio_seconds': end / BYTES_PER_SECOND})
            else:
                # Whole-recording pass: the final result, or a visual preview.
                if size != full_size or (visual is not None and visual.version != last_visual_version):
                    if boundary is not None:
                        boundary.snapshot_started(size)
                    await websocket.send_json({'type': 'status', 'detail': status_detail(),
                        'trigger': 'stop' if stopping else due, 'audio_seconds': size / BYTES_PER_SECOND})
                    # Marks the live previews (or the previous visual pass) found are
                    # kept where the whole-recording decode drops them.
                    donor = join_raw(committed_model, pending_model) if incremental else (
                        (result or {}).get('model_text'))
                    result = await decode(0, size, '', size / BYTES_PER_SECOND, donor=donor)
                    last_size = full_size = size
                    if visual is not None:
                        last_visual_version = result.get('visual', {}).get('processed_version', -1)
                if (stopping and recording.size == full_size and not (visual is not None and
                        (visual.pending or visual.version != last_visual_version))):
                    audio_id = await keep_recording(full_size)
                    await websocket.send_json({'type': 'transcript.done', 'text': result['text'],
                        **({'audio_id': audio_id} if audio_id else {}),
                        'segments': result.get('segments', []), 'provisional': False,
                        'source_text': result.get('source_text', ''),
                        'source_segments': result.get('source_segments', []),
                        **{k: result[k] for k in ('model_text', 'annotations', 'translation_annotations')
                           if k in result},
                        'diarize': diarize, 'translate': translate,
                        'target_language': target_language if translate else None,
                        'translation_model': translation_model if translate else None,
                        'audio_bytes': full_size, 'audio_seconds': full_size / BYTES_PER_SECOND,
                        'speaker_scope': 'recording' if diarize else None, 'timestamps': result.get('timestamps', False),
                        **({k: result[k] for k in ('timestamp_type', 'timing_window_seconds') if k in result}),
                        **({'visual': result.get('visual')} if visual is not None else {})})
                    return
                if stopping:
                    continue
                await websocket.send_json({'type': 'transcript.partial', 'text': result['text'],
                    'provisional': True, 'audio_seconds': last_size / BYTES_PER_SECOND})
            if translate and diarize:
                ready_msg = f'Діаризація та переклад ({target_language}): слухаю. Остаточний результат — після Стоп.'
            elif translate:
                ready_msg = f'Переклад ({target_language}): слухаю. Остаточний результат — після Стоп.'
            elif diarize:
                ready_msg = 'Діаризація: слухаю. Номери мовців зберігаються; після Стоп — остаточна перевірка всього запису.'
            else:
                ready_msg = 'Слухаю…'
            await websocket.send_json({'type': 'status', 'detail': ready_msg})
            if stopping or (boundary.due(recording.size) if boundary is not None else
                    recording.size - last_size >= PREVIEW_SECONDS * BYTES_PER_SECOND):
                changed.set()

    activity = engine._begin_activity('transcribing', detail='Microphone transcription')
    # Fork fix (#session-evict): _begin_activity/_finish_activity already
    # cover this span, but a counter reference-counted independently of the
    # admin-facing activity tracker is a cheaper-to-reason-about belt and
    # braces against the engine pool evicting Nemotron mid-session to admit
    # another model (the next boundary tick would otherwise fail with
    # "Engine not started. Call start() first.").
    begin_diarize = getattr(engine, 'begin_diarize_session', None)
    end_diarize = getattr(engine, 'end_diarize_session', None)
    if callable(begin_diarize):
        begin_diarize()
    receiver = None
    try:
        processor = asyncio.create_task(process())
        receiver = asyncio.create_task(receive())
        await websocket.send_json({'type': 'ready', 'diarization': diarize, 'translation': translate,
            'sounds': sounds, 'styles': styles, 'raw_tags': raw_tags,
            'target_language': target_language if translate else None,
            'sample_rate': SAMPLE_RATE,
            'preview_seconds': (TRANSLATION_SECONDS if translate else LIVE_MAX_SECONDS)
                               if boundary is not None else PREVIEW_SECONDS,
            'silence_seconds': TRANSLATION_SILENCE_SECONDS if boundary is not None else None,
            'adaptive_pause': boundary is not None, 'sentence_commit': visual is None})
        try:
            await processor
        except asyncio.CancelledError:
            if not client_gone and not receiver_error:
                raise
        if receiver_error:
            raise RuntimeError(receiver_error)
    finally:
        if receiver is not None:
            receiver.cancel()
        if processor is not None:
            processor.cancel()
        await asyncio.gather(*(task for task in (receiver, processor) if task is not None), return_exceptions=True)
        recording.close()
        await engine._finish_activity(activity)
        if callable(end_diarize):
            end_diarize()
