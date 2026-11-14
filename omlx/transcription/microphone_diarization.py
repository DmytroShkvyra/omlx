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
"""
import asyncio
import contextlib
import json
import re
from pathlib import Path
import tempfile
import time
import wave

from .diarization import DEFAULT_MAX_TOKENS, transcription_events
from .streaming_saa import StreamingSpeakerSession
from .speech_boundary import SpeechBoundary

SAMPLE_RATE = 16000
BYTES_PER_SECOND = SAMPLE_RATE * 2
PREVIEW_SECONDS = 15
TRANSLATION_SECONDS = 4
TRANSLATION_SILENCE_SECONDS = .6
# A preview chunk is cut at the quietest 20 ms frame inside its last
# QUIET_SEARCH_SECONDS, so words are not split between chunks. Shorter
# windows are decoded whole.
QUIET_SEARCH_SECONDS = 2
MIN_CUT_WINDOW_SECONDS = 4
# Nemotron rejects audio shorter than one STFT hop; ignore crumbs this small.
MIN_DECODE_BYTES = BYTES_PER_SECOND // 10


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
                                 nonverbal=False):
    if translate:
        from .translation import translation_options
        translation_model, translation_context = translation_options(translation_model, translation_context)
    recording = PCMRecording(directory, max_bytes)
    boundary = SpeechBoundary(SAMPLE_RATE, TRANSLATION_SECONDS, TRANSLATION_SILENCE_SECONDS) if translate else None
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

    async def decode(start, size, prefix, report_seconds, session=None):
        """One model pass over audio bytes [start, size); partials include prefix."""
        snapshot = asyncio.create_task(asyncio.to_thread(recording.snapshot, size, start))
        try:
            path = await asyncio.shield(snapshot)
        except asyncio.CancelledError:
            path = await snapshot
            Path(path).unlink(missing_ok=True)
            raise
        events = transcription_events(engine, path, model, DEFAULT_MAX_TOKENS, language, None,
                                      diarize=diarize, translate=translate, target_language=target_language,
                                      translation_model=translation_model, translation_context=translation_context,
                                      **({'visual': visual} if visual is not None else {}),
                                      **({'speaker_session': session} if session is not None else {}),
                                      **({'nonverbal': True} if nonverbal else {}))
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
                    if time.monotonic() - sent_at >= 0.2:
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

    async def process():
        # Visual timing maps frames onto session time, so it keeps the
        # whole-recording pass. Everything else previews incrementally.
        incremental = visual is None
        # Plain ASR has no cross-chunk state (Nemotron ASR already decodes
        # independent 30 s windows), so its final result reuses the chunks.
        reuse_chunks = incremental and not diarize and not translate
        committed_size = 0
        committed_text = ''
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
                    tail = await decode(committed_size, size, committed_text, size / BYTES_PER_SECOND)
                    committed_text = appended(committed_text, tail['text'])
                committed_size = size
                if recording.size != size:
                    continue  # more audio arrived before Stop was processed
                await websocket.send_json({'type': 'transcript.done', 'text': committed_text,
                    'segments': [], 'provisional': False,
                    'source_text': committed_text, 'source_segments': [],
                    'diarize': diarize, 'translate': translate, 'target_language': None,
                    'translation_model': None, 'audio_bytes': size, 'audio_seconds': size / BYTES_PER_SECOND,
                    'speaker_scope': None, 'timestamps': False})
                return

            if not stopping and incremental:
                # SpeechBoundary already schedules translation previews at pauses;
                # fixed-interval previews pick the nearest pause themselves.
                end = size if boundary is not None else await asyncio.to_thread(
                    recording.quiet_cut, committed_size, size)
                if boundary is not None:
                    boundary.snapshot_started(end)
                await websocket.send_json({'type': 'status', 'detail': status_detail(),
                    'trigger': due, 'audio_seconds': end / BYTES_PER_SECOND})
                chunk = await decode(committed_size, end, committed_text, end / BYTES_PER_SECOND,
                                     session=speaker_session)
                committed_text = appended(committed_text, chunk['text'])
                committed_size = last_size = end
                await websocket.send_json({'type': 'transcript.partial', 'text': committed_text,
                    'provisional': True, 'audio_seconds': end / BYTES_PER_SECOND})
            else:
                # Whole-recording pass: the final result, or a visual preview.
                if size != full_size or (visual is not None and visual.version != last_visual_version):
                    if boundary is not None:
                        boundary.snapshot_started(size)
                    await websocket.send_json({'type': 'status', 'detail': status_detail(),
                        'trigger': 'stop' if stopping else due, 'audio_seconds': size / BYTES_PER_SECOND})
                    result = await decode(0, size, '', size / BYTES_PER_SECOND)
                    last_size = full_size = size
                    if visual is not None:
                        last_visual_version = result.get('visual', {}).get('processed_version', -1)
                if (stopping and recording.size == full_size and not (visual is not None and
                        (visual.pending or visual.version != last_visual_version))):
                    await websocket.send_json({'type': 'transcript.done', 'text': result['text'],
                        'segments': result.get('segments', []), 'provisional': False,
                        'source_text': result.get('source_text', ''),
                        'source_segments': result.get('source_segments', []),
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
            'nonverbal': nonverbal,
            'target_language': target_language if translate else None,
            'sample_rate': SAMPLE_RATE,
            'preview_seconds': TRANSLATION_SECONDS if translate else PREVIEW_SECONDS,
            'silence_seconds': TRANSLATION_SILENCE_SECONDS if translate else None})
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
