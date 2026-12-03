# SPDX-License-Identifier: Apache-2.0
# Fork modification: voice synthesis of a transcription with cloned voices.
"""Speak a transcription again with Higgs Audio v3, one cloned voice per speaker.

Inputs: the stored recording (recordings.py), the transcription's TTS
metadata (model_text + annotations, see nonverbal.annotate) and the loaded
Nemotron STT engine. Steps:

1. Nemotron's Sortformer gives per-speaker activity for the whole recording;
   the chunk-local <spk:N> tags are mapped onto those speaker slots by the
   same word/frame voting as live previews (streaming_saa.speaker_mapping).
2. For every speaker the longest stretch where only that speaker talks
   (3-10 s) becomes the voice reference; Nemotron transcribes it, because a
   reference transcript materially improves cloning.
3. Every turn is rendered with Higgs control tags (nonverbal.higgs_turn) and
   synthesised with its speaker's reference, sentence groups at a time. Parts
   are yielded as they are ready, so there is no length limit.
4. Consistency: every piece is generated separately, so on its own the voice
   wanders between pieces (pitch, accent) and sometimes falls back into the
   reference's language. Each piece is therefore checked by Nemotron and
   regenerated when it is not what was asked; the first good piece of each
   speaker becomes a second, target-language reference for the rest (a fixed
   anchor: chaining every piece to the previous one drifts); and silence and
   loudness are evened out so pieces join with the same pauses and volume.
5. Cache: every accepted piece is kept next to the recording (<id>.speech/),
   keyed by speaker voice and text. Speaking and dubbing share one phrase plan
   (dubbing.plan), so their pieces are the same and a second run, in either
   mode, takes them from the cache instead of generating them again.
"""
import asyncio
import hashlib
import io
import os
import re
import tempfile
from pathlib import Path

import logging

import numpy as np

from .nonverbal import higgs_turn, strip as strip_marks
from .streaming_saa import speaker_mapping

FRAME_SECONDS = 0.08
REFERENCE_MIN_SECONDS, REFERENCE_MAX_SECONDS = 3.0, 10.0
TURN_GAP_SECONDS = 0.45     # between turns (pieces are trimmed of their own silence)
PIECE_GAP_SECONDS = 0.25    # between sentence groups of one turn
TARGET_DB = -16.0           # speech loudness of every piece
ANCHOR_MIN_SECONDS = 2.5
ANCHOR_MIN_WORDS = 8        # short replies ("Гаразд.") are where the language slips most
MAX_ATTEMPTS = 3
GOOD_MATCH = 0.6            # word similarity at which a piece is accepted at once
CODEC_FPS = 25              # Higgs v3 audio frames per second


def frame_budget(piece):
    """Generation cap for a piece: generous for real speech (about 1 s per word plus
    2.5 s), but a reply like "Гаразд." can no longer run on for 20 seconds by
    reading the reference text out again."""
    words = len(re.findall(r'\w+', _TAG.sub(' ', piece)))
    return min(4096, int(CODEC_FPS * (2.5 + 0.9 * words)) + 16)
MAX_PIECE_CHARS = 350
SAMPLE_RATE = 16000
logger = logging.getLogger('omlx.transcription.speech')


def speaker_activity(model, samples):
    """(frames, speakers) Sortformer probabilities at 80 ms for the whole recording."""
    import mlx.core as mx

    perception = model.perception
    encoder = perception.encoder
    factor = encoder._factor
    features = perception.preprocessor(mx.array(np.asarray(samples, dtype=np.float32)))
    cfg = encoder._config
    size = cfg.get('online_inference_length', 500) * factor
    left = max(0, cfg.get('chunk_left_context', 50)) * factor
    right = max(0, cfg.get('chunk_right_context', 50)) * factor
    state = encoder.diarization_model.init_streaming_state()
    total, out = features.shape[-1], []
    for start in range(0, total, size):
        end = min(start + size, total)
        context_start, context_end = max(0, start - left), min(total, end + right)
        count = (end + factor - 1) // factor - (start + factor - 1) // factor
        probs = encoder.diarization_model.streaming_step(
            features[:, :, context_start:context_end], state, central_frames=count * factor,
            feature_length=context_end - context_start, left_context_frames=start - context_start,
        ).reshape(1, count, factor, -1).mean(axis=2)
        mx.eval(probs)
        out.append(np.array(probs[0].astype(mx.float32)))
    return np.concatenate(out, axis=0) if out else np.zeros((0, 8), dtype=np.float32)


def reference_spans(probs, threshold=0.5, *, min_seconds=1.0):
    """{slot: (start_s, end_s)}: the longest stretch where only that slot is active."""
    if probs.shape[0] == 0:
        return {}
    active = probs > threshold
    solo = active & (active.sum(axis=1, keepdims=True) == 1)
    spans = {}
    for slot in range(probs.shape[1]):
        best, run_start = (0, 0), None
        column = np.append(solo[:, slot], False)
        for index, value in enumerate(column):
            if value and run_start is None:
                run_start = index
            elif not value and run_start is not None:
                if index - run_start > best[1] - best[0]:
                    best = (run_start, index)
                run_start = None
        length = (best[1] - best[0]) * FRAME_SECONDS
        if length > 0 and length >= min_seconds:
            start = best[0] * FRAME_SECONDS
            spans[slot] = (start, start + min(length, REFERENCE_MAX_SECONDS))
    return spans


def tidy(audio, sample_rate, target_db=TARGET_DB):
    """Trim leading/trailing silence (keeping 50/100 ms) and set the speech loudness."""
    audio = np.asarray(audio, dtype=np.float32)
    hop = max(1, int(0.01 * sample_rate))
    frames = len(audio) // hop
    if frames == 0:
        return audio
    energy = np.sqrt(np.mean(audio[:frames * hop].reshape(frames, hop) ** 2, axis=1))
    voiced = np.where(energy > 0.01)[0]
    if not len(voiced):
        return audio
    start = max(0, voiced[0] * hop - int(0.05 * sample_rate))
    end = min(len(audio), (voiced[-1] + 1) * hop + int(0.1 * sample_rate))
    speech = np.repeat(energy > 0.01, hop)
    rms = float(np.sqrt(np.mean(audio[:len(speech)][speech] ** 2)))
    audio = audio[start:end]
    peak = float(np.abs(audio).max())
    if rms > 0 and peak > 0:
        audio = audio * min(10 ** (target_db / 20) / rms, 0.97 / peak)
    return audio.astype(np.float32)


_TAG = re.compile(r'<\|[^|]*\|>')
_WORDS = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*")


def spoken_words(text):
    return [w.lower().replace('’', "'") for w in _WORDS.findall(_TAG.sub(' ', text or ''))]


def _latin_share(words):
    letters = ''.join(words)
    return sum('a' <= c <= 'z' for c in letters) / len(letters) if letters else 0.0


def piece_score(expected, heard):
    """0..1: how well the heard words match the requested text; 0 for the wrong alphabet
    (a Ukrainian piece spoken in English, the reference's language)."""
    import difflib
    want, got = spoken_words(expected), spoken_words(heard)
    if not want:
        return 1.0
    if not got:
        return 0.0
    if abs(_latin_share(want) - _latin_share(got)) > 0.5:
        return 0.0
    return difflib.SequenceMatcher(None, want, got, autojunk=False).ratio()


def plausible_seconds(piece):
    """Longest believable duration: longer means the model read something else
    (typically the reference text) instead of, or on top of, the piece."""
    return 1.5 + 0.7 * len(re.findall(r'\w+', _TAG.sub(' ', piece)))


def judge(piece, heard, seconds):
    """Score of one synthesised piece from what Nemotron heard in it (0..1, -1 for a
    run-on). A reply of one or two words is too short for a reliable transcript
    ("Гаразд" comes back as "Хараст"), so there only the alphabet and the length
    are checked."""
    if seconds > plausible_seconds(piece):
        return -1.0
    want, got = spoken_words(piece), spoken_words(heard)
    if len(want) <= 2:
        if not got:
            return 0.5
        if abs(_latin_share(want) - _latin_share(got)) > 0.5 or len(got) > len(want) + 2:
            return 0.0
        return 1.0
    return piece_score(piece, heard)


def split_pieces(text, limit=MAX_PIECE_CHARS):
    """Sentence groups of at most limit characters (control tags travel with their sentence)."""
    sentences = re.findall(r'[^.!?…]+(?:[.!?…]+|$)\s*', text) or [text]
    pieces, current = [], ''
    for sentence in sentences:
        if current and len(current) + len(sentence) > limit:
            pieces.append(current.strip())
            current = ''
        current += sentence
    if current.strip():
        pieces.append(current.strip())
    return pieces


def to_wav_bytes(audio, sample_rate):
    import soundfile as sf
    buffer = io.BytesIO()
    sf.write(buffer, np.asarray(audio, dtype=np.float32), sample_rate, format='WAV', subtype='PCM_16')
    return buffer.getvalue()


class Voices:
    """The cloned voices of one recording's speakers, with checked synthesis.

    prepare() finds every speaker's reference in the recording; speak() renders
    one piece, hears it back with Nemotron and redoes it when it slipped into
    another language or read something else; each speaker's first good longer
    piece becomes a second, target-language reference (the anchor)."""

    def __init__(self, stt_engine, tts_engine, folder, language=None, cache_dir=None, target_language=None,
                 verify_speech=True):
        from omlx.engine_core import get_mlx_executor
        self.stt_engine, self.tts_model = stt_engine, tts_engine._model
        self.folder, self.language = Path(folder), language
        self.verify_speech = verify_speech
        self.omnivoice = getattr(self.tts_model, 'model_type', None) == 'omnivoice'
        self.speech_language = language or 'None'
        if self.omnivoice and target_language:
            from .translation import LANGUAGES
            self.speech_language = LANGUAGES.get(target_language, target_language)
        self.cache_dir, self.cached, self.generated = (Path(cache_dir) if cache_dir else None), 0, 0
        self.loop, self.executor = asyncio.get_running_loop(), get_mlx_executor()
        self.sample_rate = self.tts_model.sample_rate
        self.references, self.anchors, self.ready = {}, {}, {}
        self.mapping, self.spans, self.fallback, self.probs = {}, {}, None, None
        self.tried_anchor, self.retried = set(), 0
        self.check = self.folder / 'check.wav'

    async def prepare(self, samples, meta, speakers):
        """Speaker activity of the whole recording and one reference per speaker in speakers."""
        import soundfile as sf
        from .diarization import ORIGINAL_LANGUAGE_PROMPT
        self.probs = await self.loop.run_in_executor(self.executor, speaker_activity,
                                                     self.stt_engine._model, samples)
        self.spans = reference_spans(self.probs)
        short = not self.spans
        if short:
            self.spans = reference_spans(self.probs, min_seconds=0)
        if not self.spans:
            raise ValueError('Не знайдено фрагмента, де говорить лише один мовець. '
                             'Для клонування голосу потрібне мовлення без накладання голосів.')
        self.fallback = max(self.spans, key=lambda slot: self.spans[slot][1] - self.spans[slot][0])
        if meta.get('diarize'):
            self.mapping = speaker_mapping(meta.get('model_text') or '', self.probs)
        else:
            self.mapping = {None: int(np.argmax(self.probs.sum(axis=0)))}
        slots = self.spans if short else dict.fromkeys(self.slot(speaker) for speaker in speakers)
        for slot in slots:
            start, end = self.spans[slot]
            clip = self.folder / f'speaker-{slot}.wav'
            sf.write(str(clip), samples[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)], SAMPLE_RATE)
            heard = await self.stt_engine.transcribe(str(clip), language=self.language, task='asr',
                                                     prompt=ORIGINAL_LANGUAGE_PROMPT)
            ref_text = strip_marks(heard.get('text') or '').strip() or None
            if short and not spoken_words(ref_text):
                continue
            codes = await self.loop.run_in_executor(self.executor, self._encode_reference, str(clip), ref_text)
            self.references[slot] = (codes, ref_text)
        if short:
            self.spans = {slot: self.spans[slot] for slot in self.references}
            if not self.spans:
                raise ValueError('Не вдалося розпізнати слова в коротких окремих зразках голосу.')
            self.fallback = max(self.spans, key=lambda slot: self.spans[slot][1] - self.spans[slot][0])

    def _encode_reference(self, path, text):
        if self.omnivoice:
            from mlx_audio.tts.models.omnivoice.utils import create_voice_clone_prompt
            return create_voice_clone_prompt(path, tokenizer=self.tts_model.audio_tokenizer, ref_text=text)
        return self.tts_model.encode_reference_audio(path)

    def slot(self, speaker):
        slot = self.mapping.get(speaker, self.fallback)
        return slot if slot in self.spans else self.fallback

    def _render(self, text, refs, seed):
        if self.omnivoice:
            import mlx.core as mx
            mx.random.seed(seed)
            stream = self.tts_model.generate(text=' '.join(_TAG.sub(' ', text).split()),
                                             language=self.speech_language,
                                             ref_tokens=refs[0][0], ref_text=refs[0][1])
        elif len(refs) == 1:
            stream = self.tts_model.generate(text=text, ref_audio_codes=refs[0][0], ref_text=refs[0][1],
                                             temperature=0.8, max_new_tokens=frame_budget(text), seed=seed)
        else:
            stream = self.tts_model.generate(text=text, references=[{'codes': c, 'text': t} for c, t in refs],
                                             temperature=0.8, max_new_tokens=frame_budget(text), seed=seed)
        chunks = [np.asarray(result.audio, dtype=np.float32) for result in stream]
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    async def speak(self, piece, slot):
        """(audio, score): up to MAX_ATTEMPTS seeds, each heard back by Nemotron; the best is kept."""
        import soundfile as sf
        from .diarization import ORIGINAL_LANGUAGE_PROMPT
        plain = [self.references[slot]]
        plans = [plain] * MAX_ATTEMPTS
        if slot in self.anchors:
            # The target-language anchor right before the text keeps the language
            # (short replies came out right 5 of 5 times with it, 0-3 without).
            anchored = plain + [self.anchors[slot]]
            plans = [anchored, anchored, plain]
            wanted, anchor_words = spoken_words(piece), spoken_words(self.anchors[slot][1])
            if wanted and anchor_words[:1] == wanted[:1]:
                # A piece that opens like the anchor ("Гаразд." vs "Гаразд. Тобто…")
                # can be read as the whole anchor again: the anchor goes first
                # then, so the text directly follows the original reference.
                plans = [[self.anchors[slot]] + plain, plain, anchored]
        if len(spoken_words(piece)) <= 2:
            # One-word replies slip most often and cost about a second each.
            plans = plans * 2
        best, best_score = None, -2.0
        for attempt, refs in enumerate(plans):
            audio = tidy(await self.loop.run_in_executor(self.executor, self._render, piece, refs,
                                                         7 + 101 * attempt), self.sample_rate)
            if not self.verify_speech:
                return audio, None
            if not spoken_words(piece):
                return audio, 1.0
            sf.write(str(self.check), audio, self.sample_rate)
            heard = await self.stt_engine.transcribe(str(self.check), language=None, task='asr',
                                                     prompt=ORIGINAL_LANGUAGE_PROMPT)
            score = judge(piece, strip_marks(heard.get('text') or ''), len(audio) / self.sample_rate)
            if score > best_score:
                best, best_score = audio, score
            if score >= GOOD_MATCH:
                break
            self.retried += 1
        return best, best_score

    @staticmethod
    def anchor_worthy(piece):
        return (len(spoken_words(piece)) >= ANCHOR_MIN_WORDS and '<|sfx:' not in piece
                and '<|style:' not in piece)

    def _cache_file(self, piece, slot):
        if self.cache_dir is None:
            return None
        model = getattr(self.tts_model, 'name', None) or type(self.tts_model).__name__
        if self.omnivoice:
            model = f'omnivoice|{model}|{self.speech_language}'
        key = f'{model}|{slot}|{self.spans.get(slot)}|{piece}'
        return self.cache_dir / (hashlib.sha1(key.encode()).hexdigest() + '.npz')

    async def speak_cached(self, piece, slot):
        """speak(), but a piece accepted before for this voice comes from the cache."""
        cached = self._cache_file(piece, slot)
        if cached is not None and cached.exists():
            try:
                with np.load(cached) as data:
                    if int(data['rate']) == self.sample_rate:
                        self.cached += 1
                        return data['audio'].astype(np.float32) / 32767, float(data['score'])
            except (OSError, ValueError, KeyError):
                pass  # a damaged entry is generated again
        audio, score = await self.speak(piece, slot)
        self.generated += 1
        if self.verify_speech and cached is not None and score >= GOOD_MATCH:
            try:
                cached.parent.mkdir(parents=True, exist_ok=True)
                partial = cached.with_name(cached.stem + '.part.npz')
                np.savez(partial, audio=(np.clip(audio, -1, 1) * 32767).astype(np.int16),
                         rate=self.sample_rate, score=score)
                os.replace(partial, cached)
            except OSError:
                pass  # the cache is an optimisation only
        return audio, score

    async def remember(self, slot, piece, audio, score):
        import soundfile as sf
        if not self.omnivoice and slot not in self.anchors and score >= GOOD_MATCH and len(audio) >= ANCHOR_MIN_SECONDS * self.sample_rate:
            sf.write(str(self.check), audio, self.sample_rate)
            codes = await self.loop.run_in_executor(self.executor, self.tts_model.encode_reference_audio,
                                                    str(self.check))
            self.anchors[slot] = (codes, ' '.join(_TAG.sub(' ', piece).split()))

    async def take(self, key, piece, slot, later=()):
        """Audio of one piece. later: the following (key, piece, slot) items; a speaker
        who opens with a short reply gets their first longer piece synthesised ahead,
        so the reply already has a target-language anchor to follow."""
        if self.omnivoice or not self.verify_speech:
            audio, _ = await self.speak_cached(piece, slot)
            return audio
        if slot not in self.anchors and slot not in self.tried_anchor and not self.anchor_worthy(piece):
            self.tried_anchor.add(slot)
            ahead = next(((k, p) for k, p, s in later if s == slot and self.anchor_worthy(p)), None)
            if ahead is not None:
                audio, score = await self.speak_cached(ahead[1], slot)
                self.ready[ahead[0]] = audio
                await self.remember(slot, ahead[1], audio, score)
        if key in self.ready:
            return self.ready.pop(key)
        audio, score = await self.speak_cached(piece, slot)
        if self.anchor_worthy(piece):
            await self.remember(slot, piece, audio, score)
        return audio


def load_recording(recording):
    import soundfile as sf
    samples, rate = sf.read(str(recording), dtype='float32')
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if rate != SAMPLE_RATE:
        raise ValueError('Збережений запис має неочікувану частоту дискретизації.')
    return samples


def spoken_turns(meta, use_translation):
    annotations = meta.get('annotations') or []
    if use_translation and meta.get('translation_annotations'):
        return meta['translation_annotations']
    return annotations


def speech_cache(recording):
    """Where the accepted pieces of a recording are kept (removed with the recording)."""
    recording = Path(recording)
    return recording.parent / (recording.stem + '.speech')


async def synthesize_parts(stt_engine, tts_engine, recording, meta, use_translation=False, language=None,
                           fillers='pause', timing_engine=None, verify_speech=True):
    """Yield ('progress', message) and ('audio', float32 array, sample_rate) events.

    There is no length limit: the script is synthesised piece by piece and
    every piece is yielded as soon as it is ready, so long transcriptions
    stream instead of being rejected. Hesitation sounds ("е-е", "ем") become
    pauses unless fillers is 'keep' ('drop' removes them without a pause).
    Pauses between phrases follow the original (0.25-1 s)."""
    from .dubbing import plan
    turns = spoken_turns(meta, use_translation)
    speakers = [t.get('speaker') for t in turns if (t.get('text') or '').strip()]
    if not speakers:
        raise ValueError('Немає тексту для озвучення.')
    samples = load_recording(recording)
    yield ('progress', 'Визначаю мовців і шукаю зразки їхніх голосів…')
    with tempfile.TemporaryDirectory() as folder:
        voices = Voices(stt_engine, tts_engine, folder, language, cache_dir=speech_cache(recording),
                        target_language=meta.get('target_language') if use_translation else None,
                        verify_speech=verify_speech)
        await voices.prepare(samples, meta, speakers)
        yield ('progress', 'Ділю текст на фрази за оригіналом…')
        phrases, _ = await plan(voices, recording, samples, meta, use_translation, fillers, timing_engine)
        if not phrases:
            raise ValueError('Немає тексту для озвучення.')
        sample_rate = voices.sample_rate
        pieces = [(p, piece, voices.slot(phrase['speaker'])) for p, phrase in enumerate(phrases)
                  for piece in split_pieces(phrase['text'])]
        items = [(index, piece, slot) for index, (_, piece, slot) in enumerate(pieces)]
        for index, (p, piece, slot) in enumerate(pieces):
            yield ('progress', f'Озвучую частину {index + 1} з {len(pieces)} '
                               f'({len(voices.references)} голос(и) мовців)…')
            audio = await voices.take(index, piece, slot, items[index + 1:])
            if index + 1 < len(pieces) and pieces[index + 1][0] == p:
                pause = PIECE_GAP_SECONDS
            elif index + 1 < len(pieces):
                here, after = phrases[p], phrases[pieces[index + 1][0]]
                pause = min(max(after['start'] - here['end'], PIECE_GAP_SECONDS), 1.0)
                if after['speaker'] != here['speaker']:
                    pause = max(pause, TURN_GAP_SECONDS)
            else:
                pause = TURN_GAP_SECONDS
            yield ('audio', np.concatenate([audio, np.zeros(int(pause * sample_rate), dtype=np.float32)]),
                   sample_rate)
        logger.info('Voice synthesis: %d pieces, %d from the cache, %d regenerations after the check',
                    len(pieces), voices.cached, voices.retried)


async def synthesize(stt_engine, tts_engine, recording, meta, use_translation=False, language=None,
                     fillers='pause', timing_engine=None, verify_speech=True):
    """WAV bytes of the whole transcription (non-streaming callers)."""
    audio, sample_rate, turns = [], 24000, 0
    async for event in synthesize_parts(stt_engine, tts_engine, recording, meta, use_translation, language,
                                        fillers, timing_engine, verify_speech=verify_speech):
        if event[0] == 'audio':
            audio.append(event[1])
            sample_rate = event[2]
    joined = np.concatenate(audio) if audio else np.zeros(0, dtype=np.float32)
    return to_wav_bytes(joined, sample_rate), {
        'seconds': round(len(joined) / sample_rate, 1), 'parts': len(audio)}
