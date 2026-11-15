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
"""
import asyncio
import io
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


def reference_spans(probs, threshold=0.5):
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
        if length >= 1.0:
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


async def synthesize_parts(stt_engine, tts_engine, recording, meta, use_translation=False, language=None,
                           fillers='pause'):
    """Yield ('progress', message) and ('audio', float32 array, sample_rate) events.

    There is no length limit: the script is synthesised piece by piece and
    every piece is yielded as soon as it is ready, so long transcriptions
    stream instead of being rejected. Hesitation sounds ("е-е", "ем") become
    pauses unless fillers is 'keep' ('drop' removes them without a pause)."""
    import soundfile as sf
    from omlx.engine_core import get_mlx_executor
    from .diarization import ORIGINAL_LANGUAGE_PROMPT

    annotations = meta.get('annotations') or []
    if use_translation and meta.get('translation_annotations'):
        turns = meta['translation_annotations']
    else:
        turns = annotations
    script = [{'speaker': turn.get('speaker'), 'text': higgs_turn(turn, fillers)} for turn in turns
              if (turn.get('text') or '').strip()]
    script = [item for item in script if item['text'].strip()]
    if not script:
        raise ValueError('Немає тексту для озвучення.')
    samples, rate = sf.read(str(recording), dtype='float32')
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if rate != SAMPLE_RATE:
        raise ValueError('Збережений запис має неочікувану частоту дискретизації.')

    loop = asyncio.get_running_loop()
    executor = get_mlx_executor()
    stt_model, tts_model = stt_engine._model, tts_engine._model
    yield ('progress', 'Визначаю мовців і шукаю зразки їхніх голосів…')
    probs = await loop.run_in_executor(executor, speaker_activity, stt_model, samples)
    spans = reference_spans(probs)
    if not spans:
        raise ValueError('У записі не знайдено мовлення для зразка голосу.')
    fallback = max(spans, key=lambda slot: spans[slot][1] - spans[slot][0])
    if meta.get('diarize'):
        mapping = speaker_mapping(meta.get('model_text') or '', probs)
    else:
        mapping = {None: int(np.argmax(probs.sum(axis=0)))}

    references = {}
    with tempfile.TemporaryDirectory() as folder:
        for item in script:
            slot = mapping.get(item['speaker'], fallback)
            slot = slot if slot in spans else fallback
            item['slot'] = slot
            if slot in references:
                continue
            start, end = spans[slot]
            clip = Path(folder) / f'speaker-{slot}.wav'
            sf.write(str(clip), samples[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)], SAMPLE_RATE)
            heard = await stt_engine.transcribe(str(clip), language=language, task='asr',
                                                prompt=ORIGINAL_LANGUAGE_PROMPT)
            codes = await loop.run_in_executor(executor, tts_model.encode_reference_audio, str(clip))
            references[slot] = (codes, strip_marks(heard.get('text') or '').strip() or None)

        def render(text, refs, seed):
            if len(refs) == 1:
                stream = tts_model.generate(text=text, ref_audio_codes=refs[0][0], ref_text=refs[0][1],
                                            temperature=0.8, max_new_tokens=frame_budget(text), seed=seed)
            else:
                stream = tts_model.generate(text=text, references=[{'codes': c, 'text': t} for c, t in refs],
                                            temperature=0.8, max_new_tokens=frame_budget(text), seed=seed)
            chunks = [np.asarray(result.audio, dtype=np.float32) for result in stream]
            return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

        sample_rate = tts_model.sample_rate
        turn_gap = np.zeros(int(TURN_GAP_SECONDS * sample_rate), dtype=np.float32)
        piece_gap = np.zeros(int(PIECE_GAP_SECONDS * sample_rate), dtype=np.float32)
        pieces = [(item, piece) for item in script for piece in split_pieces(item['text'])]
        anchors = {}  # slot -> (codes, text): the speaker's first good piece in the target language
        ready = {}    # piece index -> audio synthesised ahead of its turn (an anchor candidate)
        check = Path(folder) / 'check.wav'
        retried = 0

        async def speak(piece, slot):
            # Up to MAX_ATTEMPTS seeds; each result is heard back by Nemotron and the
            # best kept, so a piece that slid into another language is redone.
            nonlocal retried
            plain = [references[slot]]
            plans = [plain] * MAX_ATTEMPTS
            if slot in anchors:
                # The target-language anchor right before the text keeps the language
                # (short replies came out right 5 of 5 times with it, 0-3 without).
                anchored = plain + [anchors[slot]]
                plans = [anchored, anchored, plain]
                wanted, anchor_words = spoken_words(piece), spoken_words(anchors[slot][1])
                if wanted and anchor_words[:1] == wanted[:1]:
                    # A piece that opens like the anchor ("Гаразд." vs "Гаразд. Тобто…")
                    # can be read as the whole anchor again: the anchor goes first
                    # then, so the text directly follows the original reference.
                    plans = [[anchors[slot]] + plain, plain, anchored]
            if len(spoken_words(piece)) <= 2:
                # One-word replies slip most often and cost about a second each.
                plans = plans * 2
            best, best_score = None, -2.0
            for attempt, refs in enumerate(plans):
                audio = tidy(await loop.run_in_executor(executor, render, piece, refs, 7 + 101 * attempt),
                             sample_rate)
                if not spoken_words(piece):
                    return audio, 1.0
                sf.write(str(check), audio, sample_rate)
                heard = await stt_engine.transcribe(str(check), language=None, task='asr',
                                                    prompt=ORIGINAL_LANGUAGE_PROMPT)
                score = judge(piece, strip_marks(heard.get('text') or ''), len(audio) / sample_rate)
                if score > best_score:
                    best, best_score = audio, score
                if score >= GOOD_MATCH:
                    break
                retried += 1
            return best, best_score

        def anchor_worthy(piece):
            return (len(spoken_words(piece)) >= ANCHOR_MIN_WORDS and '<|sfx:' not in piece
                    and '<|style:' not in piece)

        async def remember(slot, piece, audio, score):
            if slot not in anchors and score >= GOOD_MATCH and len(audio) >= ANCHOR_MIN_SECONDS * sample_rate:
                sf.write(str(check), audio, sample_rate)
                codes = await loop.run_in_executor(executor, tts_model.encode_reference_audio, str(check))
                anchors[slot] = (codes, ' '.join(_TAG.sub(' ', piece).split()))

        tried_anchor = set()
        for index, (item, piece) in enumerate(pieces):
            yield ('progress', f'Озвучую частину {index + 1} з {len(pieces)} '
                               f'({len(references)} голос(и) мовців)…')
            slot = item['slot']
            if slot not in anchors and slot not in tried_anchor and not anchor_worthy(piece):
                # A speaker who opens with a short reply: synthesise their first
                # longer piece ahead of time, so the reply already has a
                # target-language reference to follow.
                tried_anchor.add(slot)
                ahead = next((j for j in range(index + 1, len(pieces))
                              if pieces[j][0]['slot'] == slot and anchor_worthy(pieces[j][1])), None)
                if ahead is not None:
                    audio, score = await speak(pieces[ahead][1], slot)
                    ready[ahead] = audio
                    await remember(slot, pieces[ahead][1], audio, score)
            if index in ready:
                audio = ready.pop(index)
            else:
                audio, score = await speak(piece, slot)
                if anchor_worthy(piece):
                    await remember(slot, piece, audio, score)
            last_of_turn = index + 1 == len(pieces) or pieces[index + 1][0] is not item
            yield ('audio', np.concatenate([audio, turn_gap if last_of_turn else piece_gap]), sample_rate)
        if retried:
            logger.info('Voice synthesis: %d regenerations for %d pieces after the check', retried, len(pieces))


async def synthesize(stt_engine, tts_engine, recording, meta, use_translation=False, language=None,
                     fillers='pause'):
    """WAV bytes of the whole transcription (non-streaming callers)."""
    audio, sample_rate, turns = [], 24000, 0
    async for event in synthesize_parts(stt_engine, tts_engine, recording, meta, use_translation, language,
                                        fillers):
        if event[0] == 'audio':
            audio.append(event[1])
            sample_rate = event[2]
    joined = np.concatenate(audio) if audio else np.zeros(0, dtype=np.float32)
    return to_wav_bytes(joined, sample_rate), {
        'seconds': round(len(joined) / sample_rate, 1), 'parts': len(audio)}
