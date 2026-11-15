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
"""
import asyncio
import io
import re
import tempfile
from pathlib import Path

import numpy as np

from .nonverbal import higgs_turn, strip as strip_marks
from .streaming_saa import speaker_mapping

FRAME_SECONDS = 0.08
REFERENCE_MIN_SECONDS, REFERENCE_MAX_SECONDS = 3.0, 10.0
TURN_GAP_SECONDS = 0.35
MAX_PIECE_CHARS = 350
SAMPLE_RATE = 16000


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

    def render(text, codes, ref_text):
        chunks = [np.asarray(result.audio, dtype=np.float32) for result in tts_model.generate(
            text=text, ref_audio_codes=codes, ref_text=ref_text,
            temperature=0.8, max_new_tokens=4096, seed=7)]
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    sample_rate = tts_model.sample_rate
    gap = np.zeros(int(TURN_GAP_SECONDS * sample_rate), dtype=np.float32)
    pieces = [(item, piece) for item in script for piece in split_pieces(item['text'])]
    for index, (item, piece) in enumerate(pieces):
        yield ('progress', f'Озвучую частину {index + 1} з {len(pieces)} '
                           f'({len(references)} голос(и) мовців)…')
        codes, ref_text = references[item['slot']]
        audio = await loop.run_in_executor(executor, render, piece, codes, ref_text)
        last_of_turn = index + 1 == len(pieces) or pieces[index + 1][0] is not item
        yield ('audio', np.concatenate([audio, gap]) if last_of_turn else audio, sample_rate)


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
