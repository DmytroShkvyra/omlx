# SPDX-License-Identifier: Apache-2.0
# Fork modification: session-wide speaker IDs for live Nemotron SAA previews.
"""Keep speaker numbers stable across incremental microphone previews.

Nemotron's perception encoder runs a streaming Sortformer whose speaker cache
and FIFO already hold every voice heard so far, but mlx-audio rebuilds that
state on every generate() call. Incremental previews therefore restarted
speaker numbering in every chunk (whoever spoke first became speaker 1).

StreamingSpeakerSession keeps one Sortformer state for the whole recording,
re-encodes a short left context for the ASR expert, and after each chunk
replaces the decoder's chunk-local <spk:N> tags with the persistent Sortformer
slots heard under those words. This checkpoint has no word timestamps, so
words are spread over the chunk's speech frames in order; each local tag takes
the slot with the most activity under its words.

Measured against the whole-recording pass on a 2-speaker meeting with 15 s
chunks: 94-96 % word-level speaker agreement, versus 58-74 % with a fresh
state per chunk (.artifacts/speaker-continuity).
"""
import copy
import re

import numpy as np

from .nonverbal import strip as strip_nonverbal

SPEAKER = re.compile(r'<spk:([0-7])>')
WORD = re.compile(r"[\w'’-]+")
LEFT_CONTEXT_SECONDS = 4.0
ACTIVITY_THRESHOLD = 0.5
VOTE_RADIUS_FRAMES = 2  # ±160 ms around a word's estimated encoder frame


def _tagged_words(text):
    """[(word, local_tag)] in order; tag is None before the first speaker tag."""
    out, tag = [], None
    for part in re.split(r'(<spk:[0-7]>)', strip_nonverbal(text)):
        match = SPEAKER.fullmatch(part)
        if match:
            tag = int(match[1])
            continue
        out.extend((word, tag) for word in WORD.findall(part))
    return out


def speaker_mapping(text, probs, threshold=ACTIVITY_THRESHOLD):
    """Map chunk-local tags to persistent Sortformer slots ({local: slot})."""
    words = _tagged_words(text)
    if not words or probs is None or probs.shape[0] == 0:
        return {}
    speech = np.nonzero((probs > threshold).any(axis=1))[0]
    if len(speech) == 0:
        speech = np.arange(probs.shape[0])
    votes = {}
    count = len(words)
    for index, (_, tag) in enumerate(words):
        if tag is None:
            continue
        frame = speech[min(len(speech) - 1, int((index + 0.5) / count * len(speech)))]
        lo, hi = max(0, frame - VOTE_RADIUS_FRAMES), min(probs.shape[0], frame + VOTE_RADIUS_FRAMES + 1)
        votes.setdefault(tag, np.zeros(probs.shape[1]))
        votes[tag] += probs[lo:hi].sum(axis=0)
    mapping, used = {}, set()
    ranked = sorted(((tag, slot, float(v[slot])) for tag, v in votes.items() for slot in range(len(v))),
                    key=lambda item: -item[2])
    for tag, slot, score in ranked:  # one-to-one first, only where the slot was heard
        if score > 0 and tag not in mapping and slot not in used:
            mapping[tag] = slot
            used.add(slot)
    for tag, v in votes.items():  # more local tags than active slots
        mapping.setdefault(tag, int(np.argmax(v)))
    return mapping


def relabel(text, probs, threshold=ACTIVITY_THRESHOLD, *, previous_speaker=None):
    mapping = speaker_mapping(text, probs, threshold)
    if not mapping:
        return text
    text = SPEAKER.sub(lambda match: f'<spk:{mapping.get(int(match[1]), int(match[1]))}>', text)
    if previous_speaker is None:
        return text
    tags = SPEAKER.finditer(text)
    first, second = next(tags), next(tags, None)
    if second is None or int(first[1]) == previous_speaker or int(second[1]) != previous_speaker:
        return text
    words = WORD.findall(strip_nonverbal(text[first.end():second.start()]))
    if len(words) != 1:
        return text
    active = probs > threshold
    voiced = np.flatnonzero(active.any(axis=1))
    if not len(voiced):
        return text
    length = 2 * VOTE_RADIUS_FRAMES + 1
    onset = active[voiced[0]:voiced[0] + length]
    if len(onset) == length and onset[:, previous_speaker].all() and (onset.sum(axis=1) == 1).all():
        return text[:first.start()] + f'<spk:{previous_speaker}>' + text[first.end():]
    return text


class StreamingSpeakerSession:
    """One live recording. Feed consecutive chunks only; MLX calls run on the MLX executor."""

    def __init__(self, left_seconds=LEFT_CONTEXT_SECONDS):
        self.left_seconds = left_seconds
        self.reset()

    def reset(self):
        self.state = None
        self.tail = np.zeros(0, dtype=np.float32)
        self.model_id = None
        self.last_probs = None
        self.last_upload_speaker = None
        self.chunks = 0

    def relabel(self, text, *, upload=False):
        previous = self.last_upload_speaker if upload else None
        text = relabel(text, self.last_probs, previous_speaker=previous)
        if upload:
            for match in SPEAKER.finditer(text):
                self.last_upload_speaker = int(match[1])
        return text

    def checkpoint(self):
        """Snapshot before a chunk that may be decoded again (unfinished sentence).

        streaming_step only rebinds state fields to new immutable MLX arrays,
        so a shallow copy keeps the earlier speaker cache and FIFO intact."""
        return copy.copy(self.state), self.tail, self.last_probs, self.chunks, self.model_id

    def restore(self, snapshot):
        self.state, self.tail, self.last_probs, self.chunks, self.model_id = snapshot

    def set_tail_pcm16(self, data):
        """Left context for the next chunk: the audio just before it (PCM16 mono).

        Used when a decode ran past the point where the next chunk starts, so
        the ASR left context stays contiguous with that chunk."""
        samples = np.frombuffer(data, dtype='<i2').astype(np.float32) / 32768.0
        group = getattr(self, 'group', 0) or 1
        keep = len(samples) // group * group
        self.tail = samples[len(samples) - keep:].copy() if keep else np.zeros(0, dtype=np.float32)

    def encode(self, model, samples):
        """Audio embeddings for samples; advances the persistent speaker state."""
        import mlx.core as mx
        from mlx_audio.stt.models.nemotron_transcribe.perception import normalize_features

        if self.model_id != id(model):  # engine reloaded: old state belongs to other weights
            self.reset()
            self.model_id = id(model)
        samples = np.asarray(samples, dtype=np.float32)
        audio = np.concatenate([self.tail, samples]) if len(self.tail) else samples
        left_samples = len(self.tail)
        perception = model.perception
        encoder = perception.encoder
        hop = model.config.processor_config.hop_length
        factor = encoder._factor
        features = perception.preprocessor(mx.array(audio))
        cfg = encoder._config
        size = cfg.get('online_inference_length', 500) * factor
        left = max(0, cfg.get('chunk_left_context', 50)) * factor
        right = max(0, cfg.get('chunk_right_context', 50)) * factor
        normalized = normalize_features(features).astype(encoder.asr_norm.weight.dtype)
        if self.state is None:
            self.state = encoder.diarization_model.init_streaming_state()
        total = features.shape[-1]
        first = left_samples // hop  # tail length is a multiple of hop * factor
        outputs, probabilities = [], []
        for start in range(first, total, size):
            end = min(start + size, total)
            context_start, context_end = max(0, start - left), min(total, end + right)
            length = context_end - context_start
            x, lengths = encoder.asr_encoder.pre_encode(
                normalized[:, :, context_start:context_end], mx.array([length]))
            encoded = encoder.asr_encoder(x, lengths)
            offset = (start - context_start) // factor
            count = (end + factor - 1) // factor - (start + factor - 1) // factor
            encoded = encoded[:, offset:offset + count]
            probs = encoder.diarization_model.streaming_step(
                features[:, :, context_start:context_end], self.state,
                central_frames=count * factor, feature_length=length,
                left_context_frames=start - context_start,
            ).reshape(1, count, factor, -1).mean(axis=2)
            output = encoder.fuse(encoded, probs)
            mx.eval(output, probs)
            outputs.append(output)
            probabilities.append(np.array(probs[0].astype(mx.float32)))
        if not outputs:
            raise ValueError('Expected nonempty mono audio at the model sample rate')
        group = self.group = hop * factor
        keep = min(int(self.left_seconds * model.sample_rate), len(audio)) // group * group
        self.tail = audio[len(audio) - keep:].copy() if keep else np.zeros(0, dtype=np.float32)
        self.last_probs = np.concatenate(probabilities, axis=0)
        self.chunks += 1
        return perception.proj(mx.concatenate(outputs, axis=1))

    def generate(self, model, audio, *, max_tokens=1024, temperature=0.0, top_p=1.0, top_k=0,
                 min_p=0.0, repetition_penalty=None, repetition_context_size=64, task='saa',
                 prompt=None, language=None, hotwords=None, system_prompt=None,
                 enable_thinking=False, prefill_step_size=512, **_):
        """Drop-in for Model.generate(..., stream=True) that keeps the speaker state."""
        import mlx.core as mx
        from mlx_audio.lm.generate import StreamingDetokenizer, generate_step
        from mlx_audio.lm.sample_utils import make_repetition_penalty, make_sampler
        from mlx_audio.stt.models.nemotron_transcribe.nemotron_transcribe import (
            StreamingResult, resolve_prompt)
        from mlx_audio.stt.utils import load_audio, wired_limit

        tokenizer = model._tokenizer
        if tokenizer is None:
            raise RuntimeError('Load the model with mlx_audio.stt.load to initialize its tokenizer')
        prompt = resolve_prompt(task, prompt, language, hotwords, model.config.audio_locator_tag)
        if isinstance(audio, str):
            audio = load_audio(audio, sr=model.sample_rate)
        samples = np.asarray(audio, dtype=np.float32)
        if samples.ndim != 1 or samples.size < model.config.processor_config.hop_length:
            raise ValueError('Expected nonempty mono audio at the model sample rate')
        if not np.isfinite(samples).all():
            raise ValueError('Audio contains non-finite samples')
        with wired_limit(model):
            audio_embeds = self.encode(model, samples)
            thinking = '<think>\n' if enable_thinking else '<think></think>'
            turns = [f"<|im_start|>system\n{system_prompt or ''}<|im_end|>\n",
                     f'<|im_start|>user\n{prompt}<|im_end|>\n',
                     f'<|im_start|>assistant\n{thinking}']
            ids = sum((tokenizer.encode(turn, add_special_tokens=False) for turn in turns), [])
            placeholder = tokenizer.convert_tokens_to_ids(model.config.audio_locator_tag)
            index = ids.index(placeholder)
            frames = audio_embeds.shape[1]
            tokens = mx.array(ids[:index] + [model.config.pad_token_id] * frames + ids[index + 1:])
            embeddings = model.llm.backbone.embeddings(tokens[None])
            embeddings = mx.concatenate([embeddings[:, :index], audio_embeds.astype(embeddings.dtype),
                                         embeddings[:, index + frames:]], axis=1)
            mx.eval(embeddings)
            processors = None
            if repetition_penalty is not None:
                processors = [make_repetition_penalty(repetition_penalty, repetition_context_size)]
            decoder = StreamingDetokenizer(tokenizer, skip_special_tokens=False)
            count = 0
            for token, _ in generate_step(tokens, model, input_embeddings=embeddings[0],
                                          max_tokens=max_tokens,
                                          sampler=make_sampler(temperature, top_p=top_p, top_k=top_k, min_p=min_p),
                                          logits_processors=processors, prefill_step_size=prefill_step_size):
                if token in model.config.eos_token_id:
                    break
                count += 1
                decoder.add_token(token)
                if text := decoder.last_segment:
                    yield StreamingResult(text, prompt_tokens=len(tokens), generation_tokens=count)
            decoder.finalize()
            yield StreamingResult(decoder.last_segment, is_final=True,
                                  prompt_tokens=len(tokens), generation_tokens=count)
