# SPDX-License-Identifier: Apache-2.0
# Fork modification: dub a video with the spoken transcription (or its translation).
"""Dubbing: every spoken phrase goes where the original phrase was.

1. Word times of the original: Parakeet TDT (if a parakeet model is installed)
   transcribes the kept recording with token times; its words are matched to
   the transcription's words, and unmatched words are spread between their
   matched neighbours. Without Parakeet, words are spread over the stretches
   where Sortformer hears speech.
2. Phrases: inside each turn, translated sentences are mapped onto original
   sentences by their relative position in the turn (translation keeps the
   order); consecutive sentences that land on the same original sentence form
   one phrase, which gets the time of the original sentences it covers.
   Phrases of one speaker said without a real pause are joined (up to
   MERGE_MAX_CHARS). Speaking (voice_synthesis) uses the same plan, so both
   modes synthesise the same pieces and share the cache.
3. Fitting: each phrase starts where the original did and may run until the
   next phrase starts. What is too long is sped up without changing the pitch
   (WSOLA, at most MAX_SPEEDUP); nothing is generated a second time for it. If
   even that does not fit, the phrase overruns and the following ones start a
   little later; the delay is recovered in the next pause.
4. The result is one track exactly as long as the original. It replaces the
   original sound: the kept video gets this track instead (FFmpeg, the video
   stream is copied unchanged).
"""
import asyncio
from difflib import SequenceMatcher
import logging
import re
import subprocess
import tempfile

import numpy as np

from .nonverbal import WORD, higgs_turn
from .voice_synthesis import (FRAME_SECONDS, SAMPLE_RATE, _TAG, Voices, load_recording, speech_cache,
                              split_pieces, spoken_turns)

logger = logging.getLogger('omlx.transcription.speech')

MAX_SPEEDUP = 1.35         # beyond this sped-up speech gets hard to follow
EARLY_SECONDS = 0.4        # a phrase too long for its slot may start this much early, in silence
MERGE_GAP_SECONDS = 0.3    # a shorter pause inside one speaker's speech joins two phrases
MERGE_MAX_CHARS = 160      # longer joined phrases lose their inner timing
GUARD_SECONDS = 0.1        # silence kept before the next phrase
PIECE_GAP_SECONDS = 0.12   # between sentence groups of one phrase
_SENTENCE = re.compile(r'[^.!?…]+(?:[.!?…]+["»”’)\]]*|$)\s*')


def _norm(word):
    return re.sub(r"[^\w']", '', word.lower().replace('’', "'"))


def timed_words(aligned):
    """[(word, start, end)] from an mlx-audio AlignedResult (Parakeet sentences of tokens)."""
    words = []
    for sentence in getattr(aligned, 'sentences', None) or []:
        for token in getattr(sentence, 'tokens', None) or []:
            text = token.text or ''
            if text.startswith(' ') or not words:
                words.append([text.strip(), float(token.start), float(token.end)])
            else:
                words[-1][0] += text
                words[-1][2] = float(token.end)
    return [(_norm(w), s, e) for w, s, e in words if _norm(w)]


def _spread(times, duration):
    """Fill None entries evenly between the known neighbours."""
    n, index = len(times), 0
    while index < n:
        if times[index] is not None:
            index += 1
            continue
        end = index
        while end < n and times[end] is None:
            end += 1
        left = times[index - 1][1] if index else 0.0
        right = times[end][0] if end < n else duration
        right = max(right, left)
        step = (right - left) / (end - index)
        for k in range(index, end):
            times[k] = (left + step * (k - index), left + step * (k - index + 1))
        index = end
    return times


def source_word_times(source_words, timed, duration, voiced=None):
    """(start, end) for every word of the transcription.

    timed: Parakeet words; voiced: per-80-ms-frame speech flags, used when no
    word could be matched."""
    times = [None] * len(source_words)
    if timed:
        matcher = SequenceMatcher(None, [_norm(w) for w in source_words], [w for w, _, _ in timed],
                                  autojunk=False)
        for block in matcher.get_matching_blocks():
            for i in range(block.size):
                _, start, end = timed[block.b + i]
                times[block.a + i] = (start, end)
    if source_words and all(t is None for t in times) and voiced is not None and np.any(voiced):
        # Spread the words over the stretches with speech, in proportion to their length.
        frames = np.flatnonzero(voiced)
        sizes = np.array([len(w) + 1 for w in source_words], dtype=float)
        edges = np.concatenate([[0], np.cumsum(sizes)]) / sizes.sum()
        for k in range(len(source_words)):
            a = frames[min(len(frames) - 1, int(edges[k] * len(frames)))]
            b = frames[min(len(frames) - 1, max(int(edges[k + 1] * len(frames)) - 1, 0))]
            times[k] = (a * FRAME_SECONDS, (max(a, b) + 1) * FRAME_SECONDS)
    return _spread(times, duration)


def _source_sentences(text, offset, times):
    out, word = [], offset
    for match in _SENTENCE.finditer(text):
        count = len(WORD.findall(match.group()))
        if count:
            out.append({'chars': len(match.group().strip()), 'start': times[word][0],
                        'end': times[word + count - 1][1]})
        word += count
    return out


def _target_sentences(text):
    out = []
    for sentence in _SENTENCE.findall(text):
        plain = len(_TAG.sub('', sentence).strip())
        if plain or not out:
            out.append([sentence, plain])
        else:
            out[-1][0] += sentence  # a lone tag joins the previous sentence
    return [(s.strip(), max(n, 1)) for s, n in out if s.strip()]


def plan_phrases(source_turns, target_turns, times, fillers='pause'):
    """[{'start', 'end', 'speaker', 'text'}] in time order; text is Higgs input."""
    phrases, offset = [], 0
    for source, target in zip(source_turns, target_turns):
        text = source.get('text') or ''
        src = _source_sentences(text, offset, times)
        offset += len(WORD.findall(text))
        tgt = _target_sentences(higgs_turn(target, fillers)) if (target.get('text') or '').strip() else []
        if not src or not tgt:
            continue
        total_src, total_tgt = sum(s['chars'] for s in src), sum(n for _, n in tgt)
        ends, acc = [], 0
        for s in src:
            acc += s['chars']
            ends.append(acc / total_src)
        groups, acc = [], 0
        for sentence, size in tgt:
            middle = (acc + size / 2) / total_tgt
            acc += size
            j = next((i for i, e in enumerate(ends) if e >= middle), len(src) - 1)
            if groups and groups[-1][0] >= j:
                groups[-1][1].append(sentence)
            else:
                groups.append([j, [sentence]])
        for g, (j, sentences) in enumerate(groups):
            last = (groups[g + 1][0] if g + 1 < len(groups) else len(src)) - 1
            phrases.append({'start': src[j]['start'], 'end': max(src[last]['end'], src[j]['start']),
                            'speaker': target.get('speaker', source.get('speaker')),
                            'text': ' '.join(sentences)})
    return phrases


def merge_phrases(phrases):
    """Join phrases of one speaker said without a real pause (fewer, more natural pieces)."""
    out = []
    for phrase in phrases:
        last = out[-1] if out else None
        if (last is not None and last['speaker'] == phrase['speaker']
                and phrase['start'] - last['end'] < MERGE_GAP_SECONDS
                and len(_TAG.sub('', last['text'] + phrase['text'])) <= MERGE_MAX_CHARS):
            last['text'] += ' ' + phrase['text']
            last['end'] = max(last['end'], phrase['end'])
        else:
            out.append(dict(phrase))
    return out


async def plan(voices, recording, samples, meta, use_translation, fillers='pause', timing_engine=None):
    """(phrases, timing kind) for speaking and dubbing alike; voices must be prepared."""
    source_turns = meta.get('annotations') or []
    target_turns = spoken_turns(meta, use_translation)
    if len(target_turns) != len(source_turns):
        target_turns = source_turns
    duration = len(samples) / SAMPLE_RATE
    timed = []
    if timing_engine is not None:
        try:
            aligned = await voices.loop.run_in_executor(
                voices.executor, lambda: timing_engine._model.generate(
                    str(recording), chunk_duration=120, overlap_duration=15))
            timed = timed_words(aligned)
        except Exception as exc:  # timing falls back to the speech stretches
            logger.warning('Word timing with %s failed: %s', type(timing_engine._model).__name__, exc)
    source_words = [w for turn in source_turns for w in WORD.findall(turn.get('text') or '')]
    voiced = voices.probs.max(axis=1) > 0.5 if voices.probs is not None and len(voices.probs) else None
    times = source_word_times(source_words, timed, duration, voiced)
    phrases = merge_phrases(plan_phrases(source_turns, target_turns, times, fillers))
    return phrases, ('parakeet' if timed else 'speech-activity')


def wsola(audio, rate, sample_rate):
    """Speed speech up (rate > 1) or slow it down without changing its pitch."""
    audio = np.asarray(audio, dtype=np.float32)
    if abs(rate - 1.0) < 0.01 or len(audio) < sample_rate // 10:
        return audio
    frame = int(0.04 * sample_rate) // 2 * 2
    hop, tolerance = frame // 2, int(0.012 * sample_rate)
    window = np.hanning(frame).astype(np.float32)
    total = int(len(audio) / rate)
    padded = np.pad(audio, (tolerance, frame + 2 * tolerance + int(hop * rate) + 2))
    out = np.zeros(total + frame, dtype=np.float32)
    weight = np.zeros(total + frame, dtype=np.float32)
    previous, k = None, 0
    while k * hop < total:
        target = int(k * hop * rate)
        if previous is None:
            position = target
        else:
            natural = previous + hop
            reference = padded[tolerance + natural:tolerance + natural + frame]
            low = max(0, target - tolerance)
            region = padded[tolerance + low:tolerance + target + tolerance + frame]
            if len(region) < frame or len(reference) < frame:
                break
            position = low + int(np.argmax(np.correlate(region, reference, 'valid')))
        piece = padded[tolerance + position:tolerance + position + frame]
        if len(piece) < frame:
            break
        out[k * hop:k * hop + frame] += piece * window
        weight[k * hop:k * hop + frame] += window
        previous, k = position, k + 1
    weight[weight < 1e-3] = 1.0
    return (out / weight)[:total]


def clock(seconds):
    seconds = int(max(0, seconds))
    return f'{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}' if seconds >= 3600 \
        else f'{seconds // 60:02d}:{seconds % 60:02d}'


async def dub_parts(stt_engine, tts_engine, recording, meta, use_translation=False, language=None,
                    fillers='pause', timing_engine=None):
    """Yield ('progress', message) events and finally ('track', audio, sample_rate, stats)."""
    speakers = [t.get('speaker') for t in spoken_turns(meta, use_translation) if (t.get('text') or '').strip()]
    if not speakers:
        raise ValueError('Немає тексту для озвучення.')
    samples = load_recording(recording)
    duration = len(samples) / SAMPLE_RATE
    yield ('progress', 'Визначаю мовців і шукаю зразки їхніх голосів…')
    with tempfile.TemporaryDirectory() as folder:
        voices = Voices(stt_engine, tts_engine, folder, language, cache_dir=speech_cache(recording))
        await voices.prepare(samples, meta, speakers)
        yield ('progress', 'Визначаю, коли звучить кожне слово оригіналу…')
        phrases, timing = await plan(voices, recording, samples, meta, use_translation, fillers, timing_engine)
        if not phrases:
            raise ValueError('Немає тексту для озвучення.')

        rate = voices.sample_rate
        track = np.zeros(int(duration * rate) + 1, dtype=np.float32)
        gap = np.zeros(int(PIECE_GAP_SECONDS * rate), dtype=np.float32)
        items = [((p, k), piece, voices.slot(phrase['speaker'])) for p, phrase in enumerate(phrases)
                 for k, piece in enumerate(split_pieces(phrase['text']))]
        cursor, stats = 0.0, {'phrases': len(phrases), 'stretched': 0, 'late_max': 0.0, 'late_total': 0.0,
                              'timing': timing}
        for p, phrase in enumerate(phrases):
            yield ('progress', f'Озвучую репліку {p + 1} з {len(phrases)} (на {clock(phrase["start"])} '
                               f'з {clock(duration)})…')
            parts = []
            for i, (key, piece, slot) in enumerate(items):
                if key[0] == p:
                    parts.extend([await voices.take(key, piece, slot, items[i + 1:]), gap])
            audio = np.concatenate(parts[:-1]) if parts else np.zeros(0, dtype=np.float32)
            place = max(phrase['start'], cursor)
            following = phrases[p + 1]['start'] if p + 1 < len(phrases) else duration + GUARD_SECONDS
            available = max(following - GUARD_SECONDS - place, 0.25)
            if len(audio) / rate > available:
                # Too long: start a little early when the preceding stretch is silent.
                place = max(cursor, phrase['start'] - EARLY_SECONDS)
                available = max(following - GUARD_SECONDS - place, 0.25)
            if len(audio) / rate > available * 1.01:
                audio = wsola(audio, min(len(audio) / rate / available, MAX_SPEEDUP), rate)
                stats['stretched'] += 1
            begin = int(place * rate)
            if begin + len(audio) > len(track):
                track = np.concatenate([track, np.zeros(begin + len(audio) - len(track), dtype=np.float32)])
            track[begin:begin + len(audio)] += audio
            late = max(0.0, place - phrase['start'])
            stats['late_max'] = max(stats['late_max'], late)
            stats['late_total'] += late
            cursor = place + len(audio) / rate + 0.05
        stats['late_mean'] = round(stats.pop('late_total') / len(phrases), 2)
        stats['late_max'] = round(stats['late_max'], 2)
        stats.update(regenerated=voices.retried, from_cache=voices.cached, generated=voices.generated)
        logger.info('Dubbing: %s', stats)
        yield ('track', np.clip(track, -1, 1), rate, stats)


def export(track, sample_rate, audio_id):
    """Write <id>.dub.wav and, when the original video is kept, <id>.dub.<ext> with
    this track instead of the original sound. Returns {'audio': path, 'video': path|None}."""
    import soundfile as sf
    from . import recordings
    folder = recordings.path(audio_id).parent
    wav = folder / f'{audio_id}.dub.wav'
    sf.write(str(wav), track, sample_rate, subtype='PCM_16')
    for old in folder.glob(f'{audio_id}.dub.*'):
        if old.suffix != '.wav':
            old.unlink(missing_ok=True)
    source = recordings.video(audio_id)
    if source is None:
        return {'audio': wav, 'video': None}
    ffmpeg = recordings.tool('ffmpeg')
    if ffmpeg is None:
        raise RuntimeError('FFmpeg не знайдено: не можу зібрати відео.')
    suffix = source.suffix.lower() if source.suffix.lower() in ('.mp4', '.mov', '.m4v') else '.mp4'
    for ext in dict.fromkeys([suffix, '.mkv']):
        target = folder / f'{audio_id}.dub{ext}'
        command = [ffmpeg, '-nostdin', '-v', 'error', '-y', '-i', str(source), '-i', str(wav),
                   '-map', '0:v:0', '-map', '1:a:0', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '160k']
        if ext != '.mkv':
            command += ['-movflags', '+faststart']
        result = subprocess.run(command + [str(target)], capture_output=True, timeout=1800)
        if result.returncode == 0:
            return {'audio': wav, 'video': target}
        target.unlink(missing_ok=True)
        error = result.stderr.decode(errors='replace')[-300:]
    raise RuntimeError('Не вдалося зібрати відео: ' + error)

