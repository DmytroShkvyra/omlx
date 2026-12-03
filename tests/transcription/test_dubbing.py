# SPDX-License-Identifier: Apache-2.0
"""Dubbing: word timing, phrase planning, fitting and export (models stubbed)."""
import asyncio
from pathlib import Path
import shutil
import subprocess
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

from omlx.transcription import recordings
from omlx.transcription.dubbing import (dub_parts, export, merge_phrases, plan_phrases, source_word_times,
                                        timed_words, wsola)
from omlx.transcription.voice_synthesis import synthesize_parts
from omlx.transcription.nonverbal import annotate
from omlx.transcription.recording_parts import join_recording_parts
from tests.transcription.test_microphone_diarization import ARTIFACTS
from tests.transcription.test_voice_synthesis import FakeSTT, FakeTTS, runs


def tokens(*items):
    return types.SimpleNamespace(sentences=[types.SimpleNamespace(tokens=[
        types.SimpleNamespace(text=t, start=s, end=e) for t, s, e in items])])


class TimingTests(unittest.TestCase):
    def test_tokens_become_words(self):
        aligned = tokens((' The', 0.0, 0.2), (' C', 0.3, 0.4), ('P', 0.4, 0.5), ('U,', 0.5, 0.7), (' ok', 1.0, 1.2))
        self.assertEqual(timed_words(aligned), [('the', 0.0, 0.2), ('cpu', 0.3, 0.7), ('ok', 1.0, 1.2)])

    def test_matched_words_take_their_times_and_the_rest_are_spread_between(self):
        timed = [('so', 1.0, 1.2), ('we', 1.3, 1.4), ('test', 3.0, 3.4)]
        times = source_word_times(['So', 'we', 'quickly', 'really', 'test'], timed, 10.0)
        self.assertEqual(times[0], (1.0, 1.2))
        self.assertEqual(times[4], (3.0, 3.4))
        self.assertAlmostEqual(times[2][0], 1.4)
        self.assertAlmostEqual(times[3][1], 3.0)

    def test_without_word_times_words_are_spread_over_speech(self):
        voiced = np.zeros(100, dtype=bool)
        voiced[50:75] = True  # speech from 4.0 to 6.0 s
        times = source_word_times(['one', 'two', 'three', 'four'], [], 8.0, voiced)
        self.assertGreaterEqual(times[0][0], 4.0)
        self.assertLessEqual(times[-1][1], 6.0 + 1e-6)


class PlanTests(unittest.TestCase):
    def test_translated_sentences_follow_the_original_sentences(self):
        source = annotate('<spk:0> First part here. Second part. <spk:1> Third one now.', True)
        target = [{**turn, 'text': text, 'marks': [], 'spans': []} for turn, text in
                  zip(source, ['Перша частина тут. Друга частина.', 'Третя зараз.'])]
        times = [(0.5, 0.8), (0.9, 1.1), (1.2, 1.5), (4.0, 4.3), (4.4, 4.9), (9.0, 9.2), (9.3, 9.5), (9.6, 9.9)]
        phrases = plan_phrases(source, target, times)
        self.assertEqual([(p['start'], p['end'], p['speaker'], p['text']) for p in phrases], [
            (0.5, 1.5, 0, 'Перша частина тут.'), (4.0, 4.9, 0, 'Друга частина.'), (9.0, 9.9, 1, 'Третя зараз.')])

    def test_a_longer_translation_groups_sentences_onto_one_original(self):
        source = annotate('Hello there friends.', False)
        target = [{'text': 'Привіт. Друзі мої.', 'marks': [], 'spans': []}]
        phrases = plan_phrases(source, target, [(1.0, 1.3), (1.4, 1.6), (1.7, 2.2)])
        self.assertEqual([(p['start'], p['end'], p['text']) for p in phrases],
                         [(1.0, 2.2, 'Привіт. Друзі мої.')])

    def test_merged_translation_starts_at_the_first_source_sentence(self):
        source = annotate('Yes. I will review the new documentation with the whole team.', False)
        target = [{'text': 'Так, я перегляну нову документацію з усією командою.'}]
        times = [(1.0, 1.3)] + [(10.0 + k * .2, 10.0 + (k + 1) * .2) for k in range(10)]
        phrases = plan_phrases(source, target, times)
        self.assertEqual(len(phrases), 1)
        self.assertEqual(phrases[0]['start'], 1.0)

    def test_equal_sentence_counts_keep_alignment_despite_translation_lengths(self):
        source = annotate('Yes. Then go.', False)
        translation = 'Так, звісно, я цілком із цим погоджуюся. Іди.'
        times = [(1.0, 1.4), (8.0, 8.3), (8.4, 8.6)]
        phrases = plan_phrases(source, [{'text': translation}], times)
        self.assertEqual([(p['start'], p['end'], p['text']) for p in phrases], [
            (1.0, 1.4, 'Так, звісно, я цілком із цим погоджуюся.'),
            (8.0, 8.6, 'Іди.'),
        ])


class StretchTests(unittest.TestCase):
    def test_wsola_changes_length_but_not_pitch(self):
        rate = 24000
        tone = np.sin(2 * np.pi * 200 * np.arange(rate * 2) / rate).astype(np.float32) * 0.5
        fast = wsola(tone, 1.25, rate)
        self.assertAlmostEqual(len(fast) / rate, 1.6, places=2)
        spectrum = np.abs(np.fft.rfft(fast[2400:-2400]))
        self.assertAlmostEqual(np.argmax(spectrum) * rate / len(fast[2400:-2400]), 200, delta=3)


class DubTests(unittest.IsolatedAsyncioTestCase):
    async def dub(self, seconds_per_word, text='So we test. Then we stop.', duration=10):
        tts = FakeTTS(seconds=lambda t: seconds_per_word * len(t.split()))
        stt = FakeSTT(tts)
        meta = {'diarize': False, 'model_text': text, 'annotations': annotate(text, False)}
        timing = types.SimpleNamespace(_model=types.SimpleNamespace(generate=lambda path, **kw: tokens(
            (' so', 1.0, 1.2), (' we', 1.2, 1.4), (' test.', 1.4, 1.9), (' then', 6.0, 6.2), (' we', 6.2, 6.4),
            (' stop.', 6.4, 6.9))))
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder:
            recording = Path(folder) / 'r.wav'
            sf.write(recording, np.zeros(16000 * duration, dtype=np.float32), 16000)
            with patch('omlx.transcription.voice_synthesis.speaker_activity', return_value=runs((60, [0]))):
                events = [e async for e in dub_parts(stt, types.SimpleNamespace(_model=tts), recording, meta,
                                                     timing_engine=timing)]
        return events[-1]

    async def test_phrases_start_where_the_original_did_and_the_track_is_as_long(self):
        _, track, rate, stats = await self.dub(0.3)
        self.assertEqual(len(track), 10 * rate + 1)
        voiced = np.flatnonzero(np.abs(track) > 0.01)
        self.assertAlmostEqual(voiced[0] / rate, 1.05, delta=0.06)   # tidy keeps 50 ms of lead-in
        second = voiced[voiced > 3 * rate]
        self.assertAlmostEqual(second[0] / rate, 6.05, delta=0.06)
        self.assertEqual(stats['stretched'], 0)
        self.assertEqual(stats['timing'], 'parakeet')

    async def test_too_long_phrases_are_sped_up_and_never_overlap(self):
        _, track, rate, stats = await self.dub(1.6)   # 4.8 s of speech for slots of 3.9 and 4 s
        self.assertEqual(stats['stretched'], 1)
        self.assertLessEqual(len(track), 10 * rate + 1, 'nothing runs past the end of the video')
        self.assertEqual(stats['late_max'], 0.0)


class CacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_speaking_then_dubbing_generates_nothing_twice(self):
        text = 'So we test. Then we stop.'
        meta = {'diarize': False, 'model_text': text, 'annotations': annotate(text, False)}
        timing = types.SimpleNamespace(_model=types.SimpleNamespace(generate=lambda path, **kw: tokens(
            (' so', 1.0, 1.2), (' we', 1.2, 1.4), (' test.', 1.4, 1.9), (' then', 6.0, 6.2), (' we', 6.2, 6.4),
            (' stop.', 6.4, 6.9))))
        tts = FakeTTS(seconds=lambda t: 0.3 * len(t.split()))
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder:
            recording = Path(folder) / 'r.wav'
            sf.write(recording, np.zeros(16000 * 10, dtype=np.float32), 16000)
            with patch('omlx.transcription.voice_synthesis.speaker_activity', return_value=runs((60, [0]))):
                spoken = [e async for e in synthesize_parts(FakeSTT(tts), types.SimpleNamespace(_model=tts),
                                                            recording, meta, timing_engine=timing)]
                first = len(tts.calls)
                *_, (_, track, rate, stats) = [e async for e in dub_parts(
                    FakeSTT(tts), types.SimpleNamespace(_model=tts), recording, meta, timing_engine=timing)]
                self.assertEqual(len(tts.calls), first, 'dubbing reused every spoken piece')
                self.assertEqual((stats['generated'], stats['from_cache']), (0, 2))
                self.assertTrue((Path(folder) / 'r.speech').is_dir())
        self.assertEqual(first, 2)
        audio = [e for e in spoken if e[0] == 'audio']
        self.assertEqual(len(audio), 2, 'two phrases: the original pause between them is real')
        pause = len(audio[0][1]) / 24000 - 0.9
        self.assertAlmostEqual(pause, 1.0, places=2, msg='the 4 s pause of the original is capped at 1 s')

    def test_phrases_of_one_speaker_without_a_pause_are_joined(self):
        phrases = [{'start': 0, 'end': 1, 'speaker': 0, 'text': 'А.'}, {'start': 1.2, 'end': 2, 'speaker': 0, 'text': 'Б.'},
                   {'start': 2.1, 'end': 3, 'speaker': 1, 'text': 'В.'}, {'start': 5, 'end': 6, 'speaker': 1, 'text': 'Г.'}]
        self.assertEqual([(p['text'], p['start'], p['end']) for p in merge_phrases(phrases)],
                         [('А. Б.', 0, 2), ('В.', 2.1, 3), ('Г.', 5, 6)])


class FitTests(unittest.IsolatedAsyncioTestCase):
    async def test_long_translations_are_spoken_in_full_and_sped_up(self):
        source = 'So we test. Then we stop.'
        long = 'Отже, ми дуже ретельно все перевіряємо разом з усією командою, як і домовлялися.'
        end = 'Потім зупиняємось.'
        meta = {'diarize': False, 'model_text': source, 'annotations': annotate(source, False),
                'translation_annotations': [{'text': f'{long} {end}', 'marks': [], 'spans': []}],
                'target_language': 'Ukrainian'}
        timing = types.SimpleNamespace(_model=types.SimpleNamespace(generate=lambda path, **kw: tokens(
            (' so', 1.0, 1.2), (' we', 1.2, 1.4), (' test.', 1.4, 1.9), (' then', 3.0, 3.2), (' we', 3.2, 3.4),
            (' stop.', 3.4, 3.9))))
        tts = FakeTTS(seconds=lambda text: len(text) / 12)
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder, \
                patch('httpx.AsyncClient', side_effect=AssertionError('dubbing called the translator')), \
                patch('omlx.transcription.voice_synthesis.speaker_activity', return_value=runs((50, [0]))):
            recording = Path(folder) / 'r.wav'
            sf.write(recording, np.zeros(16000 * 4, dtype=np.float32), 16000)
            *_, (_, track, rate, stats) = [e async for e in dub_parts(
                FakeSTT(tts), types.SimpleNamespace(_model=tts), recording, meta, use_translation=True,
                timing_engine=timing)]

        self.assertEqual([call[0] for call in tts.calls], [long, end])
        self.assertEqual(stats['stretched'], 2)
        first, last = stats['speech_spans']
        self.assertLess(first[1] - first[0], len(long) / 12)
        self.assertLess(first[1], last[0])
        self.assertGreater(last[1], 4)
        self.assertAlmostEqual(len(track) / rate, last[1], places=4)


class ExportTests(unittest.TestCase):
    @unittest.skipUnless(recordings.tool('ffmpeg') and recordings.tool('ffprobe'), 'needs ffmpeg and ffprobe')
    def test_mixed_fragments_share_one_ordered_video_with_selected_size(self):
        ffmpeg = recordings.tool('ffmpeg')
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder:
            root = Path(folder)
            audio, video = root / 'first.wav', root / 'second.mp4'
            subprocess.run([ffmpeg, '-v', 'error', '-f', 'lavfi', '-i', 'sine=f=400:d=1', str(audio)], check=True)
            subprocess.run([ffmpeg, '-v', 'error', '-f', 'lavfi', '-i', 'color=red:s=960x540:d=1',
                            '-f', 'lavfi', '-i', 'sine=f=800:d=1', '-c:v', 'libx264', '-c:a', 'aac', str(video)],
                           check=True)
            output = asyncio.run(join_recording_parts([video, audio], root, 480))
            geometry = subprocess.check_output([recordings.tool('ffprobe'), '-v', 'error', '-select_streams', 'v:0',
                                                '-show_entries', 'stream=width,height', '-of', 'csv=p=0',
                                                str(output)], text=True).strip()
            self.assertEqual(geometry, '852,480')
            pictures = [subprocess.check_output([ffmpeg, '-v', 'error', '-ss', timestamp, '-i', str(output),
                                                  '-frames:v', '1', '-vf', 'scale=1:1', '-pix_fmt', 'rgb24',
                                                  '-f', 'rawvideo', 'pipe:1']) for timestamp in ('0.5', '1.5')]
            self.assertGreater(pictures[0][0], 200)
            self.assertEqual(pictures[1], b'\0\0\0')
            pcm = subprocess.check_output([ffmpeg, '-v', 'error', '-i', str(output), '-map', '0:a:0',
                                           '-ac', '1', '-ar', '16000', '-f', 's16le', 'pipe:1'])
            samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32)
            frequencies = [np.abs(np.fft.rfft(samples[start:start + 4000])).argmax() * 4
                           for start in (4000, 20000)]
            self.assertEqual(frequencies, [800, 400])

    @unittest.skipUnless(recordings.tool('ffmpeg') and recordings.tool('ffprobe'), 'needs ffmpeg and ffprobe')
    def test_joined_audio_metadata_describes_every_part(self):
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder:
            root = Path(folder)
            paths = [root / 'first.wav', root / 'second.wav']
            for path in paths:
                sf.write(path, np.full(16000, 0.1, dtype=np.float32), 16000)

            output = asyncio.run(join_recording_parts(paths, root, 0))
            self.assertEqual(output.suffix, '.flac')
            self.assertEqual(sf.info(output).duration, 2.0)

    @unittest.skipUnless(recordings.tool('ffmpeg'), 'needs ffmpeg')
    def test_video_is_kept_with_the_complete_dub_even_when_audio_runs_longer(self):
        ffmpeg = recordings.tool('ffmpeg')
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder, \
                patch.object(recordings, '_directory', return_value=Path(folder)):
            source = Path(folder) / 'upload.m4a'  # video uploads are saved under this name
            subprocess.run([ffmpeg, '-v', 'error', '-f', 'lavfi', '-i', 'color=c=blue:s=64x64:d=2', '-f', 'lavfi',
                            '-i', 'sine=f=300:d=2', '-shortest', '-c:v', 'libx264', '-c:a', 'aac', str(source)],
                           check=True)
            audio_id = recordings.store(source)
            self.assertEqual(recordings.video(audio_id).suffix, '.mp4')
            files = export(np.zeros(72000, dtype=np.float32), 24000, audio_id)
            self.assertEqual(recordings.dub_file(audio_id, 'video'), files['video'])
            probe = subprocess.run([recordings.tool('ffprobe'), '-v', 'error', '-show_entries', 'stream=codec_type',
                                    '-of', 'csv=p=0', str(files['video'])], capture_output=True, text=True).stdout
            self.assertEqual(sorted(probe.split()), ['audio', 'video'])
            probe = subprocess.run([recordings.tool('ffprobe'), '-v', 'error', '-select_streams', 'a:0',
                                    '-show_entries', 'stream=duration', '-of', 'csv=p=0', str(files['video'])],
                                   check=True, capture_output=True, text=True)
            self.assertAlmostEqual(float(probe.stdout), 3.0, places=2)

    def test_audio_upload_keeps_no_video_and_prune_removes_dub_files(self):
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder, \
                patch.object(recordings, '_directory', return_value=Path(folder)), \
                patch.object(recordings, 'MAX_RECORDINGS', 1):
            ids = []
            for index in range(2):
                source = Path(folder) / f's{index}.wav'
                sf.write(source, np.zeros(160, dtype=np.float32), 16000)
                ids.append(recordings.store(source, move=True))
                (Path(folder) / f'{ids[-1]}.dub.wav').write_bytes(b'x')
                (Path(folder) / f'{ids[-1]}.speech').mkdir()
                (Path(folder) / f'{ids[-1]}.speech' / 'a.npz').write_bytes(b'x')
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir()),
                             sorted([f'{ids[1]}.wav', f'{ids[1]}.dub.wav', f'{ids[1]}.speech']))
            self.assertIsNone(recordings.video(ids[1]))


if __name__ == '__main__':
    unittest.main()

