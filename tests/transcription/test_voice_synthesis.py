# SPDX-License-Identifier: Apache-2.0
"""Kept recordings, voice references and synthesis orchestration (models stubbed)."""
import asyncio
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import soundfile as sf

import omlx.transcription.microphone_diarization as mic
from omlx.transcription import recordings
from omlx.transcription.voice_synthesis import reference_spans, split_pieces, synthesize, synthesize_parts
from tests.transcription.test_microphone_diarization import ARTIFACTS, Engine, Socket, interval_previews


def runs(*items, slots=8):
    rows = []
    for frames, active in items:
        row = np.zeros(slots, dtype=np.float32)
        for slot in active:
            row[slot] = 0.9
        rows.extend([row] * frames)
    return np.stack(rows)


class ReferenceTests(unittest.TestCase):
    def test_longest_solo_stretch_per_speaker_capped_at_ten_seconds(self):
        probs = runs((50, [0]), (20, [0, 1]), (200, [1]), (10, []), (30, [0]))
        spans = reference_spans(probs)
        self.assertEqual(spans[0], (0.0, 4.0))
        start, end = spans[1]
        self.assertAlmostEqual(start, 5.6)
        self.assertAlmostEqual(end - start, 10.0)

    def test_overlap_only_or_too_short_gives_no_reference(self):
        self.assertEqual(reference_spans(runs((40, [0, 1]), (5, [2]))), {})

    def test_pieces_keep_sentences_whole(self):
        text = '<|emotion:sadness|>Перше речення. Друге речення! Третє?'
        self.assertEqual(split_pieces(text, limit=40), ['<|emotion:sadness|>Перше речення.',
                                                        'Друге речення! Третє?'])


class RecordingsTests(unittest.TestCase):
    def test_store_moves_wav_and_rejects_bad_or_missing_ids(self):
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder, \
                patch.object(recordings, '_directory', return_value=Path(folder)):
            source = Path(folder) / 'source.wav'
            sf.write(source, np.zeros(1600, dtype=np.float32), 16000)
            audio_id = recordings.store(source, move=True)
            self.assertTrue(recordings.path(audio_id).exists())
            self.assertFalse(source.exists())
            with self.assertRaises(ValueError):
                recordings.path('../../etc/passwd')
            with self.assertRaises(FileNotFoundError):
                recordings.path('0' * 32)

    def test_prune_keeps_only_the_newest(self):
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder, \
                patch.object(recordings, '_directory', return_value=Path(folder)), \
                patch.object(recordings, 'MAX_RECORDINGS', 2):
            ids = []
            for index in range(3):
                source = Path(folder) / f's{index}.wav'
                sf.write(source, np.zeros(160, dtype=np.float32), 16000)
                ids.append(recordings.store(source, move=True))
            self.assertEqual(len(list(Path(folder).glob('*.wav'))), 2)


class FakeTTS:
    sample_rate = 24000

    def __init__(self):
        self.calls, self.references = [], []

    def encode_reference_audio(self, path):
        audio, _ = sf.read(path)
        self.references.append(round(len(audio) / 16000, 2))
        return f'codes-{len(self.references)}'

    def generate(self, text, ref_audio_codes, ref_text, **kwargs):
        self.calls.append((text, ref_audio_codes, ref_text))
        yield types.SimpleNamespace(audio=np.ones(2400, dtype=np.float32) * 0.1)


class FakeSTT:
    def __init__(self):
        self._model = object()
        self.heard = []

    async def transcribe(self, path, language=None, task=None, prompt=None):
        self.heard.append((task, language))
        return {'text': f'зразок <ev:breath> {len(self.heard)}'}


class SynthesisTests(unittest.IsolatedAsyncioTestCase):
    async def test_each_speaker_gets_its_own_reference_and_tags_reach_higgs(self):
        probs = runs((60, [0]), (60, [1]))
        meta = {'diarize': True, 'model_text': '<spk:0> Перший мовець. <spk:1> Другий <ev:laughter> мовець.',
                'annotations': [
                    {'speaker': 0, 'text': 'Перший мовець.', 'marks': [], 'spans': []},
                    {'speaker': 1, 'text': 'Другий мовець.', 'spans': [],
                     'marks': [{'tag': '<ev:laughter>', 'kind': 'event', 'name': 'laughter', 'word': 1, 'char': 6}]},
                ]}
        stt, tts = FakeSTT(), FakeTTS()
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder:
            recording = Path(folder) / 'r.wav'
            sf.write(recording, np.zeros(16000 * 10, dtype=np.float32), 16000)
            with patch('omlx.transcription.voice_synthesis.speaker_activity', return_value=probs):
                wav, info = await synthesize(stt, types.SimpleNamespace(_model=tts), recording, meta, language='uk')
        self.assertEqual(wav[:4], b'RIFF')
        self.assertEqual(info['parts'], 2)
        self.assertEqual(tts.references, [4.8, 4.8])
        self.assertEqual(stt.heard, [('asr', 'uk'), ('asr', 'uk')])
        self.assertEqual(tts.calls[0], ('Перший мовець.', 'codes-1', 'зразок 1'))
        self.assertEqual(tts.calls[1], ('Другий <|sfx:laughter|>Ха-ха, мовець.', 'codes-2', 'зразок 2'))

    async def test_long_scripts_stream_part_by_part_with_progress(self):
        probs = runs((60, [0]))
        sentence = 'Це досить довге речення для перевірки. '
        meta = {'diarize': False, 'model_text': '', 'annotations': [{'text': sentence * 300, 'marks': [], 'spans': []}]}
        stt, tts = FakeSTT(), FakeTTS()
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder:
            recording = Path(folder) / 'r.wav'
            sf.write(recording, np.zeros(16000 * 5, dtype=np.float32), 16000)
            events = []
            with patch('omlx.transcription.voice_synthesis.speaker_activity', return_value=probs):
                async for event in synthesize_parts(stt, types.SimpleNamespace(_model=tts), recording, meta):
                    events.append(event[0] if event[0] == 'audio' else event[1])
        audio_parts = events.count('audio')
        self.assertGreater(audio_parts, 20, '12 000 characters must be split, not rejected')
        self.assertEqual(len(tts.calls), audio_parts)
        self.assertTrue(all(len(call[0]) <= 350 for call in tts.calls))
        self.assertIn(f'Озвучую частину {audio_parts} з {audio_parts}', ' '.join(e for e in events if e != 'audio'))

    async def test_translation_is_spoken_when_requested(self):
        probs = runs((60, [0]))
        meta = {'diarize': False, 'model_text': 'Так.', 'annotations': [{'text': 'Так.', 'marks': [], 'spans': []}],
                'translation_annotations': [{'text': 'Yes.', 'marks': [], 'spans': []}]}
        stt, tts = FakeSTT(), FakeTTS()
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder:
            recording = Path(folder) / 'r.wav'
            sf.write(recording, np.zeros(16000 * 5, dtype=np.float32), 16000)
            with patch('omlx.transcription.voice_synthesis.speaker_activity', return_value=probs):
                await synthesize(stt, types.SimpleNamespace(_model=tts), recording, meta, use_translation=True)
                self.assertEqual(tts.calls[0][0], 'Yes.')


class MicKeepsRecordingTests(unittest.IsolatedAsyncioTestCase):
    async def test_final_result_carries_the_kept_recording_id(self):
        socket, engine = Socket(), Engine()
        stored = []

        async def inference(engine, path, *args, **kwargs):
            try:
                yield 'data: ' + json.dumps({'type': 'transcript.text.done', 'text': 'Так.', 'segments': [],
                                             'model_text': 'Так.'})
            finally:
                Path(path).unlink(missing_ok=True)

        def fake_store(path, move=False):
            stored.append((Path(path).suffix, move))
            Path(path).unlink(missing_ok=True)
            return 'f' * 32

        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as directory, interval_previews(), \
                patch.object(mic, 'transcription_events', inference), patch.object(mic, 'store_recording', fake_store):
            await socket.feed({'bytes': b'\x10\x00' * 3200})
            await socket.feed({'text': '{"type":"stop"}'})
            await asyncio.wait_for(mic.run_microphone_session(socket, engine, 'm', directory, 10_000_000,
                                                              diarize=False), 2)
            self.assertEqual(list(Path(directory).glob('*.wav')), [])
        self.assertEqual(stored, [('.wav', True)])
        self.assertEqual(socket.sent[-1]['audio_id'], 'f' * 32)


if __name__ == '__main__':
    unittest.main()
