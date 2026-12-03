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
from omlx.transcription.voice_synthesis import (frame_budget, piece_score, reference_spans, split_pieces,
                                                synthesize, synthesize_parts, tidy)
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


WORDS = lambda text: 0.4 * len(text.split())  # a believable speaking rate


class FakeTTS:
    sample_rate = 24000

    def __init__(self, seconds=0.1, says=None):
        self.calls, self.references, self.seconds = [], [], seconds
        self.says = says or (lambda text, seed: text)  # what the generated audio "contains"
        self.spoken = None

    def encode_reference_audio(self, path):
        audio, rate = sf.read(path)
        self.references.append(round(len(audio) / rate, 2))
        return f'codes-{len(self.references)}'

    def generate(self, text, ref_audio_codes=None, ref_text=None, references=None, seed=None, **kwargs):
        if references is not None:
            self.calls.append((text, [r['codes'] for r in references], [r['text'] for r in references]))
        else:
            self.calls.append((text, ref_audio_codes, ref_text))
        self.spoken = self.says(text, seed)
        seconds = self.seconds(text) if callable(self.seconds) else self.seconds
        yield types.SimpleNamespace(audio=np.ones(int(seconds * 24000), dtype=np.float32) * 0.1)


class FakeSTT:
    def __init__(self, tts=None):
        self._model = object()
        self.heard, self.checks, self.tts = [], [], tts

    async def transcribe(self, path, language=None, task=None, prompt=None):
        if Path(path).name == 'check.wav':  # a synthesised piece being verified
            self.checks.append(language)
            return {'text': self.tts.spoken}
        self.heard.append((task, language))
        return {'text': f'зразок <ev:breath> {len(self.heard)}'}


class SynthesisTests(unittest.IsolatedAsyncioTestCase):
    async def test_short_solo_fragment_can_provide_a_reference(self):
        text = 'Перевіримо озвучку.'
        tts = FakeTTS()
        stt = FakeSTT(tts)
        probs = runs((10, [0, 1]), (4, [1]), (3, []), (5, [0, 1]))
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder, patch(
                'omlx.transcription.voice_synthesis.speaker_activity', return_value=probs):
            recording = Path(folder) / 'r.wav'
            sf.write(recording, np.full(16000 * 2, 0.1, dtype=np.float32), 16000)
            await synthesize(stt, types.SimpleNamespace(_model=tts), recording,
                             {'annotations': [{'text': text}]}, verify_speech=False)

        self.assertEqual(tts.references, [0.32])
        self.assertEqual(tts.calls, [(text, 'codes-1', 'зразок 1')])

    async def test_optional_verification_skips_asr_and_does_not_cache_unchecked_audio(self):
        text = 'Перевіримо повний текст українською.'
        meta = {'annotations': [{'text': text}]}
        tts = FakeTTS(seconds=2, says=lambda text, seed: 'Wrong language entirely' if seed == 7 else text)
        stt = FakeSTT(tts)
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder, patch(
                'omlx.transcription.voice_synthesis.speaker_activity', return_value=runs((60, [0]))):
            recording = Path(folder) / 'r.wav'
            sf.write(recording, np.zeros(16000 * 6, dtype=np.float32), 16000)
            await synthesize(stt, types.SimpleNamespace(_model=tts), recording, meta, verify_speech=False)
            self.assertEqual(len(tts.calls), 1)
            self.assertEqual(stt.checks, [])
            self.assertFalse(Path(folder, 'r.speech').exists())

            await synthesize(stt, types.SimpleNamespace(_model=tts), recording, meta)
            self.assertEqual(len(tts.calls), 3)
            self.assertEqual(stt.checks, [None, None])
            self.assertEqual(len(list(Path(folder, 'r.speech').glob('*.npz'))), 1)

    async def test_omnivoice_reuses_reference_and_gets_the_translation_language(self):
        class OmniVoice(FakeTTS):
            model_type = 'omnivoice'
            audio_tokenizer = object()

            def generate(self, text, *, language, ref_tokens, ref_text):
                self.calls.append((text, language, ref_tokens, ref_text))
                self.spoken = text
                yield types.SimpleNamespace(audio=np.full(4800, 0.1, dtype=np.float32))

        source = 'First. Then we go.'
        translation = 'Так. Потім ідемо.'
        meta = {'diarize': False, 'model_text': source, 'annotations': [{'text': source}],
                'target_language': 'Ukrainian', 'translation_annotations': [{'text': translation}]}
        tts = OmniVoice()
        stt = FakeSTT(tts)
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder, patch(
                'omlx.transcription.voice_synthesis.speaker_activity', return_value=runs((60, [0]))), patch(
                'mlx_audio.tts.models.omnivoice.utils.create_voice_clone_prompt', return_value='tokens') as encode:
            recording = Path(folder) / 'r.wav'
            sf.write(recording, np.zeros(16000 * 6, dtype=np.float32), 16000)
            wav, _ = await synthesize(stt, types.SimpleNamespace(_model=tts), recording, meta,
                                      use_translation=True, language='en')
        self.assertEqual(wav[:4], b'RIFF')
        encode.assert_called_once()
        self.assertIs(encode.call_args.kwargs['tokenizer'], tts.audio_tokenizer)
        self.assertEqual(' '.join(call[0] for call in tts.calls), translation)
        self.assertTrue(all(call[1:] == ('uk', 'tokens', 'зразок 1') for call in tts.calls))
        self.assertEqual(stt.heard, [('asr', 'en')])

    async def test_each_speaker_gets_its_own_reference_and_tags_reach_higgs(self):
        probs = runs((60, [0]), (60, [1]))
        meta = {'diarize': True, 'model_text': '<spk:0> Перший мовець. <spk:1> Другий <ev:laughter> мовець.',
                'annotations': [
                    {'speaker': 0, 'text': 'Перший мовець.', 'marks': [], 'spans': []},
                    {'speaker': 1, 'text': 'Другий мовець.', 'spans': [],
                     'marks': [{'tag': '<ev:laughter>', 'kind': 'event', 'name': 'laughter', 'word': 1, 'char': 6}]},
                ]}
        tts = FakeTTS()
        stt = FakeSTT(tts)
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder:
            recording = Path(folder) / 'r.wav'
            sf.write(recording, np.zeros(16000 * 10, dtype=np.float32), 16000)
            with patch('omlx.transcription.voice_synthesis.speaker_activity', return_value=probs):
                wav, info = await synthesize(stt, types.SimpleNamespace(_model=tts), recording, meta, language='uk')
        self.assertEqual(wav[:4], b'RIFF')
        self.assertEqual(info['parts'], 2)
        self.assertEqual(tts.references, [4.8, 4.8])
        self.assertEqual(stt.heard, [('asr', 'uk'), ('asr', 'uk')])
        self.assertEqual(stt.checks, [None, None], 'every piece is verified with language detection')
        self.assertEqual(tts.calls[0], ('Перший мовець.', 'codes-1', 'зразок 1'))
        self.assertEqual(tts.calls[1], ('Другий <|sfx:laughter|>Ха-ха, мовець.', 'codes-2', 'зразок 2'))

    async def test_long_scripts_stream_part_by_part_with_progress(self):
        probs = runs((60, [0]))
        text = ''.join(f'Це досить довге речення номер {i} для перевірки. ' for i in range(300))
        meta = {'diarize': False, 'model_text': '', 'annotations': [{'text': text, 'marks': [], 'spans': []}]}
        tts = FakeTTS()
        stt = FakeSTT(tts)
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
        tts = FakeTTS()
        stt = FakeSTT(tts)
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder:
            recording = Path(folder) / 'r.wav'
            sf.write(recording, np.zeros(16000 * 5, dtype=np.float32), 16000)
            with patch('omlx.transcription.voice_synthesis.speaker_activity', return_value=probs):
                await synthesize(stt, types.SimpleNamespace(_model=tts), recording, meta, use_translation=True)
                self.assertEqual(tts.calls[0][0], 'Yes.')


class ConsistencyTests(unittest.IsolatedAsyncioTestCase):
    def test_score_rejects_the_wrong_language_and_garbled_pieces(self):
        self.assertEqual(piece_score('<|emotion:enthusiasm|>Добрий день усім.', 'Добрий день, усім!'), 1.0)
        self.assertEqual(piece_score('Добрий день усім.', 'Good afternoon everyone.'), 0.0)
        self.assertLess(piece_score('Ми запустили три нові продукти.', 'Ми запустили.'), 0.6)
        self.assertEqual(piece_score('<|sfx:laughter|>', ''), 1.0)

    def test_tidy_trims_silence_and_evens_out_loudness(self):
        rate = 24000
        quiet = np.concatenate([np.zeros(rate), np.sin(np.arange(rate) / 5) * 0.05, np.zeros(rate)])
        loud = np.concatenate([np.zeros(100), np.sin(np.arange(rate) / 5) * 0.5, np.zeros(rate // 2)])
        a, b = tidy(quiet, rate), tidy(loud, rate)
        self.assertLess(len(a), 1.2 * rate)
        self.assertLess(len(b), 1.2 * rate)
        self.assertAlmostEqual(float(np.sqrt(np.mean(a[2400:-3000] ** 2))),
                               float(np.sqrt(np.mean(b[2400:-3000] ** 2))), places=2)

    async def speak(self, tts, text):
        stt = FakeSTT(tts)
        meta = {'diarize': False, 'model_text': '', 'annotations': [{'text': text, 'marks': [], 'spans': []}]}
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder:
            recording = Path(folder) / 'r.wav'
            sf.write(recording, np.zeros(16000 * 5, dtype=np.float32), 16000)
            with patch('omlx.transcription.voice_synthesis.speaker_activity', return_value=runs((60, [0]))), \
                    patch('omlx.transcription.voice_synthesis.MAX_PIECE_CHARS', 30), \
                    patch('omlx.transcription.voice_synthesis.split_pieces',
                          side_effect=lambda t: [p.strip() + '.' for p in t.split('.') if p.strip()]):
                return [e for e in [x async for x in synthesize_parts(stt, types.SimpleNamespace(_model=tts),
                                                                     recording, meta)] if e[0] == 'audio']

    async def test_a_piece_spoken_in_english_is_regenerated(self):
        tts = FakeTTS(says=lambda text, seed: 'Good afternoon everyone' if seed == 7 else text)
        parts = await self.speak(tts, 'Добрий день усім.')
        self.assertEqual(len(parts), 1)
        self.assertEqual([call[0] for call in tts.calls], ['Добрий день усім.'] * 2)

    async def test_the_first_good_piece_anchors_the_voice_for_the_rest(self):
        tts = FakeTTS(seconds=WORDS)
        long = 'Перше довге речення має вісім слів чи навіть більше'
        await self.speak(tts, f'{long}. Друге речення тут. Третє речення тут.')
        self.assertEqual(tts.calls[0][1], 'codes-1')
        self.assertEqual(tts.calls[1][1:], (['codes-1', 'codes-2'], ['зразок 1', long + '.']))
        self.assertEqual(tts.calls[2][1], ['codes-1', 'codes-2'], 'a fixed anchor, not the previous piece')

    async def test_a_short_opening_reply_waits_for_the_speakers_longer_piece(self):
        tts = FakeTTS(seconds=WORDS)
        long = 'Ось друге речення, яке має вісім слів або більше'
        parts = await self.speak(tts, f'Гаразд. {long}.')
        self.assertEqual([call[0] for call in tts.calls], [long + '.', 'Гаразд.'])
        self.assertEqual(tts.calls[1][1], ['codes-1', 'codes-2'], 'the short reply follows the anchor')
        self.assertEqual(len(parts), 2, 'both pieces are still yielded, in order')


    async def test_a_reply_the_anchor_starts_with_is_tried_without_it_first(self):
        # With the anchor "Гаразд. Тобто …" Higgs read the whole anchor again for "Гаразд.".
        tts = FakeTTS(seconds=WORDS)
        long = 'Гаразд, тобто класів має бути, насправді це один клас'
        await self.speak(tts, f'{long}. Гаразд.')
        self.assertEqual(tts.calls[1][1], ['codes-2', 'codes-1'], 'the anchor goes before the original reference')

    async def test_when_the_anchor_keeps_failing_the_last_try_goes_without_it(self):
        long = 'Перше довге речення має вісім слів чи навіть більше'
        tts = FakeTTS(seconds=WORDS, says=lambda text, seed: text if text.startswith('Перше') or seed == 209
                      else 'Thank you')
        await self.speak(tts, f'{long}. Ні, дякую.')
        self.assertEqual([call[1] for call in tts.calls[1:]],
                         [['codes-1', 'codes-2'], ['codes-1', 'codes-2'], 'codes-1'])

    def test_judge_short_replies_by_alphabet_and_length_only(self):
        from omlx.transcription.voice_synthesis import judge
        self.assertEqual(judge('Гаразд.', 'Хараст.', 0.9), 1.0)
        self.assertEqual(judge('Гаразд.', 'That is.', 0.9), 0.0)
        self.assertEqual(judge('Гаразд.', 'Гаразд.', 23.0), -1.0, 'a run-on is never preferred')
        self.assertEqual(judge('Ні, ні, ні, тож JSON, який ми встановимо', 'Ні, ні, ні, тож JSON, який ми встановимо', 4.0), 1.0)

    def test_frame_budget_bounds_short_replies(self):
        self.assertLess(frame_budget('Гаразд.'), 25 * 5)
        self.assertGreater(frame_budget(' '.join(['слово'] * 60)), 25 * 50)
        self.assertEqual(frame_budget('слово ' * 1000), 4096)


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
