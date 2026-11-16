# SPDX-License-Identifier: Apache-2.0
"""A looping Nemotron decode is bounded by the audio length (live mic windows, segmented ASR)."""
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
from omlx.engine.stt import STTEngine
from omlx.transcription.diarization import DEFAULT_MAX_TOKENS, token_budget
from tests.transcription.test_microphone_diarization import ARTIFACTS, Engine, Socket, interval_previews


class BudgetTests(unittest.TestCase):
    def test_budget_follows_the_audio_length(self):
        self.assertEqual(token_budget(10), 556)
        self.assertEqual(token_budget(0), 256)
        self.assertEqual(token_budget(3600), DEFAULT_MAX_TOKENS)
        self.assertEqual(token_budget(30, 400), 400, 'never above the caller limit')


class MicBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_every_mic_decode_gets_a_budget_for_its_window(self):
        socket, engine, budgets = Socket(), Engine(), []

        async def inference(engine, path, model, max_tokens, *args, **kwargs):
            try:
                budgets.append(max_tokens)
                yield 'data: ' + json.dumps({'type': 'transcript.text.done', 'text': 'Так.', 'segments': []})
            finally:
                Path(path).unlink(missing_ok=True)

        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as directory, patch.object(mic, 'PREVIEW_SECONDS', 1), \
                patch.object(mic, 'transcription_events', inference), interval_previews():
            task = asyncio.create_task(mic.run_microphone_session(socket, engine, 'test', directory, 100000))
            await socket.feed({'bytes': b'\x00\x00' * 32000})   # 2 s
            await asyncio.sleep(0.3)
            await socket.feed({'text': '{"type":"stop"}'})
            await asyncio.wait_for(task, 5)
        self.assertTrue(budgets)
        self.assertTrue(all(b <= token_budget(2.0) for b in budgets), budgets)


class SegmentedBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_segmented_nemotron_decode_is_bounded_per_segment(self):
        seen = []

        def generate(segment, **kwargs):
            seen.append((len(segment) / 16000, kwargs.get('max_tokens')))
            return types.SimpleNamespace(text='так ' * 10, language='uk')

        engine = STTEngine.__new__(STTEngine)
        engine._model = types.SimpleNamespace(generate=generate)
        engine._model_name = 'nemotron'
        engine._begin_activity = lambda *a, **k: 'a'

        async def finish(_):
            return None
        engine._finish_activity = finish
        with tempfile.TemporaryDirectory(dir=ARTIFACTS) as folder, \
                patch('omlx.transcription.runtime.is_nemotron_model', return_value=True):
            path = Path(folder) / 'a.wav'
            sf.write(path, (np.random.RandomState(0).randn(16000 * 8) * 0.1).astype(np.float32), 16000)
            chunks = [c async for c in engine._transcribe_stream_segmented(str(path), max_tokens=DEFAULT_MAX_TOKENS)]
            seen_with_limit = list(seen); seen.clear()
            [c async for c in engine._transcribe_stream_segmented(str(path))]
        self.assertEqual(seen, seen_with_limit, 'bounded without an explicit max_tokens too')
        self.assertTrue(chunks)
        for seconds, budget in seen:
            self.assertEqual(budget, token_budget(seconds))


if __name__ == '__main__':
    unittest.main()

