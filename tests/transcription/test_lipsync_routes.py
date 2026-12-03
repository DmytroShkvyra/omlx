# SPDX-License-Identifier: Apache-2.0
"""The existing dubbing endpoint preserves its result across optional inference."""
import json
from pathlib import Path
import types
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np
from fastapi import HTTPException
from omlx.transcription import routes


class Engine:
    def __init__(self):
        self._model = types.SimpleNamespace(encode_reference_audio=lambda: None)
        self.sessions = 0

    def _begin_activity(self, *args, **kwargs):
        return 'activity'

    async def _finish_activity(self, activity):
        pass

    def begin_diarize_session(self):
        self.sessions += 1

    def end_diarize_session(self):
        self.sessions -= 1


class RoutesTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.stt, self.tts = Engine(), Engine()
        self.pool = types.SimpleNamespace(get_model_ids=lambda: ['higgs'],
            get_engine=AsyncMock(side_effect=lambda name: self.stt if name == 'nemotron' else self.tts))
        self.request = types.SimpleNamespace(is_disconnected=AsyncMock(return_value=False))
        self.payload = dict(model='nemotron', mode='dub', audio_id='a' * 32,
                            meta={'annotations': [], 'model_text': ''})

        async def dub(*args, **kwargs):
            yield ('track', np.zeros(10), 10, {'speech_spans': [[0.1, 0.8]]})

        self.preflight = unittest.mock.Mock()
        for p in [patch.object(routes.audio, '_get_engine_pool', return_value=self.pool),
                  patch.object(routes.audio, '_resolve_model', side_effect=lambda x: x),
                  patch.object(routes, 'STTEngine', Engine),
                  patch('omlx.engine.tts.TTSEngine', Engine),
                  patch.object(routes, 'is_nemotron_model', return_value=True),
                  patch('omlx.transcription.recordings.path', return_value=Path('/tmp/test.wav')),
                  patch('omlx.transcription.recordings.video', return_value=Path('/tmp/test.mp4')),
                  patch('omlx.transcription.lipsync.runtime', self.preflight),
                  patch('omlx.transcription.dubbing.dub_parts', side_effect=dub),
                  patch('omlx.transcription.dubbing.export', return_value={'video': Path('/tmp/dub.mp4')})]:
            p.start()
            self.addCleanup(p.stop)

    async def events(self, **options):
        response = await routes.speak_transcription(self.request, {**self.payload, **options})
        return [json.loads(line) async for line in response.body_iterator]

    async def test_default_dubbing_never_calls_the_optional_worker(self):
        with patch('omlx.transcription.lipsync.postprocess') as worker:
            events = await self.events()
        self.preflight.assert_not_called()
        worker.assert_not_called()
        self.assertEqual([e['type'] for e in events], ['progress', 'dub', 'done'])

    async def test_enabled_pipeline_publishes_both_results_and_releases_tts_before_inference(self):
        async def worker(audio_id, spans, request, video_size):
            self.assertEqual(spans, [[0.1, 0.8]])
            self.assertEqual(self.stt.sessions, 0, 'model engines are no longer pinned')
            yield {'type': 'lipsync', 'video_url': '/synced', 'video_name': 'synced.mp4', 'stats': {'synced': 25}}
        with patch('omlx.transcription.lipsync.postprocess', side_effect=worker):
            events = await self.events(lipsync=True)
        dubs = [e for e in events if e['type'] == 'dub']
        self.assertEqual(len(dubs), 2)
        self.assertTrue(dubs[0]['video_url'].endswith('/video'))
        self.assertEqual(dubs[1]['video_url'], '/synced')
        self.assertEqual(dubs[1]['original_video_url'], dubs[0]['video_url'])
        self.assertEqual(dubs[1]['stats']['lipsync']['synced'], 25)
        self.assertEqual(events[-1]['type'], 'done')

    async def test_failed_postprocessing_is_a_warning_after_the_usable_dub(self):
        async def worker(*args):
            raise RuntimeError('model failed')
            yield
        with patch('omlx.transcription.lipsync.postprocess', side_effect=worker):
            events = await self.events(lipsync=True)
        self.assertEqual([e['type'] for e in events], ['progress', 'dub', 'warning', 'done'])
        self.assertTrue(events[1]['video_url'].endswith('/video'))

    async def test_invalid_requests_are_rejected_before_loading_speech_models(self):
        for options in [{'lipsync': 'true'}, {'lipsync': True, 'mode': 'speak'}]:
            with self.subTest(options=options), self.assertRaises(HTTPException) as caught:
                await self.events(**options)
            self.assertEqual(caught.exception.status_code, 400)
        self.pool.get_engine.assert_not_called()

    async def test_retry_uses_kept_dub_without_speech_or_translation_models(self):
        async def worker(audio_id, spans, request, video_size):
            self.assertEqual(spans, [[0.1, 0.8]])
            yield {'type': 'lipsync', 'video_url': '/synced', 'video_name': 'synced.mp4', 'stats': {'synced': 20}}
        with patch('omlx.transcription.recordings.dub_file', return_value=Path('/tmp/dub.wav')), \
                patch('soundfile.info', return_value=types.SimpleNamespace(duration=1.0)), \
                patch('omlx.transcription.lipsync.postprocess', side_effect=worker):
            response = await routes.lipsync_dub(self.request, {'audio_id': 'a' * 32, 'spans': [[0.1, 0.8]]})
            events = [json.loads(line) async for line in response.body_iterator]
        self.assertEqual([e['type'] for e in events], ['dub', 'done'])
        self.assertEqual(events[0]['stats']['lipsync']['synced'], 20)
        self.pool.get_engine.assert_not_called()

    async def test_retry_rejects_invalid_intervals_before_inference(self):
        with patch('omlx.transcription.recordings.dub_file', return_value=Path('/tmp/dub.wav')), \
                patch('omlx.transcription.lipsync.postprocess') as worker:
            with self.assertRaises(HTTPException) as caught:
                await routes.lipsync_dub(self.request, {'audio_id': 'a' * 32, 'spans': [[0, float('nan')]]})
            self.assertEqual(caught.exception.status_code, 400)
            worker.assert_not_called()
        self.pool.get_engine.assert_not_called()
