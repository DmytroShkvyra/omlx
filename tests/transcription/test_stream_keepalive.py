# SPDX-License-Identifier: Apache-2.0
"""Meeting streams stay readable during silent analysis and release cancelled work."""
import asyncio
import inspect
import io
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import AsyncMock, patch

import anyio
from fastapi import UploadFile

from omlx import server
from omlx.transcription import routes


class MeetingKeepaliveTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.closed = asyncio.Event()
        self.waiting = asyncio.Event()
        self.release = asyncio.Event()
        self.status = 'data: {"type":"transcript.status","message":"Analyzing"}\n\n'
        self.done = 'data: {"type":"transcript.text.done","text":"Complete"}\n\n'
        self.calls = 0

        async def events(engine, path, *args, **kwargs):
            try:
                yield self.status
                self.calls += 1
                self.waiting.set()
                await self.release.wait()
                yield self.done
            finally:
                # Cleanup must survive Starlette's cancelled response scope.
                await asyncio.sleep(0.001)
                Path(path).unlink(missing_ok=True)
                self.closed.set()

        engine = types.SimpleNamespace(_model=object())
        pool = types.SimpleNamespace(get_engine=AsyncMock(return_value=engine))
        keepalive = server._with_sse_keepalive
        for mock in [
            patch.object(routes.audio, '_resolve_model', return_value='nemotron'),
            patch.object(routes.audio, '_get_engine_pool', return_value=pool),
            patch.object(routes, 'STTEngine', types.SimpleNamespace),
            patch.object(routes, 'is_nemotron_model', return_value=True),
            patch.object(routes, 'runtime_directory', return_value=Path(self.directory.name)),
            patch.object(routes, 'transcription_events', side_effect=events),
            patch.object(server, '_with_sse_keepalive',
                         side_effect=lambda *args, **kwargs: keepalive(*args, interval=0.01, **kwargs)),
        ]:
            mock.start()
            self.addCleanup(mock.stop)

    async def response(self):
        # Resolve FastAPI form defaults for a direct handler call.
        options = {name: parameter.default.default
                   for name, parameter in inspect.signature(routes.diarize).parameters.items()}
        options.update(file=UploadFile(io.BytesIO(b'fixture'), filename='meeting.wav'),
                       model='nemotron', stream=True, translate='true')
        return await routes.diarize(**options)

    async def test_silent_translation_keeps_single_pending_read_and_preserves_result(self):
        response = await self.response()
        stream = response.body_iterator
        self.assertEqual(await anext(stream), self.status)
        for _ in range(3):
            self.assertEqual(await asyncio.wait_for(anext(stream), 0.3), ': keep-alive\n\n')
        self.assertEqual(self.calls, 1, 'heartbeats must not restart or cancel inference')
        self.release.set()
        remaining = [event async for event in stream]
        payloads = [json.loads(event[6:]) for event in remaining if event.startswith('data: ')]
        self.assertEqual(payloads, [{'type': 'transcript.text.done', 'text': 'Complete'}])
        self.assertTrue(self.closed.is_set())
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])

    async def test_close_after_initial_status_closes_prefetched_generator(self):
        response = await self.response()
        stream = response.body_iterator
        self.assertEqual(await anext(stream), self.status)
        await stream.aclose()
        self.assertTrue(self.closed.is_set())
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])

    async def test_cancelled_response_cleans_pending_analysis_and_upload(self):
        response = await self.response()
        stream = response.body_iterator
        self.assertEqual(await anext(stream), self.status)
        with anyio.CancelScope() as scope:
            self.assertEqual(await anext(stream), ': keep-alive\n\n')
            scope.cancel()
            await anext(stream)
        self.assertTrue(self.waiting.is_set())
        self.assertTrue(self.closed.is_set())
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
