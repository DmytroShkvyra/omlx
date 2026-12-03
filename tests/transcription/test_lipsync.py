# SPDX-License-Identifier: Apache-2.0
"""Real subprocess/mux lifecycle, with neural inference replaced by a tiny worker."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import wave

from omlx.transcription import lipsync, recordings


class LipSyncTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.ffmpeg = recordings.tool('ffmpeg')
        if not self.ffmpeg:
            self.skipTest('FFmpeg is required for the actual mux test')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.audio_id = 'a' * 32
        self.source = self.folder / f'{self.audio_id}.video.mp4'
        subprocess.run([self.ffmpeg, '-v', 'error', '-y', '-f', 'lavfi', '-i',
                        'color=c=blue:s=160x120:r=25:d=0.4', '-c:v', 'libx264', str(self.source)], check=True)
        self.wav = self.folder / f'{self.audio_id}.dub.wav'
        for p in [self.wav, self.folder / f'{self.audio_id}.wav']:
            with wave.open(str(p), 'wb') as audio:
                audio.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                audio.writeframes(b'\0\0' * 6400)
        self.original = self.folder / f'{self.audio_id}.dub.mp4'
        self.original.write_bytes(self.source.read_bytes())
        self.worker = self.folder / 'fake_worker.py'
        self.worker.write_text('''import json, os, pathlib, subprocess, sys, time
j = json.loads(pathlib.Path(sys.argv[1]).read_text())
mode = os.environ.get('FAKE_SYNC_MODE', 'success')
if mode == 'stall':
    subprocess.Popen([sys.executable, '-c', "import time,pathlib; time.sleep(1); pathlib.Path(" + repr(os.environ['FAKE_CHILD_MARKER']) + ").write_text('orphan')"])
    print(json.dumps({'stage': 'sync', 'done': 1, 'synced': 0}), flush=True)
    time.sleep(120)
elif mode == 'failure':
    print(json.dumps({'stage': 'error', 'detail': 'inference failed'}), flush=True)
    sys.exit(1)
elif mode == 'bootstrap_failure':
    print("ModuleNotFoundError: No module named 'math'", file=sys.stderr, flush=True)
    sys.exit(1)
else:
    subprocess.run(['FFMPEG', '-v', 'error', '-y', '-i', j['video'], '-an', '-c:v', 'copy', j['out']], check=True)
    if mode != 'missing_done':
        print(json.dumps({'stage': 'done', 'frames': 10, 'synced': 0 if mode == 'no_face' else 10}), flush=True)
'''.replace("'FFMPEG'", repr(self.ffmpeg)))
        paths = {'python': Path(sys.executable), 'code': self.folder, 'mlx_code': self.folder,
                 'checkpoints': self.folder}
        self.processes = []
        self.launch_envs = []
        create = asyncio.create_subprocess_exec

        async def start(*args, **kwargs):
            self.launch_envs.append(kwargs.get('env'))
            if len(args) > 2 and args[1] == '-u':
                args = (*args[:2], str(self.worker), *args[3:])
            result = await create(*args, **kwargs)
            self.processes.append(result)
            return result

        for p in [patch.object(recordings, '_directory', return_value=self.folder),
                  patch.object(lipsync, 'runtime', return_value=paths),
                  patch.object(lipsync, '_GPU', asyncio.Lock()),
                  patch('asyncio.create_subprocess_exec', side_effect=start)]:
            p.start()
            self.addCleanup(p.stop)

    async def test_success_publishes_separate_muxed_file_and_keeps_regular_dub(self):
        events = [e async for e in lipsync.postprocess(self.audio_id, [[0, 0.4]])]
        self.assertEqual(events[-1]['type'], 'lipsync')
        synced = recordings.dub_file(self.audio_id, 'synced')
        self.assertTrue(synced.is_file())
        self.assertEqual(recordings.dub_file(self.audio_id, 'video'), self.original)
        self.assertEqual(recordings.dub_file(self.audio_id, 'audio'), self.wav)
        result = subprocess.run([recordings.tool('ffprobe'), '-v', 'error', '-show_entries',
                                 'stream=codec_type', '-of', 'json', str(synced)],
                                capture_output=True, check=True)
        self.assertEqual(sorted(s['codec_type'] for s in json.loads(result.stdout)['streams']), ['audio', 'video'])
        self.assertFalse(list(self.folder.glob('lipsync-*')), 'temporary files are removed')

    async def test_failure_or_missing_result_never_publishes_an_output(self):
        for mode in ['failure', 'missing_done', 'no_face']:
            with self.subTest(mode=mode), patch.dict(os.environ, {'FAKE_SYNC_MODE': mode}):
                with self.assertRaises((RuntimeError, ValueError)):
                    _ = [e async for e in lipsync.postprocess(self.audio_id, [[0, 0.4]])]
                self.assertTrue(self.original.exists())
                self.assertIsNone(recordings.dub_file(self.audio_id, 'synced'))
                self.assertFalse(list(self.folder.glob('lipsync-*')))

    async def test_app_python_paths_do_not_poison_the_worker(self):
        poisoned = {'PYTHONHOME': '/missing/App Bundle/Python', 'PYTHONPATH': '/missing/bundled/site-packages',
                    'PYTHONEXECUTABLE': '/missing/python', '__PYVENV_LAUNCHER__': '/missing/python',
                    'VIRTUAL_ENV': '/missing/venv', 'FAKE_SYNC_MODE': 'success'}
        with patch.dict(os.environ, poisoned):
            events = [e async for e in lipsync.postprocess(self.audio_id, [[0, 0.4]])]
        self.assertEqual(events[-1]['type'], 'lipsync')
        env = self.launch_envs[0]
        for name in poisoned:
            if name != 'FAKE_SYNC_MODE':
                self.assertNotIn(name, env)
        self.assertEqual(env['FAKE_SYNC_MODE'], 'success')
        self.assertEqual(env['PYTHONDONTWRITEBYTECODE'], '1')

    async def test_bootstrap_error_survives_temporary_directory_cleanup(self):
        with patch.dict(os.environ, {'FAKE_SYNC_MODE': 'bootstrap_failure'}):
            with self.assertRaisesRegex(RuntimeError, "No module named 'math'"):
                _ = [e async for e in lipsync.postprocess(self.audio_id, [[0, 0.4]])]
        log = self.folder / f'{self.audio_id}.lipsync-error.log'
        report = self.folder / f'{self.audio_id}.lipsync-error.json'
        self.assertIn('ModuleNotFoundError', log.read_text())
        self.assertEqual(json.loads(report.read_text())['returncode'], 1)
        self.assertFalse(list(self.folder.glob('lipsync-*')))
        self.assertTrue(self.original.exists())

    def test_only_the_bounded_tail_of_stderr_is_retained(self):
        path = self.folder / 'large.log'
        path.write_bytes(b'x' * 100000 + b'\nfinal error\n')
        tail = lipsync.stderr_tail(path)
        self.assertEqual(len(tail.encode()), 64 * 1024)
        self.assertTrue(tail.endswith('final error\n'))

    async def test_cancellation_stops_worker_and_child_and_removes_temporary_files(self):
        marker = self.folder / 'orphan'
        with patch.dict(os.environ, {'FAKE_SYNC_MODE': 'stall', 'FAKE_CHILD_MARKER': str(marker)}):
            stream = lipsync.postprocess(self.audio_id, [[0, 0.4]])
            await stream.__anext__()  # initial progress
            progress = await stream.__anext__()  # the worker has started its child
            self.assertEqual(progress['type'], 'progress')
            await stream.aclose()
        self.assertIsNotNone(self.processes[0].returncode)
        await asyncio.sleep(1.2)
        self.assertFalse(marker.exists(), 'the child process must not outlive cancellation')
        self.assertFalse(list(self.folder.glob('lipsync-*')))
        self.assertTrue(self.original.exists())

    async def test_disconnected_request_never_starts_inference(self):
        class Request:
            async def is_disconnected(self):
                return True
        with self.assertRaises(asyncio.CancelledError):
            _ = [e async for e in lipsync.postprocess(self.audio_id, [], Request())]
        self.assertFalse(self.processes)


class RuntimeTests(unittest.TestCase):
    def test_retry_intervals_must_be_finite_positive_pairs(self):
        self.assertEqual(lipsync.speech_spans([[0, 0.5], [1, 2]]), [[0, 0.5], [1, 2]])
        self.assertIsNone(lipsync.speech_spans(None))
        for value in ('all', [[0]], [[True, 2]], [[-1, 2]], [[2, 1]], [[0, float('nan')]],
                      [[0, float('inf')]], [[]] * 10001):
            with self.subTest(value=str(value)[:50]), self.assertRaises(ValueError):
                lipsync.speech_spans(value)

    def test_missing_runtime_reports_setup_instruction(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'OMLX_LATENTSYNC_HOME': folder}):
            with self.assertRaisesRegex(ValueError, 'setup_latentsync_mlx.sh'):
                lipsync.runtime()
