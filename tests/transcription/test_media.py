# SPDX-License-Identifier: Apache-2.0
"""Media capabilities and actual sparse-file HEAD/Range responses above 2 GiB."""
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import wave

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from omlx.api.audio_routes import router as audio_router
from omlx.transcription import media, recordings, routes  # noqa: F401: register audio routes


class MediaTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        self.audio_id = 'a' * 32
        (self.directory / f'{self.audio_id}.wav').write_bytes(b'source')
        self.video = self.directory / f'{self.audio_id}.dub.mp4'
        self.content = b'0123456789abcdef' * 256
        self.video.write_bytes(self.content)
        self.patches = [patch.object(recordings, '_directory', return_value=self.directory),
                        patch('omlx.admin.auth.SECRET_KEY', 'media-test-key')]
        for p in self.patches:
            p.start()
            self.addCleanup(p.stop)

        async def authenticate(request: Request):
            if request.headers.get('authorization') != 'Bearer test-api-key':
                raise HTTPException(401, detail='API key required')

        app = FastAPI()
        app.include_router(audio_router, dependencies=[Depends(authenticate)])
        app.include_router(media.router)
        self.client = TestClient(app)
        self.protected = f'/v1/audio/speech/transcription/dub/{self.audio_id}/video'

    def access(self, download=False):
        response = self.client.post(self.protected + '/access', json={'download': download},
                                    headers={'Authorization': 'Bearer test-api-key'})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_only_authenticated_calls_can_issue_access(self):
        self.assertEqual(self.client.post(self.protected + '/access', json={}).status_code, 401)
        self.assertEqual(self.client.get(self.protected).status_code, 401)
        access = self.access()
        self.assertNotIn('test-api-key', access['url'])
        self.assertEqual(self.client.get(access['url']).content, self.content)

    def test_kept_dub_status_restores_ready_audio_and_video(self):
        with wave.open(str(self.directory / f'{self.audio_id}.dub.wav'), 'wb') as wav:
            wav.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
            wav.writeframes(bytes(32000))
        url = self.protected.removesuffix('/video')
        self.assertEqual(self.client.get(url).status_code, 401)
        result = self.client.get(url, headers={'Authorization': 'Bearer test-api-key'})
        self.assertEqual(result.json(), {'dub': {
            'audio_url': url + '/audio', 'video_url': url + '/video',
            'original_video_url': None, 'seconds': 1.0, 'synced': False,
        }})

    def test_missing_forged_expired_and_wrong_resource_tokens_are_rejected(self):
        url = self.access()['url']
        self.assertEqual(self.client.get(url.split('?')[0]).status_code, 422)
        self.assertEqual(self.client.get(url.split('?')[0] + '?token=forged').status_code, 401)
        self.assertEqual(self.client.get(url.replace(self.audio_id, 'b' * 32)).status_code, 401)
        self.assertEqual(self.client.get(url.replace('/video?', '/audio?')).status_code, 401)
        with patch('itsdangerous.timed.time.time', return_value=time.time() - media.TOKEN_SECONDS - 10):
            expired = self.access()['url']
        self.assertEqual(self.client.get(expired).status_code, 401)
        with patch('omlx.admin.auth.SECRET_KEY', 'rotated-key'):
            self.assertEqual(self.client.get(url).status_code, 401)

    def test_three_gibibyte_file_uses_head_and_ranges_without_buffering(self):
        size = 3 * 1024**3
        with self.video.open('r+b') as video:
            video.truncate(size)
        access = self.access()
        self.assertEqual(access['bytes'], size)
        head = self.client.head(access['url'])
        self.assertEqual(head.status_code, 200)
        self.assertEqual(int(head.headers['content-length']), size)
        self.assertEqual(head.content, b'')
        self.assertTrue(head.headers['content-disposition'].startswith('inline;'))
        self.assertEqual(head.headers['cache-control'], 'private, no-store')
        first = self.client.get(access['url'], headers={'Range': 'bytes=0-15'})
        self.assertEqual(first.status_code, 206)
        self.assertEqual(first.content, self.content[:16])
        self.assertEqual(first.headers['content-range'], f'bytes 0-15/{size}')
        last = self.client.get(access['url'], headers={'Range': 'bytes=-16'})
        self.assertEqual(last.status_code, 206)
        self.assertEqual(last.content, b'\x00' * 16)

    def test_download_attachment_and_preview_are_bound_to_the_issued_token(self):
        preview = self.client.head(self.access()['url'])
        download = self.client.head(self.access(True)['url'])
        self.assertTrue(preview.headers['content-disposition'].startswith('inline;'))
        self.assertTrue(download.headers['content-disposition'].startswith('attachment;'))
        self.assertEqual(download.headers['content-type'], 'video/mp4')

    def test_missing_files_and_invalid_download_mode_report_clear_errors(self):
        self.video.unlink()
        response = self.client.post(self.protected + '/access', json={},
                                    headers={'Authorization': 'Bearer test-api-key'})
        self.assertEqual(response.status_code, 404)
        self.video.write_bytes(self.content)
        response = self.client.post(self.protected + '/access', json={'download': 'true'},
                                    headers={'Authorization': 'Bearer test-api-key'})
        self.assertEqual(response.status_code, 400)
