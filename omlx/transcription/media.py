# SPDX-License-Identifier: Apache-2.0
"""Scoped media URLs let browsers seek/download large dubs without buffering blobs.

Only the existing authenticated audio router issues capabilities. The separate
media router validates a signed, expiring token for one recording and file kind;
the server API key never appears in a media URL.
"""
from urllib.parse import urlencode

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
from itsdangerous import BadSignature, URLSafeTimedSerializer

from . import recordings

router = APIRouter()
TOKEN_SECONDS = 6 * 3600
MEDIA_PREFIX = '/v1/audio/transcription-media'
MEDIA_TYPES = {'.wav': 'audio/wav', '.flac': 'audio/flac', '.mp4': 'video/mp4', '.m4v': 'video/mp4',
               '.mov': 'video/quicktime', '.mkv': 'video/x-matroska'}


def _serializer():
    # init_auth supplies the persistent signing key during server startup.
    from omlx.admin.auth import SECRET_KEY
    return URLSafeTimedSerializer(SECRET_KEY, salt='omlx-transcription-media-v1')


def selected_file(audio_id, kind):
    if kind not in ('audio', 'video', 'synced', 'source'):
        raise HTTPException(404, detail='Невідомий тип файлу.')
    try:
        found = recordings.source(audio_id) if kind == 'source' else recordings.dub_file(audio_id, kind)
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(410, detail=str(exc)) from exc
    if found is None:
        raise HTTPException(404, detail='Озвучки під відео для цього запису ще немає.')
    return found


def filename(audio_id, path, kind):
    prefix = 'recording' if kind == 'source' else 'dub'
    return f'{prefix}-{audio_id[:8]}{path.suffix.lower()}'


def file_response(audio_id, kind, *, download=True):
    found = selected_file(audio_id, kind)
    return FileResponse(found, media_type=MEDIA_TYPES.get(found.suffix.lower(), 'application/octet-stream'),
                        filename=filename(audio_id, found, kind),
                        content_disposition_type='attachment' if download else 'inline',
                        headers={'Cache-Control': 'private, no-store',
                                 'Referrer-Policy': 'no-referrer', 'X-Content-Type-Options': 'nosniff'})


def issue_access(audio_id, kind, download=False):
    if type(download) is not bool:
        raise HTTPException(400, detail='download має бути true або false.')
    found = selected_file(audio_id, kind)
    token = _serializer().dumps({'audio_id': audio_id, 'kind': kind, 'download': download})
    return {'url': f'{MEDIA_PREFIX}/{audio_id}/{kind}?' + urlencode({'token': token}),
            'filename': filename(audio_id, found, kind), 'bytes': found.stat().st_size,
            'expires_in': TOKEN_SECONDS}


@router.api_route(MEDIA_PREFIX + '/{audio_id}/{kind}', methods=['GET', 'HEAD'])
async def stream_media(audio_id: str, kind: str, token: str = Query(..., min_length=1, max_length=2048)):
    try:
        payload = _serializer().loads(token, max_age=TOKEN_SECONDS)
    except BadSignature as exc:
        raise HTTPException(401, detail='Посилання недійсне або застаріло. Відкрийте файл ще раз.') from exc
    if (not isinstance(payload, dict) or payload.get('audio_id') != audio_id or payload.get('kind') != kind
            or type(payload.get('download')) is not bool):
        raise HTTPException(401, detail='Посилання не надає доступу до цього файлу.')
    return file_response(audio_id, kind, download=payload['download'])
