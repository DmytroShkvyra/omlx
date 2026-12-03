# SPDX-License-Identifier: Apache-2.0
"""Fork modification: authenticated meeting API routes."""
from contextlib import aclosing
import json
from pathlib import Path
import tempfile
import wave
from . import recordings
from .diarization import DEFAULT_MAX_TOKENS, transcription_events
from .recording_parts import join_recording_parts
from .recordings import video_size as validate_video_size
from .runtime import is_nemotron_model, runtime_directory

# Register before omlx.server imports and mounts the audio router, so the
# normal inference authentication dependency also protects this endpoint.
from fastapi import Body, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import StreamingResponse
from omlx.api import audio_routes as audio
from omlx.engine.stt import STTEngine
from omlx.exceptions import ModelNotFoundError

endpoint = '/v1/audio/transcriptions/diarize'
@audio.router.get('/v1/audio/translation/models')
async def translation_models():
    from .translation import available_translation_models
    try:
        return await available_translation_models()
    except Exception as exc:
        raise HTTPException(502, detail='Не вдалося отримати моделі перекладу з oMLX.') from exc

@audio.router.get('/v1/audio/visual/models')
async def visual_models():
    from .visual_context import vision_models
    try:
        return await vision_models()
    except Exception as exc:
        raise HTTPException(502, detail='Не вдалося отримати відеомоделі з oMLX.') from exc

@audio.router.post('/v1/audio/visual/change')
async def visual_change(payload: dict = Body(...)):
    from .scene_changes import analyze_preview_change
    try:
        return await analyze_preview_change(payload)
    except ValueError as exc:
        raise HTTPException(400,detail=str(exc)) from exc

@audio.router.post(endpoint)
async def diarize(file: UploadFile = File(...), model: str = Form(...),
                  stream: bool = Form(False), language: str = Form(None),
                  prompt: str = Form(None),
                  diarize: str = Form("true"),
                  translate: str = Form("false"),
                  nonverbal: str = Form("false"),
                  sounds: str = Form("false"),
                  styles: str = Form("false"),
                  raw_tags: str = Form("false"),
                  target_language: str = Form("Ukrainian"),
                  translation_model: str = Form('', max_length=512),
                  translation_context: str = Form('', max_length=6000),
                  visual_enabled: bool = Form(False),
                  vision_model: str = Form('', max_length=512),
                  frame_selection: str = Form('uniform', max_length=32),
                  visual_frames: str = Form('[]', max_length=30_000_000),
                  visual_images: list[UploadFile] = File(None),
                  recording_parts: list[UploadFile] = File(None),
                  video_size: int = Form(0),
                  speaker_labels: str = Form('{}', max_length=4000),
                  max_tokens: int = Form(DEFAULT_MAX_TOKENS, gt=0, le=65536)):
    resolved = audio._resolve_model(model)
    try:
        engine = await audio._get_engine_pool().get_engine(resolved)
    except ModelNotFoundError as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    if not isinstance(engine, STTEngine) or not is_nemotron_model(engine._model):
        raise HTTPException(400, detail='Діаризація доступна лише для Nemotron Transcribe.')
    suffix = Path(file.filename or 'audio.wav').suffix or '.wav'
    is_video = suffix.lower() in audio._VIDEO_CONTAINERS
    if is_video and not visual_enabled:
        suffix = '.m4a'
    uploads = runtime_directory('uploads')
    uploads.mkdir(parents=True, exist_ok=True)
    path = None
    directory = None
    files = [file, *(recording_parts or [])]
    is_diarize = str(diarize).lower() in ("true", "1", "yes")
    is_translate = str(translate).lower() in ("true", "1", "yes")
    is_nonverbal = str(nonverbal).lower() in ("true", "1", "yes")  # legacy: sounds + styles
    marks = {'sounds': is_nonverbal or str(sounds).lower() in ("true", "1", "yes"),
             'styles': is_nonverbal or str(styles).lower() in ("true", "1", "yes"),
             'raw_tags': str(raw_tags).lower() in ("true", "1", "yes")}
    target_lang = (target_language or "Ukrainian").strip()
    visual = None
    frames = []
    try:
        try:
            validate_video_size(video_size)
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc
        if visual_enabled:
            from .visual_context import VisualContext
            frames, labels = json.loads(visual_frames), json.loads(speaker_labels)
            if visual_images:
                import base64
                from .visual_context import MAX_IMAGE_BYTES
                if len(visual_images) > 24:
                    raise ValueError('Забагато кадрів.')
                images = []
                for image in visual_images:
                    data = await image.read(MAX_IMAGE_BYTES + 1)
                    if len(data) > MAX_IMAGE_BYTES:
                        raise ValueError('Завеликий JPEG-кадр.')
                    images.append('data:image/jpeg;base64,' + base64.b64encode(data).decode())
                frames = [{**frame, 'images': [images[i] for i in frame['images']
                           if type(i) is int and 0 <= i < len(images)]} for frame in frames]
            if is_video or frames or recording_parts:
                visual = VisualContext(vision_model, frames, labels, frame_selection=frame_selection)
        if recording_parts:
            directory = tempfile.TemporaryDirectory(dir=uploads)
        paths = []
        remaining = audio._max_audio_upload_bytes()
        for index, upload in enumerate(files, 1):
            extension = suffix if directory is None else Path(upload.filename or '').suffix
            with tempfile.NamedTemporaryFile(dir=directory.name if directory else uploads,
                                             suffix=extension, delete=False) as destination:
                paths.append(Path(destination.name))
                if directory is None:
                    path = destination.name
                size = 0
                while chunk := await upload.read(1024 * 1024):
                    size += len(chunk)
                    remaining -= len(chunk)
                    if remaining < 0:
                        raise HTTPException(413, detail='Запис перевищує ліміт аудіозавантаження.')
                    destination.write(chunk)
                if not size:
                    raise HTTPException(400, detail=f'Фрагмент {index} порожній.')

        async def prepared_events(workspace):
            try:
                source = paths[0]
                video = is_video
                if workspace:
                    yield audio._sse_event({'type': 'transcript.status', 'message': 'Об’єдную фрагменти запису…'})
                    try:
                        source = await join_recording_parts(paths, Path(workspace.name), video_size)
                    except (OSError, RuntimeError, ValueError) as exc:
                        yield audio._sse_event({'type': 'error', 'error': {'message': str(exc)}})
                        return
                    video = source.suffix == '.mp4'
                context = visual if video or frames else None
                async with aclosing(transcription_events(
                    engine, str(source), resolved, max_tokens, language, prompt,
                    diarize=is_diarize, translate=is_translate, target_language=target_lang,
                    translation_model=translation_model, translation_context=translation_context,
                    visual=context, video_path=str(source) if context is not None and video else None,
                    **marks, store_audio=True, windowed_saa=True, part_count=len(paths),
                )) as events:
                    async for event in events:
                        yield event
            finally:
                if workspace:
                    workspace.cleanup()

        events = prepared_events(directory)
        if stream:
            first = await events.__anext__()
            # ASR, visual analysis and translation can be silent for minutes.
            # Keep the HTTPS proxy/client connection alive during those awaits.
            # Starlette handles disconnect cancellation; the wrapper drains it
            # before closing the iterator that owns the uploaded file.
            from omlx.server import _with_sse_keepalive
            response = StreamingResponse(_with_sse_keepalive(events, first_chunk=first),
                media_type='text/event-stream',
                headers={'X-Accel-Buffering': 'no', 'Cache-Control': 'no-cache'})
            path = None  # The generator owns and cleans up the uploaded file.
            directory = None
            return response
        # Consume the same checked generator for JSON: neither API mode may
        # silently report a token-limited partial transcript as complete.
        result = None
        async with aclosing(events):
            async for event in events:
                payload = json.loads(event.removeprefix('data: '))
                if payload['type'] == 'error':
                    raise HTTPException(500, detail=payload['error']['message'])
                if payload['type'] == 'transcript.text.done':
                    result = payload
        if result is None:
            raise HTTPException(500, detail='Обробка завершилася без результату.')
        result.pop('type')
        return result
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, detail=str(exc)) from exc
    finally:
        audio._cleanup_tempfile(path)
        if directory:
            directory.cleanup()
        for upload in files:
            await upload.close()
        for image in visual_images or []:
            await image.close()


@audio.router.get('/v1/audio/speech/transcription/dub/{audio_id}/{kind}')
async def dubbed_file(audio_id: str, kind: str):
    """Fork modification: the dubbing result of a transcription ('audio' WAV or 'video')."""
    from .media import file_response
    return file_response(audio_id, kind)


@audio.router.get('/v1/audio/speech/transcription/dub/{audio_id}')
def kept_dub(audio_id: str):
    """Describe finished files independently of the dubbing response stream."""
    try:
        wav = recordings.dub_file(audio_id, 'audio')
        if wav is None:
            return {'dub': None}
        video = recordings.dub_file(audio_id, 'video')
        synced = recordings.dub_file(audio_id, 'synced')
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(410, detail=str(exc)) from exc
    try:
        with wave.open(str(wav), 'rb') as audio_file:
            seconds = audio_file.getnframes() / audio_file.getframerate()
    except (wave.Error, EOFError, FileNotFoundError):
        return {'dub': None}
    base = f'/v1/audio/speech/transcription/dub/{audio_id}'
    return {'dub': {
        'audio_url': base + '/audio',
        'video_url': base + '/synced' if synced else base + '/video' if video else None,
        'original_video_url': base + '/video' if synced and video else None,
        'seconds': round(seconds, 1),
        'synced': synced is not None,
    }}


@audio.router.post('/v1/audio/speech/transcription/dub/{audio_id}/{kind}/access')
async def dubbed_file_access(audio_id: str, kind: str, payload: dict = Body(...)):
    """Issue a file-scoped URL using the existing inference authentication."""
    from .media import issue_access
    return issue_access(audio_id, kind, payload.get('download', False))


@audio.router.post('/v1/audio/speech/transcription/lipsync')
async def lipsync_dub(request: Request, payload: dict = Body(...)):
    """Retry only lip-sync on a kept dub, without loading STT, translation or TTS."""
    import asyncio
    import soundfile as sf
    from . import recordings
    from .lipsync import postprocess, runtime, speech_spans
    audio_id = payload.get('audio_id')
    try:
        original = recordings.dub_file(audio_id, 'video')
        wav = recordings.dub_file(audio_id, 'audio')
        if original is None or wav is None or recordings.video(audio_id) is None:
            raise ValueError('Спочатку створіть дубляж збереженого відео.')
        spans = speech_spans(payload.get('spans'))
        size = validate_video_size(payload.get('video_size', 0))
        runtime()
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(410, detail=str(exc)) from exc
    seconds = (await asyncio.to_thread(sf.info, str(wav))).duration
    base = f'/v1/audio/speech/transcription/dub/{audio_id}'

    async def lines():
        try:
            async for event in postprocess(audio_id, spans, request, size):
                if event['type'] == 'lipsync':
                    event = {'type': 'dub', 'seconds': round(seconds, 1),
                             'stats': {'speech_spans': spans, 'lipsync': event['stats']}, 'video_size': size,
                             'audio_url': base + '/audio', 'video_url': event['video_url'],
                             'video_name': event['video_name'], 'original_video_url': base + '/video',
                             'original_video_name': original.name}
                yield json.dumps(event, ensure_ascii=False) + '\n'
            yield json.dumps({'type': 'done'}) + '\n'
        except Exception as exc:
            yield json.dumps({'type': 'error', 'detail': str(exc)[:500]}, ensure_ascii=False) + '\n'

    return StreamingResponse(lines(), media_type='application/x-ndjson',
                             headers={'X-Accel-Buffering': 'no', 'Cache-Control': 'no-cache'})


@audio.router.post('/v1/audio/speech/transcription')
async def speak_transcription(request: Request, payload: dict = Body(...)):
    """Speak a transcription using a model that can clone each speaker's voice.

    Body: {"model": STT model id, "audio_id": kept recording, "meta": {model_text,
    annotations, translation_annotations, diarize}, "use_translation": bool,
    "language": recognition language, "tts_model": optional TTS model id,
    "fillers": "pause" (default) | "drop" | "keep" for hesitation sounds like "е-е",
    "verify_speech": bool (default true),
    "mode": "speak" (default) | "dub" — dub fits each synthesized phrase to the
    timeline and replaces the sound of a kept video}."""
    from fastapi.responses import Response
    from omlx.engine.tts import TTSEngine
    from . import recordings
    from .voice_synthesis import synthesize
    meta = payload.get('meta')
    if not isinstance(meta, dict) or not isinstance(meta.get('annotations'), list):
        raise HTTPException(400, detail='Немає розмітки транскрипції для озвучення.')
    verify_speech = payload.get('verify_speech', True)
    if type(verify_speech) is not bool:
        raise HTTPException(400, detail='verify_speech має бути true або false.')
    try:
        size = validate_video_size(payload.get('video_size', 0))
        recording = recordings.path(payload.get('audio_id'))
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(410, detail=str(exc)) from exc
    lipsync = payload.get('lipsync', False)
    if type(lipsync) is not bool:
        raise HTTPException(400, detail='lipsync має бути true або false.')
    if lipsync:
        from .lipsync import runtime as lipsync_runtime
        if payload.get('mode') != 'dub' or recordings.video(payload.get('audio_id')) is None:
            raise HTTPException(400, detail='Синхронізація губ доступна для дубляжу збереженого відео.')
        try:
            lipsync_runtime()
        except ValueError as exc:
            raise HTTPException(400, detail=str(exc)) from exc
    pool = audio._get_engine_pool()
    tts_id = payload.get('tts_model')
    if not tts_id:
        candidates = [m for m in pool.get_model_ids() if 'higgs' in m.lower()]
        if not candidates:
            raise HTTPException(404, detail='Модель Higgs Audio v3 не знайдена в каталогах моделей.')
        tts_id = candidates[0]
    try:
        stt_engine = await pool.get_engine(audio._resolve_model(str(payload.get('model') or '')))
        tts_engine = await pool.get_engine(audio._resolve_model(tts_id))
    except ModelNotFoundError as exc:
        raise HTTPException(404, detail=str(exc)) from exc
    if not isinstance(stt_engine, STTEngine) or not is_nemotron_model(stt_engine._model):
        raise HTTPException(400, detail='Для зразків голосу потрібна модель Nemotron Transcribe.')
    if not isinstance(tts_engine, TTSEngine) or not (
            getattr(tts_engine._model, 'model_type', None) == 'omnivoice'
            or hasattr(tts_engine._model, 'encode_reference_audio')):
        raise HTTPException(400, detail='Для дубляжу виберіть OmniVoice або Higgs Audio v3.')
    # Pin both engines: the pool must not evict either between the steps.
    import logging
    import time as _time
    log = logging.getLogger('omlx.transcription.speech')
    started = _time.monotonic()
    fillers = payload.get('fillers') if payload.get('fillers') in ('pause', 'drop', 'keep') else 'pause'
    log.info('Speak transcription: audio_id=%s, tts=%s, turns=%d, translation=%s, stream=%s, fillers=%s, mode=%s, verify_speech=%s',
             payload.get('audio_id'), tts_id, len(meta.get('annotations') or []),
             bool(payload.get('use_translation')), bool(payload.get('stream')), fillers,
             payload.get('mode') or 'speak', verify_speech)

    dubbing = payload.get('mode') == 'dub'
    timing_engine = None
    # Parakeet gives word times of the original (phrase boundaries and, for
    # dubbing, their places); without it the speech stretches Sortformer hears are used.
    for model_id in [m for m in pool.get_model_ids() if 'parakeet' in m.lower()]:
        try:
            candidate = await pool.get_engine(audio._resolve_model(model_id))
        except Exception:
            continue
        if isinstance(candidate, STTEngine):
            timing_engine = candidate
            break
    engines = [e for e in (stt_engine, tts_engine, timing_engine) if e is not None]

    async def pinned(events):
        pins = [(engine, engine._begin_activity('speaking', detail='Voice synthesis of a transcription'))
                for engine in engines]
        stt_engine.begin_diarize_session()
        try:
            async for event in events:
                yield event
        except Exception as exc:
            log.warning('Speak transcription failed after %.1fs: %s', _time.monotonic() - started, exc)
            raise
        finally:
            log.info('Speak transcription finished after %.1fs', _time.monotonic() - started)
            stt_engine.end_diarize_session()
            for engine, activity in pins:
                await engine._finish_activity(activity)

    options = dict(use_translation=bool(payload.get('use_translation')), language=payload.get('language') or None,
                   fillers=fillers, timing_engine=timing_engine, verify_speech=verify_speech)
    if dubbing:
        from .dubbing import dub_parts, export
        audio_id = payload.get('audio_id')

        async def dub_lines():
            try:
                async for event in pinned(dub_parts(stt_engine, tts_engine, recording, meta, **options)):
                    if await request.is_disconnected():
                        return
                    if event[0] == 'progress':
                        yield json.dumps({'type': 'progress', 'message': event[1]}, ensure_ascii=False) + '\n'
                        continue
                    _, track, rate, stats = event
                    yield json.dumps({'type': 'progress', 'message': 'Збираю відео з новою доріжкою…'},
                                     ensure_ascii=False) + '\n'
                    import asyncio as _asyncio
                    files = await _asyncio.to_thread(export, track, rate, audio_id, size)
                    base = f'/v1/audio/speech/transcription/dub/{audio_id}'
                    yield json.dumps({'type': 'dub', 'seconds': round(len(track) / rate, 1), 'stats': stats,
                                      'audio_url': base + '/audio', 'video_size': size,
                                      'video_url': base + '/video' if files['video'] else None,
                                      'video_name': files['video'].name if files['video'] else None},
                                     ensure_ascii=False) + '\n'
                if lipsync:
                    from .lipsync import postprocess
                    try:
                        async for event in postprocess(audio_id, stats.get('speech_spans'), request, size):
                            if event['type'] == 'lipsync':
                                event = {'type': 'dub', 'seconds': round(len(track) / rate, 1),
                                         'stats': {**stats, 'lipsync': event['stats']},
                                         'audio_url': base + '/audio', 'video_size': size,
                                         'original_video_url': base + '/video',
                                         'original_video_name': files['video'].name,
                                         'video_url': event['video_url'], 'video_name': event['video_name']}
                            yield json.dumps(event, ensure_ascii=False) + '\n'
                    except Exception as exc:
                        # The regular dub was already published above and remains usable.
                        log.warning('LatentSync post-processing failed: %s', exc)
                        yield json.dumps({'type': 'warning', 'message': 'Дубляж готовий, але синхронізація '
                                          'губ не завершилася: ' + str(exc)[:400]}, ensure_ascii=False) + '\n'
                yield json.dumps({'type': 'done'}) + '\n'
            except Exception as exc:
                yield json.dumps({'type': 'error', 'detail': str(exc)[:500]}, ensure_ascii=False) + '\n'

        return StreamingResponse(dub_lines(), media_type='application/x-ndjson',
                                 headers={'X-Accel-Buffering': 'no', 'Cache-Control': 'no-cache'})
    if payload.get('stream'):
        import base64
        import numpy as np
        from .voice_synthesis import synthesize_parts

        async def ndjson():
            # Progress and audio parts as soon as they exist: long transcriptions
            # stream instead of hitting a length limit or a client timeout.
            try:
                async for event in pinned(synthesize_parts(stt_engine, tts_engine, recording, meta, **options)):
                    if await request.is_disconnected():
                        return  # the page was closed or reloaded: stop synthesising
                    if event[0] == 'progress':
                        line = {'type': 'progress', 'message': event[1]}
                    else:
                        pcm = (np.clip(event[1], -1, 1) * 32767).astype('<i2').tobytes()
                        line = {'type': 'audio', 'sample_rate': event[2],
                                'pcm16': base64.b64encode(pcm).decode('ascii')}
                    yield json.dumps(line, ensure_ascii=False) + '\n'
                yield json.dumps({'type': 'done'}) + '\n'
            except Exception as exc:  # the HTTP status is already sent
                yield json.dumps({'type': 'error', 'detail': str(exc)[:500]}, ensure_ascii=False) + '\n'

        return StreamingResponse(ndjson(), media_type='application/x-ndjson',
                                 headers={'X-Accel-Buffering': 'no', 'Cache-Control': 'no-cache'})

    async def collect():
        result = await synthesize(stt_engine, tts_engine, recording, meta, **options)
        yield result

    try:
        wav, info = None, None
        async for wav, info in pinned(collect()):
            pass
    except ValueError as exc:
        raise HTTPException(400, detail=str(exc)) from exc
    return Response(content=wav, media_type='audio/wav', headers={
        'X-Speech-Parts': str(info['parts']), 'X-Speech-Seconds': str(info['seconds']),
        'Cache-Control': 'no-store'})
