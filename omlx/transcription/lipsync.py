# SPDX-License-Identifier: Apache-2.0
"""Optional LatentSync post-processing, outside the oMLX model/torch runtime."""
import asyncio
import json
import logging
import math
import os
from pathlib import Path
import signal
import tempfile
import time

from . import recordings

_GPU = asyncio.Lock()
logger = logging.getLogger(__name__)


def speech_spans(value):
    """Validate optional fitted dub intervals received by the retry endpoint."""
    if value is None:
        return None
    if not isinstance(value, list) or len(value) > 10000:
        raise ValueError('Некоректні інтервали озвучки.')
    for pair in value:
        if (not isinstance(pair, list) or len(pair) != 2
                or any(type(t) not in (int, float) or not math.isfinite(t) for t in pair)
                or pair[0] < 0 or pair[1] <= pair[0]):
            raise ValueError('Некоректні інтервали озвучки.')
    return value


def worker_environment():
    """The LatentSync venv must not inherit the app's bundled Python paths."""
    env = {key: value for key, value in os.environ.items() if key not in (
        'PYTHONHOME', 'PYTHONPATH', 'PYTHONEXECUTABLE', '__PYVENV_LAUNCHER__', 'VIRTUAL_ENV')}
    # The compatibility module lives in the signed app bundle.
    env['PYTHONDONTWRITEBYTECODE'] = '1'
    env['PATH'] = os.pathsep.join(dict.fromkeys([
        str(Path(recordings.tool('ffmpeg')).parent), str(Path(recordings.tool('ffprobe')).parent),
        env.get('PATH', os.defpath)]))
    return env


def stderr_tail(path, limit=64 * 1024):
    with path.open('rb') as log:
        log.seek(0, os.SEEK_END)
        log.seek(max(0, log.tell() - limit))
        return log.read().decode('utf-8', errors='replace')


def runtime():
    root = Path(os.environ.get('OMLX_LATENTSYNC_HOME', '/Volumes/T7 Shield/latentsync')).expanduser()
    paths = {'python': root / 'venv/bin/python', 'code': root / 'code',
             'mlx_code': root / 'mlx-code', 'checkpoints': root / 'checkpoints'}
    required = [paths['python'], paths['code'] / 'configs/scheduler_config.json',
                paths['mlx_code'] / 'latentsync_mlx/unet.py',
                paths['checkpoints'] / 'mlx/unet.safetensors',
                paths['checkpoints'] / 'mlx/vae.safetensors',
                paths['checkpoints'] / 'whisper/tiny.pt',
                paths['checkpoints'] / 'auxiliary/models/buffalo_l/det_10g.onnx',
                paths['checkpoints'] / 'auxiliary/models/buffalo_l/2d106det.onnx']
    if any(not p.exists() for p in required):
        raise ValueError('LatentSync MLX не підготовлено. Запустіть setup_latentsync_mlx.sh на фізичному Mac.')
    if not os.access(paths['python'], os.X_OK):
        raise ValueError('Python середовища LatentSync не можна запустити.')
    if not recordings.tool('ffmpeg') or not recordings.tool('ffprobe'):
        raise ValueError('Для синхронізації губ потрібні FFmpeg та FFprobe.')
    return paths


async def _stop(process):
    if process.returncode is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        await asyncio.wait_for(process.wait(), 5)
    except asyncio.TimeoutError:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await process.wait()


async def postprocess(audio_id, spans, request=None, video_size=0):
    """Yield progress/result events; cancellation terminates the worker and FFmpeg.

The normal dubbed video stays available if inference fails. Publication of
the separate synced file is atomic and happens only after successful muxing.
"""
    paths = runtime()
    source = recordings.video(audio_id)
    wav = recordings.dub_file(audio_id, 'audio')
    if source is None or wav is None:
        raise ValueError('Для синхронізації губ потрібні збережене відео й готова озвучка.')
    async with _GPU:
        if request is not None and await request.is_disconnected():
            raise asyncio.CancelledError
        yield {'type': 'progress', 'message': 'Синхронізую губи з озвучкою (LatentSync 1.6)…'}
        with tempfile.TemporaryDirectory(prefix='lipsync-', dir=wav.parent) as directory:
            folder = Path(directory)
            silent, target = folder / 'silent.mp4', folder / 'synced.mp4'
            job = {**{k: str(v) for k, v in paths.items() if k != 'python'},
                   'video': str(source), 'audio': str(wav), 'out': str(silent), 'spans': spans,
                   'steps': 20, 'guidance': 1.5}
            job_path = folder / 'job.json'
            job_path.write_text(json.dumps(job))
            env = worker_environment()
            process = None
            result = None
            failure = ''
            with (folder / 'worker.log').open('wb') as log:
                try:
                    process = await asyncio.create_subprocess_exec(
                        str(paths['python']), '-u', str(Path(__file__).with_name('lipsync_mlx_worker.py')),
                        str(job_path), stdout=asyncio.subprocess.PIPE, stderr=log,
                        env=env, start_new_session=True)
                    pending = asyncio.create_task(process.stdout.readline())
                    last_progress = time.monotonic()
                    try:
                        while True:
                            if request is not None and await request.is_disconnected():
                                raise asyncio.CancelledError
                            done, _ = await asyncio.wait([pending], timeout=1)
                            if not done:
                                if time.monotonic() - last_progress >= 10:
                                    yield {'type': 'progress', 'message': 'Синхронізую губи: обробка триває…'}
                                    last_progress = time.monotonic()
                                continue
                            line = pending.result()
                            if not line:
                                break
                            pending = asyncio.create_task(process.stdout.readline())
                            try:
                                event = json.loads(line)
                            except (ValueError, UnicodeDecodeError):
                                continue  # upstream libraries also write non-JSON logs
                            if not isinstance(event, dict):
                                continue
                            if event.get('stage') == 'done':
                                result = event
                            elif event.get('stage') == 'error':
                                failure = str(event.get('detail') or '')
                            elif event.get('stage') == 'sync':
                                last_progress = time.monotonic()
                                yield {'type': 'progress', 'message': 'Синхронізація губ: '
                                       f'{event.get("done", 0) / 25:.1f} с відео; '
                                       f'змінено {event.get("synced", 0)} кадрів.'}
                    finally:
                        pending.cancel()
                        await asyncio.gather(pending, return_exceptions=True)
                    code = await process.wait()
                    if code or result is None or not silent.is_file():
                        log.flush()
                        tail = stderr_tail(folder / 'worker.log')
                        detail = failure or next((s.strip() for s in reversed(tail.splitlines()) if s.strip()), '')
                        message = f'LatentSync завершився без результату (код {code})'
                        raise RuntimeError(message + (': ' + detail[:350] if detail else '.'))
                except Exception as exc:
                    # A startup/import failure happens before the worker can emit
                    # a JSON error. Keep bounded diagnostics after temp cleanup.
                    if process is not None:
                        await _stop(process)
                    log.flush()
                    try:
                        report = wav.parent / f'{audio_id}.lipsync-error'
                        report.with_suffix('.lipsync-error.log').write_text(stderr_tail(folder / 'worker.log'))
                        report.with_suffix('.lipsync-error.json').write_text(json.dumps({
                            'error': str(exc), 'returncode': process.returncode if process else None,
                            'job': job}, ensure_ascii=False, indent=2))
                        logger.error('LatentSync failed; diagnostics: %s: %s',
                                     report.with_suffix('.lipsync-error.log'), exc)
                    except OSError:
                        logger.exception('Could not save LatentSync diagnostics')
                    raise
                finally:
                    if process is not None:
                        await _stop(process)
            if not result.get('synced'):
                raise ValueError('Не знайдено кадрів з одним видимим обличчям під час озвучки; '
                                 'відео з кількома обличчями пропускаються.')
            try:
                process = await asyncio.create_subprocess_exec(recordings.tool('ffmpeg'), '-nostdin', '-v',
                    'error', '-y', '-i', str(silent), '-i', str(wav), '-map', '0:v:0', '-map', '1:a:0',
                    *recordings.video_encoder_options(video_size),
                    '-c:a', 'aac', '-b:a', '160k', '-movflags', '+faststart', str(target),
                    stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                    start_new_session=True)
                while process.returncode is None:
                    if request is not None and await request.is_disconnected():
                        raise asyncio.CancelledError
                    try:
                        await asyncio.wait_for(process.wait(), timeout=1)
                    except asyncio.TimeoutError:
                        continue
                if process.returncode or not target.is_file() or target.stat().st_size == 0:
                    raise RuntimeError('Не вдалося зібрати відео після синхронізації губ.')
            finally:
                if process is not None:
                    await _stop(process)
            published = wav.parent / f'{audio_id}.dub.sync.mp4'
            target.replace(published)
            yield {'type': 'lipsync', 'video_url': f'/v1/audio/speech/transcription/dub/{audio_id}/synced',
                   'video_name': published.name, 'stats': result}
