# SPDX-License-Identifier: Apache-2.0
# Fork modification: keep a transcription's audio for later voice synthesis.
"""Recordings kept as 16 kHz mono WAV under <base-path>/transcription/recordings.

Voice references are cut from the original recording when the user asks to
speak a transcription, so the audio must outlive the request that produced
the transcript. Only the newest MAX_RECORDINGS younger than MAX_AGE_DAYS are
kept. An uploaded video is kept next to its audio (a hard link, so no copy on
the same disk; at most MAX_VIDEOS) for dubbing, and dubbing results live next
to them: <id>.dub.wav and <id>.dub.<video suffix>, as does the cache of
synthesised pieces, <id>.speech/.
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import uuid

from .runtime import runtime_directory

MAX_RECORDINGS = 50
MAX_VIDEOS = 5
MAX_SPEECH_CACHES = 10   # synthesised pieces kept for re-speaking and dubbing
MAX_AGE_DAYS = 14
VIDEO_SIZES = {0: None, 480: (854, 480), 720: (1280, 720), 1080: (1920, 1080)}
_ID = re.compile(r'^[0-9a-f]{32}$')


def _directory():
    return runtime_directory('recordings')


def _prune(directory):
    files = sorted((p for p in directory.glob('*.wav') if _ID.match(p.stem)),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    cutoff = time.time() - MAX_AGE_DAYS * 86400
    for index, path in enumerate(files):
        if index >= MAX_RECORDINGS or path.stat().st_mtime < cutoff:
            for sibling in directory.glob(path.stem + '.*'):  # its video, speech cache, dubbing
                if sibling.is_dir():
                    shutil.rmtree(sibling, ignore_errors=True)
                else:
                    sibling.unlink(missing_ok=True)
    caches = sorted(directory.glob('*.speech'), key=lambda p: p.stat().st_mtime, reverse=True)
    for cache in caches[MAX_SPEECH_CACHES:]:
        shutil.rmtree(cache, ignore_errors=True)
    videos = sorted(directory.glob('*.video.*'), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in videos[MAX_VIDEOS:]:
        audio_id = path.name.split('.')[0]
        for sibling in [path, *directory.glob(audio_id + '.dub.*')]:
            if sibling.suffix != '.wav':
                sibling.unlink(missing_ok=True)


def tool(name):
    return shutil.which(name) or next(
        (p for p in (f'/opt/homebrew/bin/{name}', f'/usr/local/bin/{name}') if os.path.exists(p)), None)


def video_size(value):
    """Validate the requested video resolution, where zero keeps the source."""
    if type(value) is not int or value not in VIDEO_SIZES:
        raise ValueError('Виберіть оригінальний розмір, 480p, 720p або 1080p.')
    return value


def video_encoder_options(size):
    """Select stream copy or proportional downscaling with browser-compatible H.264."""
    if not size:
        return ['-c:v', 'copy']
    width, height = VIDEO_SIZES[size]
    scale = (f"scale=w='min(iw,if(gte(dar,1),{width},{height}))':"
             f"h='min(ih,if(gte(dar,1),{height},{width}))':"
             "force_original_aspect_ratio=decrease:force_divisible_by=2:reset_sar=1")
    return ['-vf', scale, '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-pix_fmt', 'yuv420p']


def video_container(source):
    """File suffix for a source with a real picture stream (not an MP3/M4A cover
    image), from the actual container; None for audio. Uploads may carry a
    misleading name (video uploads are saved as .m4a)."""
    import json
    ffprobe = tool('ffprobe')
    if ffprobe is None:
        return None
    try:
        out = subprocess.run([ffprobe, '-v', 'error', '-select_streams', 'v', '-show_entries',
                              'stream=index:stream_disposition=attached_pic:format=format_name',
                              '-of', 'json', str(source)], capture_output=True, check=True, timeout=60).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    info = json.loads(out or b'{}')
    if not any(not (stream.get('disposition') or {}).get('attached_pic') for stream in info.get('streams', [])):
        return None
    names = (info.get('format') or {}).get('format_name', '').split(',')
    suffix = Path(source).suffix.lower()
    if 'mp4' in names or 'mov' in names:
        return suffix if suffix in ('.mp4', '.mov', '.m4v') else '.mp4'
    if 'matroska' in names or 'webm' in names:
        return '.webm' if suffix == '.webm' else '.mkv'
    return suffix if re.fullmatch(r'\.[a-z0-9]{1,5}', suffix) else '.video'


def has_video(source):
    return video_container(source) is not None


def _keep_video(source, directory, audio_id):
    suffix = video_container(source)
    if suffix is None:
        return
    target = directory / f'{audio_id}.video{suffix}'
    try:
        os.link(source, target)   # same disk: instant, no extra space
    except OSError:
        shutil.copy2(source, target)


def store(source, move=False, keep_audio_source=False):
    """Copy (or convert) source audio to a kept 16 kHz mono WAV; return its id."""
    directory = _directory()
    audio_id = uuid.uuid4().hex
    target = directory / f'{audio_id}.wav'
    if move:
        shutil.move(str(source), target)
    else:
        ffmpeg = shutil.which('ffmpeg') or next(
            (p for p in ('/opt/homebrew/bin/ffmpeg', '/usr/local/bin/ffmpeg') if os.path.exists(p)), None)
        if ffmpeg is None:
            raise RuntimeError('FFmpeg не знайдено: запис не збережено для озвучення.')
        subprocess.run([ffmpeg, '-nostdin', '-v', 'error', '-y', '-i', str(source), '-vn', '-ac', '1',
                        '-ar', '16000', '-c:a', 'pcm_s16le', str(target)], check=True, timeout=600)
        try:
            _keep_video(source, directory, audio_id)
            if keep_audio_source:
                os.link(source, directory / f'{audio_id}.source.flac')
        except OSError:
            pass  # dubbing then gives the audio track only
    _prune(directory)
    return audio_id


def path(audio_id):
    if not isinstance(audio_id, str) or not _ID.match(audio_id):
        raise ValueError('Некоректний ідентифікатор запису.')
    found = _directory() / f'{audio_id}.wav'
    if not found.exists():
        raise FileNotFoundError('Запис для озвучення вже видалено (зберігаються останні '
                                f'{MAX_RECORDINGS} записів за {MAX_AGE_DAYS} днів).')
    return found


def video(audio_id):
    """The kept original video of a recording, or None."""
    path(audio_id)
    return next(iter(sorted(_directory().glob(f'{audio_id}.video.*'))), None)


def source(audio_id):
    """Return the kept source video or original joined audio when available."""
    original = video(audio_id)
    if original:
        return original
    kept = _directory() / f'{audio_id}.source.flac'
    return kept if kept.is_file() else path(audio_id)


def dub_file(audio_id, kind):
    """The dubbing result: kind 'audio' (WAV track) or 'video'; None when absent."""
    path(audio_id)
    if kind == 'audio':
        found = _directory() / f'{audio_id}.dub.wav'
        return found if found.exists() else None
    synced = _directory() / f'{audio_id}.dub.sync.mp4'
    if kind == 'synced':
        return synced if synced.exists() else None
    return next((p for p in sorted(_directory().glob(f'{audio_id}.dub.*'))
                 if p.suffix != '.wav' and p != synced), None)
