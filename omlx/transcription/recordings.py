# SPDX-License-Identifier: Apache-2.0
# Fork modification: keep a transcription's audio for later voice synthesis.
"""Recordings kept as 16 kHz mono WAV under <base-path>/transcription/recordings.

Voice references are cut from the original recording when the user asks to
speak a transcription, so the audio must outlive the request that produced
the transcript. Only the newest MAX_RECORDINGS younger than MAX_AGE_DAYS are
kept.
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
MAX_AGE_DAYS = 14
_ID = re.compile(r'^[0-9a-f]{32}$')


def _directory():
    return runtime_directory('recordings')


def _prune(directory):
    files = sorted(directory.glob('*.wav'), key=lambda p: p.stat().st_mtime, reverse=True)
    cutoff = time.time() - MAX_AGE_DAYS * 86400
    for index, path in enumerate(files):
        if index >= MAX_RECORDINGS or path.stat().st_mtime < cutoff:
            path.unlink(missing_ok=True)


def store(source, move=False):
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
