# SPDX-License-Identifier: Apache-2.0
"""Join uploaded recording fragments on one continuous media timeline."""
import json
import math

from .recordings import VIDEO_SIZES, tool
from .visual_context import command_bytes


async def join_recording_parts(paths, directory, video_size):
    """Normalize and concatenate fragments in upload order, returning the output path."""
    ffmpeg, ffprobe = tool('ffmpeg'), tool('ffprobe')
    if not ffmpeg or not ffprobe:
        raise ValueError('Для об’єднання фрагментів потрібні FFmpeg та FFprobe.')

    inputs = []
    canvas = None
    for index, path in enumerate(paths, 1):
        try:
            raw = await command_bytes(ffprobe, '-v', 'error', '-show_entries',
                                      'format=duration:stream=index,codec_type,width,height:'
                                      'stream_disposition=attached_pic:stream_side_data=rotation',
                                      '-of', 'json', str(path))
            info = json.loads(raw)
            seconds = float(info['format']['duration'])
        except (RuntimeError, KeyError, ValueError) as exc:
            raise ValueError(f'Не вдалося визначити тривалість фрагмента {index}.') from exc
        picture = next((stream for stream in info['streams']
                      if stream['codec_type'] == 'video'
                      and not stream.get('disposition', {}).get('attached_pic')), None)
        video = picture['index'] if picture else None
        if picture and canvas is None:
            width, height = picture['width'], picture['height']
            rotation = next((item['rotation'] for item in picture.get('side_data_list', [])
                             if 'rotation' in item), 0)
            if rotation % 180:
                width, height = height, width
            if video_size:
                max_width, max_height = VIDEO_SIZES[video_size]
                if height > width:
                    max_width, max_height = max_height, max_width
                scale = min(1, max_width / width, max_height / height)
                width, height = int(width * scale), int(height * scale)
            canvas = (max(2, width // 2 * 2), max(2, height // 2 * 2))
        audio = next((stream['index'] for stream in info['streams'] if stream['codec_type'] == 'audio'), None)
        if not math.isfinite(seconds) or seconds <= 0 or (video is None and audio is None):
            raise ValueError(f'Фрагмент {index} не містить придатного аудіо або відео.')
        inputs.append((path, seconds, video, audio))

    if all(audio is None for _, _, _, audio in inputs):
        raise ValueError('У фрагментах немає аудіодоріжки для транскрипції.')
    if canvas:
        width, height = canvas
        video_filter = (f'scale={width}:{height}:force_original_aspect_ratio=decrease:force_divisible_by=2:reset_sar=1,'
                        f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=30,tpad=stop_mode=clone:stop=-1')
    entries = []
    for index, (path, seconds, video, audio) in enumerate(inputs, 1):
        command = [ffmpeg, '-nostdin', '-v', 'error', '-y', '-i', str(path)]
        if canvas and video is None:
            command.extend(('-f', 'lavfi', '-i', f'color=black:s={width}x{height}:r=30'))
        if audio is None:
            command.extend(('-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo'))
        if canvas:
            command.extend(('-map', '1:v' if video is None else f'0:{video}',
                            '-vf', video_filter, '-c:v', 'libx264', '-preset', 'fast',
                            '-crf', '18', '-pix_fmt', 'yuv420p'))
        command.extend(('-map', '1:a' if audio is None else f'0:{audio}',
                        '-af', 'apad', '-ar', '48000', '-ac', '2', '-sample_fmt', 's16', '-c:a', 'flac',
                        '-t', str(seconds)))
        entry = f'normalized-{index}.mkv'
        try:
            await command_bytes(*command, str(directory / entry), timeout=None)
        except RuntimeError as exc:
            raise ValueError(f'Не вдалося обробити фрагмент {index}. {exc}') from exc
        entries.append(f"file '{entry}'\n")

    manifest = directory / 'concat.txt'
    manifest.write_text(''.join(entries), encoding='ascii')
    output = directory / ('joined.mp4' if canvas else 'joined.flac')
    options = (['-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart']
               if canvas else ['-c:a', 'flac'])
    await command_bytes(ffmpeg, '-nostdin', '-v', 'error', '-y', '-f', 'concat',
                        '-safe', '1', '-i', str(manifest), *options, str(output), timeout=None)
    return output
