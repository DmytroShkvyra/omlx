# SPDX-License-Identifier: Apache-2.0
"""Isolated LatentSync 1.6 worker: MLX UNet/VAE, CPU Whisper/face alignment.

Run with the LatentSync venv, not the oMLX server interpreter:
    python lipsync_mlx_worker.py job.json
The job specifies code, mlx_code, checkpoints, video, audio, out, and spans.
Output is a silent 25 fps MP4; the parent muxes the original dubbed WAV.
Only one unambiguous visible face is supported. Frames outside the supplied
speech spans, without a face, or with multiple faces are passed through.
"""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import types

FPS = 25
WINDOW = 16
RESOLUTION = 512


def say(**event):
    print(json.dumps(event), flush=True)


def main(job_path):
    job = json.loads(Path(job_path).read_text())
    sys.path[:0] = [job['mlx_code'], job['code']]
    os.chdir(job['code'])
    # Upstream imports decord even when none of its readers is used.
    sys.modules.setdefault('decord', types.SimpleNamespace(AudioReader=None, VideoReader=None))
    import cv2
    import mlx.core as mx
    import numpy as np
    import torch
    from insightface.app import FaceAnalysis
    from torchvision.transforms.functional import resize, InterpolationMode
    from latentsync.utils.face_detector import FaceDetector
    from latentsync.utils.affine_transform import AlignRestore
    from latentsync.utils.image_processor import ImageProcessor, load_fixed_mask
    from latentsync.whisper.audio2feature import Audio2Feature
    from latentsync_mlx.unet import UNet3DConditionModel
    from latentsync_mlx.vae import Autoencoder
    from lipsync_mlx_compat import configure
    from diffusers import DDIMScheduler

    checkpoints = Path(job['checkpoints'])
    steps = int(job.get('steps', 20))
    guidance = float(job.get('guidance', 1.5))
    if not 1 <= steps <= 50 or not 1 <= guidance <= 3:
        raise ValueError('Invalid inference steps or guidance')
    spans = job.get('spans')
    if spans is not None:
        spans = sorted((max(0, float(a)), float(b)) for a, b in spans if float(b) > float(a))
    mx.set_default_device(mx.gpu)
    mx.random.seed(int(job.get('seed', 1247)))
    say(stage='load', backend='mlx')
    unet = UNet3DConditionModel()
    vae = Autoencoder()
    configure(unet, vae)
    for name, model in [('unet', unet), ('vae', vae)]:
        weights = mx.load(str(checkpoints / 'mlx' / (name + '.safetensors')))
        model.load_weights([(k, v.astype(mx.float16)) for k, v in weights.items()], strict=True)
        model.eval()
        mx.eval(model.parameters())

    # Use the actual upstream DDIM schedule (including steps_offset and the
    # final alpha). The port's sampler differs for non-divisors of 1000.
    scheduler = DDIMScheduler.from_pretrained(str(Path(job['code']) / 'configs'))
    scheduler.set_timesteps(steps)
    timesteps = scheduler.timesteps.tolist()
    alphas = scheduler.alphas_cumprod.numpy()
    final_alpha = float(scheduler.final_alpha_cumprod)
    noise = mx.random.normal((1, WINDOW, 64, 64, 4)).astype(mx.float16)
    # Match LatentSync's shared initial noise across the temporal window.
    noise = mx.broadcast_to(noise[:, :1], noise.shape)

    encoder = Audio2Feature(model_path=str(checkpoints / 'whisper/tiny.pt'), device='cpu')
    say(stage='audio')
    with tempfile.TemporaryDirectory() as directory:
        audio = str(Path(directory) / 'speech.wav')
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', job['audio'],
                        '-ac', '1', '-ar', '16000', audio], check=True)
        features = encoder.audio2feat(audio)
    # No torch model is used on the GPU; free Whisper after feature extraction.
    del encoder.model

    app = FaceAnalysis(allowed_modules=['detection', 'landmark_2d_106'],
                       root=str(checkpoints / 'auxiliary'), providers=['CPUExecutionProvider'])
    app.prepare(ctx_id=-1, det_size=(512, 512))
    detector = FaceDetector.__new__(FaceDetector)
    processor = ImageProcessor(RESOLUTION, device='cpu', mask_image=load_fixed_mask(RESOLUTION))
    processor.restorer = AlignRestore(resolution=RESOLUTION, device='cpu', dtype=torch.float32)

    class CachedAnalysis:
        faces = []

        def get(self, frame):
            return self.faces

    detector.app = CachedAnalysis()
    processor.face_detector = detector

    info = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height', '-of', 'json', job['video']],
        capture_output=True, check=True).stdout)
    width, height = (int(info['streams'][0][key]) for key in ('width', 'height'))
    # Read/write one window at a time, independent of the film's duration.
    reader = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-i', job['video'], '-an',
        '-vf', f'fps={FPS},setpts=PTS-STARTPTS', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    writer = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo',
        '-pix_fmt', 'rgb24', '-s', f'{width}x{height}', '-r', str(FPS), '-i', '-', '-an',
        '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-crf', '18',
        '-pix_fmt', 'yuv420p', job['out']], stdin=subprocess.PIPE)
    index = synced = ambiguous = no_face = 0
    run = []
    started = time.monotonic()
    span_index = 0
    previous_preview = None

    def encode(images):
        result = []
        for image in images:
            mean, _ = vae.encode(image[None])
            result.append(mean * vae.scaling_factor)
            mx.eval(result[-1])
        return mx.concatenate(result)

    def flush():
        nonlocal synced
        if not run:
            return
        count = len(run)
        faces = torch.stack([entry[1] for entry in run])
        faces = torch.cat([faces, faces[-1:].repeat(WINDOW - count, 1, 1, 1)])
        ref, masked, mask = processor.prepare_masks_and_masked_images(faces)
        ref_mx = mx.array(ref.numpy().transpose(0, 2, 3, 1)).astype(mx.float16)
        masked_mx = mx.array(masked.numpy().transpose(0, 2, 3, 1)).astype(mx.float16)
        mask_mx = mx.array(torch.nn.functional.interpolate(mask, size=(64, 64)).numpy()
                           .transpose(0, 2, 3, 1)).astype(mx.float16)
        condition = mx.concatenate([mask_mx, encode(masked_mx), encode(ref_mx)], axis=-1)[None]
        ids = [entry[4] for entry in run] + [run[-1][4]] * (WINDOW - count)
        chunks = torch.stack([encoder.get_sliced_feature(features, vid_idx=i, fps=FPS)[0] for i in ids])
        audio_mx = mx.array(chunks.numpy())[None].astype(mx.float16)
        cfg = guidance > 1
        if cfg:
            condition = mx.concatenate([condition, condition])
            audio_mx = mx.concatenate([mx.zeros_like(audio_mx), audio_mx])
        latents = noise
        window_started = time.monotonic()
        for t in timesteps:
            model_input = mx.concatenate([latents, latents]) if cfg else latents
            pred = unet(mx.concatenate([model_input, condition], axis=-1), mx.array([t]),
                        encoder_hidden_states=audio_mx)
            if cfg:
                uncond, cond = mx.split(pred, 2)
                pred = uncond + guidance * (cond - uncond)
            prev = t - scheduler.config.num_train_timesteps // steps
            alpha = float(alphas[t])
            alpha_prev = float(alphas[prev]) if prev >= 0 else final_alpha
            # FP32 accumulation avoids repeated FP16 rounding in DDIM updates.
            clean = (latents.astype(mx.float32) - math.sqrt(1 - alpha) * pred.astype(mx.float32)) / math.sqrt(alpha)
            latents = (math.sqrt(alpha_prev) * clean + math.sqrt(1 - alpha_prev) * pred).astype(mx.float16)
            mx.eval(latents)
        for k, entry in enumerate(run):
            decoded = vae.decode(latents[0, k:k + 1] / vae.scaling_factor)
            original_mask = mx.array(mask[k:k + 1].numpy().transpose(0, 2, 3, 1)).astype(mx.float16)
            combined = decoded * (1 - original_mask) + ref_mx[k:k + 1] * original_mask
            pixels = np.array(combined.astype(mx.float32))[0]
            if not np.isfinite(pixels).all():
                raise RuntimeError('Non-finite MLX output')
            face = torch.from_numpy(pixels.transpose(2, 0, 1).copy())
            frame, _, box, affine, _ = entry
            x1, y1, x2, y2 = box
            face = resize(face, [int(y2 - y1), int(x2 - x1)],
                          interpolation=InterpolationMode.BICUBIC, antialias=True)
            restored = processor.restorer.restore_img(frame, face, affine)
            writer.stdin.write(np.ascontiguousarray(restored).tobytes())
        synced += count
        run.clear()
        mx.clear_cache()
        say(stage='sync', done=index, synced=synced, ambiguous=ambiguous, no_face=no_face,
            window_seconds=round(time.monotonic() - window_started, 2),
            elapsed=round(time.monotonic() - started, 1))

    size = width * height * 3
    try:
        while True:
            # Buffered reads may return short chunks; EOF is valid only on a frame boundary.
            raw = bytearray()
            while len(raw) < size:
                part = reader.stdout.read(size - len(raw))
                if not part:
                    break
                raw.extend(part)
            if not raw:
                break
            if len(raw) != size:
                raise RuntimeError('Incomplete input video frame')
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()
            now = index / FPS
            while spans is not None and span_index < len(spans) and spans[span_index][1] < now - 0.08:
                span_index += 1
            speaking = spans is None or (span_index < len(spans) and spans[span_index][0] - 0.08 <= now)
            if speaking:
                # A scene cut breaks temporal context and landmark smoothing.
                preview = cv2.resize(frame, (32, 32)).astype(np.float32)
                if previous_preview is not None and np.abs(preview - previous_preview).mean() > 35:
                    flush()
                    processor.restorer.p_bias = None
                previous_preview = preview
                # InsightFace expects BGR; all alignment and encoding uses RGB.
                faces = [f for f in app.get(frame[:, :, ::-1]) if f.det_score >= 0.5
                         and f.bbox[2] - f.bbox[0] >= 50 and f.bbox[3] - f.bbox[1] >= 80]
                if len(faces) == 1:
                    detector.app.faces = faces
                    face, box, affine = processor.affine_transform(frame)
                    run.append((frame, face, box, affine, index))
                    if len(run) == WINDOW:
                        flush()
                    index += 1
                    continue
                ambiguous += int(len(faces) > 1)
                no_face += int(not faces)
            flush()
            processor.restorer.p_bias = None
            previous_preview = None
            writer.stdin.write(raw)
            index += 1
            if index % 250 == 0:
                say(stage='sync', done=index, synced=synced, ambiguous=ambiguous, no_face=no_face)
        flush()
        if reader.wait() != 0:
            raise RuntimeError('FFmpeg failed to decode the video')
        writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError('FFmpeg failed to encode the video')
        if not index:
            raise RuntimeError('Video has no frames')
        say(stage='done', frames=index, synced=synced, ambiguous=ambiguous, no_face=no_face,
            seconds=round(time.monotonic() - started, 2), peak_gb=round(mx.get_peak_memory() / 1e9, 2))
    finally:
        for process in (reader, writer):
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            for stream in (process.stdin, process.stdout):
                if stream is not None and not stream.closed:
                    stream.close()


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except Exception as exc:
        say(stage='error', detail=f'{type(exc).__name__}: {exc}'[:500])
        raise
