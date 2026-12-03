# SPDX-License-Identifier: Apache-2.0
# Fork modification: LatentSync 1.6 lip-sync post-processing of a dubbed video.
"""Runs inside the LatentSync runtime (its own venv with PyTorch; see
apps/omlx-mac/Scripts/setup_latentsync.sh), never in the server process.

    python lipsync_worker.py job.json

job.json: {"code": LatentSync checkout, "checkpoints": dir, "video": original video,
"audio": dubbed track (any rate), "out": silent output video, "spans": [[start, end], ...]
seconds where the dub speaks, "steps": 20, "guidance": 1.5, "device": "mps"}.

The video is streamed through FFmpeg at 25 fps, frame by frame: only frames
inside a span that show a face are regenerated (16 at a time, LatentSync's
window); every other frame is copied, so silence, screen shares and cut-aways
cost nothing and the whole film never has to fit in memory. One JSON line per
progress step goes to stdout.
"""
import json
import math
import os
import subprocess
import sys
import time
import types

FPS = 25
WINDOW = 16          # frames per LatentSync inference
MAX_RUN = 200        # frames buffered at once (8 s)
MIN_RUN = 4          # shorter face runs are copied unchanged
RESOLUTION = 512
ATTENTION_SLICE_BYTES = 1 << 30


def say(**event):
    print(json.dumps(event), flush=True)


def probe(path):
    out = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                          'stream=width,height:format=duration', '-of', 'json', path],
                         capture_output=True, check=True).stdout
    info = json.loads(out)
    stream = info['streams'][0]
    return int(stream['width']), int(stream['height']), float(info['format']['duration'])


def frame_flags(spans, total):
    flags = bytearray(total)
    for start, end in spans:
        for index in range(max(0, int(start * FPS) - 2), min(total, int(math.ceil(end * FPS)) + 2)):
            flags[index] = 1
    return flags


def main(job_path):
    job = json.load(open(job_path))
    sys.path.insert(0, job['code'])
    os.chdir(job['code'])
    # util.py imports decord at module level; frames are read with FFmpeg here.
    sys.modules.setdefault('decord', types.SimpleNamespace(AudioReader=None, VideoReader=None))
    # A few small ops (the 3x3 determinant of the face alignment) have no MPS kernel.
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    import numpy as np
    import torch
    import torchvision
    from torchvision import transforms
    from omegaconf import OmegaConf
    from diffusers import AutoencoderKL, DDIMScheduler
    from insightface.app import FaceAnalysis
    import latentsync.utils.face_detector as face_detector
    checkpoints = job['checkpoints']

    def detector_init(self, device='cuda'):
        # CPU/Core ML ONNX providers instead of CUDA.
        self.app = FaceAnalysis(allowed_modules=['detection', 'landmark_2d_106'],
                                root=os.path.join(checkpoints, 'auxiliary'),
                                providers=['CoreMLExecutionProvider', 'CPUExecutionProvider'])
        self.app.prepare(ctx_id=-1, det_size=(512, 512))
    face_detector.FaceDetector.__init__ = detector_init
    from latentsync.models.unet import UNet3DConditionModel
    from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
    from latentsync.utils.image_processor import ImageProcessor, load_fixed_mask
    from latentsync.whisper.audio2feature import Audio2Feature

    device = torch.device(job.get('device') or ('mps' if torch.backends.mps.is_available() else 'cpu'))
    if device.type == 'mps':
        # MPS attention materialises the full score matrix: at 64x64 latents that is
        # 4096x4096 per head for 32 frames at once, tens of GB, so the GPU swaps.
        # Slice the batch so one slice stays near ATTENTION_SLICE_BYTES.
        import torch.nn.functional as functional
        fused = functional.scaled_dot_product_attention

        def sliced(query, key, value, attn_mask=None, **kwargs):
            per_item = query.shape[-3] * query.shape[-2] * key.shape[-2] * query.element_size() if query.dim() == 4 \
                else query.shape[-2] * key.shape[-2] * query.element_size()
            step = max(1, int(ATTENTION_SLICE_BYTES // max(per_item, 1)))
            if attn_mask is not None or query.shape[0] <= step:
                return fused(query, key, value, attn_mask=attn_mask, **kwargs)
            return torch.cat([fused(query[i:i + step], key[i:i + step], value[i:i + step], **kwargs)
                              for i in range(0, query.shape[0], step)])
        functional.scaled_dot_product_attention = sliced
    dtype = torch.float16 if device.type != 'cpu' else torch.float32
    steps, guidance = int(job.get('steps', 20)), float(job.get('guidance', 1.5))
    config = OmegaConf.load('configs/unet/stage2_512.yaml')
    say(stage='load')

    width, height, duration = probe(job['video'])
    total = int(duration * FPS)
    flags = frame_flags(job.get('spans') or [[0, duration]], total)
    planned = sum(flags)
    say(stage='plan', frames=total, sync_frames=planned)

    with __import__('tempfile').TemporaryDirectory() as folder:
        audio16 = os.path.join(folder, 'audio.wav')
        subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-i', job['audio'], '-ac', '1', '-ar', '16000',
                        audio16], check=True)
        encoder = Audio2Feature(model_path=os.path.join(checkpoints, 'whisper/tiny.pt'), device='cpu',
                                num_frames=config.data.num_frames, audio_feat_length=config.data.audio_feat_length)
        say(stage='audio')
        features = encoder.audio2feat(audio16)

    vae = AutoencoderKL.from_pretrained(os.path.join(checkpoints, 'sd-vae-ft-mse'), torch_dtype=dtype)
    vae.config.scaling_factor, vae.config.shift_factor = 0.18215, 0
    unet, _ = UNet3DConditionModel.from_pretrained(OmegaConf.to_container(config.model),
                                                   os.path.join(checkpoints, 'latentsync_unet.pt'), device='cpu')
    unet = unet.to(device=device, dtype=dtype).eval()
    vae = vae.to(device)
    scheduler = DDIMScheduler.from_pretrained('configs')
    pipe = LipsyncPipeline(vae=vae, audio_encoder=encoder, unet=unet, scheduler=scheduler).to(device)
    mask = load_fixed_mask(RESOLUTION, 'latentsync/utils/mask.png')
    processor = ImageProcessor(RESOLUTION, device=str(device), mask_image=mask)
    pipe.image_processor = processor
    scheduler.set_timesteps(steps, device=device)
    generator = torch.Generator(device='cpu').manual_seed(int(job.get('seed', 1247)))
    noise = torch.randn((1, vae.config.latent_channels, 1, RESOLUTION // 8, RESOLUTION // 8),
                        generator=generator, dtype=dtype).to(device) * scheduler.init_noise_sigma
    cfg = guidance > 1.0

    def audio_window(indices):
        chunks = [encoder.get_sliced_feature(feature_array=features, vid_idx=i, fps=FPS)[0] for i in indices]
        embeds = torch.stack(chunks).to(device, dtype=dtype)
        return torch.cat([torch.zeros_like(embeds), embeds]) if cfg else embeds

    @torch.no_grad()
    def sync(frames, indices):
        """Regenerate the mouth in consecutive frames that all show a face."""
        processor.restorer.p_bias = None   # no landmark smoothing across a cut
        faces, boxes, matrices = [], [], []
        for frame in frames:
            face, box, matrix = processor.affine_transform(frame)
            faces.append(face); boxes.append(box); matrices.append(matrix)
        faces = torch.stack(faces)
        out = []
        for start in range(0, len(frames), WINDOW):
            window_started = time.monotonic()
            part = faces[start:start + WINDOW]
            count = len(part)
            if count < WINDOW:  # pad the last window, drop the padding afterwards
                part = torch.cat([part, part[-1:].repeat(WINDOW - count, 1, 1, 1)])
            ids = list(indices[start:start + WINDOW]) + [indices[start + count - 1]] * (WINDOW - count)
            ref, masked, masks = processor.prepare_masks_and_masked_images(part, affine_transform=False)
            mask_latents, masked_latents = pipe.prepare_mask_latents(masks, masked, RESOLUTION, RESOLUTION, dtype,
                                                                     device, None, cfg)
            ref_latents = pipe.prepare_image_latents(ref, device, dtype, None, cfg)
            embeds = audio_window(ids)
            latents = noise.repeat(1, 1, WINDOW, 1, 1)
            for t in scheduler.timesteps:
                model_in = torch.cat([latents] * 2) if cfg else latents
                model_in = scheduler.scale_model_input(model_in, t)
                model_in = torch.cat([model_in, mask_latents, masked_latents, ref_latents], dim=1)
                noise_pred = unet(model_in, t, encoder_hidden_states=embeds).sample
                if cfg:
                    uncond, cond = noise_pred.chunk(2)
                    noise_pred = uncond + guidance * (cond - uncond)
                latents = scheduler.step(noise_pred, t, latents).prev_sample
            decoded = pipe.decode_latents(latents)
            decoded = pipe.paste_surrounding_pixels_back(decoded, ref, 1 - masks, device, dtype)
            out.append(decoded[:count])
            say(stage='window', frames=count, seconds=round(time.monotonic() - window_started, 2))
        synced = torch.cat(out)
        result = []
        for k, face in enumerate(synced):
            x1, y1, x2, y2 = boxes[k]
            face = torchvision.transforms.functional.resize(
                face, size=(int(y2 - y1), int(x2 - x1)), interpolation=transforms.InterpolationMode.BICUBIC,
                antialias=True)
            result.append(processor.restorer.restore_img(frames[k], face, matrices[k]))
        return result

    reader = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-i', job['video'], '-an', '-vf', f'fps={FPS}',
                               '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-'], stdout=subprocess.PIPE)
    writer = subprocess.Popen(['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
                               '-s', f'{width}x{height}', '-r', str(FPS), '-i', '-', '-c:v', 'libx264', '-crf', '18',
                               '-preset', 'medium', '-pix_fmt', 'yuv420p', job['out']], stdin=subprocess.PIPE)
    size = width * height * 3
    done = synced = skipped = 0
    started = time.monotonic()
    run, run_ids = [], []

    def flush_run():
        nonlocal done, synced, skipped
        # Split the run where no face is found; those frames are copied.
        detected = []
        for frame in run:
            try:
                bbox, _ = processor.face_detector(frame)
            except Exception:
                bbox = None
            detected.append(bbox is not None)
        k = 0
        while k < len(run):
            j = k
            while j < len(run) and detected[j] == detected[k]:
                j += 1
            frames, ids = run[k:j], run_ids[k:j]
            if detected[k] and len(frames) >= MIN_RUN:
                try:
                    frames = sync(frames, ids)
                    synced += len(frames)
                except Exception as exc:  # a face lost mid-run: keep the original frames
                    say(stage='warning', detail=str(exc)[:200])
                    skipped += len(frames)
            else:
                skipped += len(frames)
            for frame in frames:
                writer.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
            done += len(frames)
            k = j
        elapsed = time.monotonic() - started
        say(stage='sync', done=done, synced=synced, skipped=skipped, planned=planned, elapsed=round(elapsed, 1))
        run.clear(); run_ids.clear()

    index = 0
    copied = 0
    while True:
        raw = reader.stdout.read(size)
        if len(raw) < size:
            break
        frame = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
        if index < total and flags[index]:
            run.append(frame.copy()); run_ids.append(index)
            if len(run) >= MAX_RUN:
                flush_run()
        else:
            if run:
                flush_run()
            writer.stdin.write(raw)
            copied += 1
        index += 1
    if run:
        flush_run()
    reader.wait()
    writer.stdin.close()
    if writer.wait() != 0:
        raise RuntimeError('FFmpeg could not write the video')
    say(stage='done', frames=index, synced=synced, elapsed=round(time.monotonic() - started, 1))


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except Exception as exc:
        say(stage='error', detail=f'{type(exc).__name__}: {exc}'[:500])
        raise

