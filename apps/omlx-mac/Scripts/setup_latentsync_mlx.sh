#!/bin/zsh
# Install only into the separate LatentSync runtime; oMLX dependencies stay separate.
# First prepare upstream weights/runtime with setup_latentsync.sh.
set -euo pipefail
TARGET="${1:-/Volumes/T7 Shield/latentsync}"
MLX_COMMIT=8370f1ff2b7c240c9ea78cbeb134c254336f6806
if [[ ! -x "$TARGET/venv/bin/python" || ! -f "$TARGET/checkpoints/latentsync_unet.pt" ]]; then
  echo 'Run setup_latentsync.sh with the same target directory first.' >&2
  exit 1
fi
if [[ ! -d "$TARGET/mlx-code" ]]; then
  git clone https://github.com/sb1992/latentsync-mlx.git "$TARGET/mlx-code"
fi
git -C "$TARGET/mlx-code" checkout "$MLX_COMMIT"
"$TARGET/venv/bin/python" -m pip install 'mlx==0.32.4'
"$TARGET/venv/bin/python" - "$TARGET" <<'PY'
import gc
import json
from pathlib import Path
import sys
import mlx.core as mx
root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(root / 'mlx-code'))
from latentsync_mlx.convert_weights import convert_unet_weights, convert_vae_weights
from latentsync_mlx.unet import UNet3DConditionModel
from latentsync_mlx.vae import Autoencoder
output = root / 'checkpoints/mlx'
output.mkdir(parents=True, exist_ok=True)
for name in ('unet', 'vae'):
    target = output / f'{name}.safetensors'
    if not target.exists():
        temporary = target.with_name(name + '.tmp.safetensors')
        if name == 'unet':
            convert_unet_weights(str(root / 'checkpoints/latentsync_unet.pt'), str(temporary))
        else:
            convert_vae_weights(str(root / 'checkpoints/sd-vae-ft-mse'), str(temporary))
        temporary.replace(target)
    model = UNet3DConditionModel() if name == 'unet' else Autoencoder()
    model.load_weights(list(mx.load(str(target)).items()), strict=True)
    print(name, 'STRICT_LOAD_OK')
    del model
    gc.collect()
    mx.clear_cache()
(output / 'manifest.json').write_text(json.dumps({
    'source': 'ByteDance/LatentSync-1.6', 'resolution': 512,
    'mlx_port_commit': '8370f1ff2b7c240c9ea78cbeb134c254336f6806',
    'format': 'safetensors', 'converted_dtype': 'float32', 'inference_dtype': 'float16',
}, indent=2) + '\n')
PY
echo MLX_SETUP_OK
