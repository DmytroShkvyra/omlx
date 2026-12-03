# SPDX-License-Identifier: Apache-2.0
"""Corrections for sb1992/latentsync-mlx at commit 8370f1f.

The 1.6 config uses joint temporal/spatial GroupNorm in its residual blocks;
the port normalizes each frame separately. Spatial/temporal transformers and
the SD VAE also need upstream's 1e-6 epsilon instead of MLX's 1e-5 default.
These changes affect only the isolated lip-sync process.
"""


def configure(unet, vae):
    import mlx.core as mx
    import mlx.nn as nn
    from latentsync_mlx.attention import Attention
    from latentsync_mlx.resnet import InflatedGroupNorm

    # NHWC 5D GroupNorm includes F, H and W as spatial axes, matching the
    # non-inflated torch.nn.GroupNorm selected by stage2_512.yaml.
    InflatedGroupNorm.__call__ = nn.GroupNorm.__call__
    for name, module in unet.named_modules():
        if isinstance(module, nn.GroupNorm) and not isinstance(module, InflatedGroupNorm):
            module.eps = 1e-6
    for name, module in vae.named_modules():
        if isinstance(module, nn.GroupNorm):
            module.eps = 1e-6

    def attention(self, x, encoder_hidden_states=None):
        batch, length, _ = x.shape
        context = x if encoder_hidden_states is None else encoder_hidden_states
        q = self.to_q(x).reshape(batch, length, self.heads, self.dim_head).transpose(0, 2, 1, 3)
        k = self.to_k(context).reshape(batch, context.shape[1], self.heads, self.dim_head).transpose(0, 2, 1, 3)
        v = self.to_v(context).reshape(batch, context.shape[1], self.heads, self.dim_head).transpose(0, 2, 1, 3)
        # Metal's fused attention kernel needs a supported head width. The
        # first SD1.5 block uses 40; zero-padding to 64 preserves dot products
        # and the original scale, and avoids a quadratic 4096x4096 fallback.
        if self.dim_head == 40:
            padding = [(0, 0), (0, 0), (0, 0), (0, 24)]
            q, k, v = (mx.pad(tensor, padding) for tensor in (q, k, v))
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        out = out[..., :self.dim_head]
        return self.to_out(out.transpose(0, 2, 1, 3).reshape(batch, length, -1))

    Attention.__call__ = attention
