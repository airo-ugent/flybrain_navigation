"""DINOv2 ViT-S/14 backbone (LVD-142M weights) in plain torch, matching the official state dict
(github.com/facebookresearch/dinov2, dinov2/models/vision_transformer.py at the pinned commit): no
registers, LayerScale, LayerNorm eps 1e-6, bicubic position-embedding interpolation with the 0.1 offset.
Weights load with torch.load(weights_only=True) after a SHA-256 check against data/manifests/dinov2.yaml.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import yaml
from torch import nn

DATA = Path(__file__).resolve().parents[2] / "data"
MANIFEST = DATA / "manifests" / "dinov2.yaml"
CHECKPOINT = "raw/dinov2/vits14/dinov2_vits14_pretrain.pth"
DIM, DEPTH, HEADS, PATCH = 384, 12, 6, 14


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(DIM, eps=1e-6), nn.LayerNorm(DIM, eps=1e-6)
        self.attn = nn.Module()
        self.attn.qkv, self.attn.proj = nn.Linear(DIM, 3 * DIM), nn.Linear(DIM, DIM)
        self.mlp = nn.Module()
        self.mlp.fc1, self.mlp.fc2 = nn.Linear(DIM, 4 * DIM), nn.Linear(4 * DIM, DIM)
        self.ls1, self.ls2 = nn.Module(), nn.Module()
        self.ls1.gamma, self.ls2.gamma = nn.Parameter(torch.ones(DIM)), nn.Parameter(torch.ones(DIM))

    def forward(self, x):
        b, n, _ = x.shape
        q, k, v = self.attn.qkv(self.norm1(x)).reshape(b, n, 3, HEADS, DIM // HEADS).permute(2, 0, 3, 1, 4)
        a = nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, DIM)
        x = x + self.ls1.gamma * self.attn.proj(a)
        return x + self.ls2.gamma * self.mlp.fc2(nn.functional.gelu(self.mlp.fc1(self.norm2(x))))


class ViTS14(nn.Module):
    def __init__(self):
        super().__init__()
        self.cls_token = nn.Parameter(torch.zeros(1, 1, DIM))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 37 * 37, DIM))
        self.mask_token = nn.Parameter(torch.zeros(1, DIM))  # unused; in the state dict
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, DIM, PATCH, PATCH)
        self.blocks = nn.ModuleList(Block() for _ in range(DEPTH))
        self.norm = nn.LayerNorm(DIM, eps=1e-6)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """Normalised patch tokens (B, H/14, W/14, 384) of ImageNet-normalised images (B, 3, H, W)."""
        h, w = img.shape[-2] // PATCH, img.shape[-1] // PATCH
        x = self.patch_embed.proj(img).flatten(2).transpose(1, 2)
        pos = self.pos_embed[:, 1:].reshape(1, 37, 37, DIM).permute(0, 3, 1, 2)
        pos = nn.functional.interpolate(pos, scale_factor=((h + 0.1) / 37, (w + 0.1) / 37), mode="bicubic")
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(len(x), -1, -1)
        x = torch.cat([cls, x + pos.flatten(2).transpose(1, 2)], 1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)[:, 1:].reshape(-1, h, w, DIM)


def load(path: Path | None = None) -> ViTS14:
    """The pinned backbone in eval mode; ValueError if the file's SHA-256 is not the manifest's pin."""
    path = Path(path or DATA / CHECKPOINT)
    pin = next(f["sha256"] for f in yaml.safe_load(MANIFEST.read_text())["files"] if f["path"] == CHECKPOINT)
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != pin:
        raise ValueError(f"{path}: SHA-256 {got} is not the pinned checkpoint")
    model = ViTS14()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return model.eval()
