from __future__ import annotations
import random
from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
from . import config, text_render
from .data import letterbox, pil_to_tensor, tensor_to_pil


def suppress_chroma_artifacts(t: torch.Tensor, strength: float = 0.65) -> torch.Tensor:
    single = t.dim() == 3
    if single:
        t = t.unsqueeze(0)
    x = (t.clamp(-1, 1) + 1.0) / 2.0
    weights = torch.tensor([0.299, 0.587, 0.114], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    gray = (x * weights).sum(dim=1, keepdim=True)
    stripe_mask = (gray > 0.3).to(x.dtype)
    denom = stripe_mask.sum(dim=2, keepdim=True).clamp_min(1.0)
    col_mean = (x * stripe_mask).sum(dim=2, keepdim=True) / denom
    smooth = F.avg_pool1d(F.pad(col_mean.squeeze(2), (15, 15), mode='replicate'), kernel_size=31, stride=1).unsqueeze(2)
    x = (x - (col_mean - smooth) * stripe_mask * 0.8).clamp(0, 1)
    gray = (x * weights).sum(dim=1, keepdim=True)
    neutral = gray.repeat(1, 3, 1, 1)
    bg_mask = (gray > 0.48).to(x.dtype)
    y = x * (1.0 - strength * bg_mask) + neutral * (strength * bg_mask)
    y = y * 2.0 - 1.0
    return y[0] if single else y


def text2image(text: str, rng: random.Random | None = None, augment: bool = False) -> Image.Image:
    return text_render.render_text(text, rng or random.Random(0), augment=augment)


def prepare_input(img: Image.Image) -> torch.Tensor:
    canvas = letterbox(img, config.IMG_H, config.IMG_W, (255, 255, 255))
    return pil_to_tensor(canvas).unsqueeze(0)


@torch.no_grad()
def generate(G, inp: Image.Image | torch.Tensor, device: str | None = None, postprocess: bool = True) -> Image.Image:
    device = device or next(G.parameters()).device
    x = inp if torch.is_tensor(inp) else prepare_input(inp)
    if x.dim() == 3:
        x = x.unsqueeze(0)
    y = G(x.to(device))
    if postprocess:
        y = suppress_chroma_artifacts(y)
    return tensor_to_pil(y[0])


@torch.no_grad()
def text_to_degraded(G, text: str, rng: random.Random | None = None, device: str | None = None,
                     postprocess: bool = True) -> tuple[Image.Image, Image.Image]:
    clean = text2image(text, rng)
    dirty = generate(G, clean, device, postprocess=postprocess)
    return (clean, dirty)


@torch.no_grad()
def batch_degrade(G, clean_imgs: list[Image.Image], device: str | None = None, batch: int = 16,
                  postprocess: bool = True):
    device = device or next(G.parameters()).device
    xs = torch.cat([prepare_input(im) for im in clean_imgs], dim=0)
    outs = []
    for i in range(0, xs.size(0), batch):
        y = G(xs[i:i + batch].to(device))
        if postprocess:
            y = suppress_chroma_artifacts(y)
        outs.append(y.cpu())
    ys = torch.cat(outs, dim=0)
    dirty = [tensor_to_pil(ys[i]) for i in range(ys.size(0))]
    return (dirty, xs, ys)


def demo_grid(G, texts: list[str], out_path: Path | None = None, device: str | None = None) -> Image.Image:
    rng = random.Random(123)
    rows = []
    pad = 4
    cell_w = config.IMG_W
    for t in texts:
        clean, dirty = text_to_degraded(G, t, rng, device)
        row = Image.new('RGB', (cell_w * 2 + pad, config.IMG_H), (230, 230, 230))
        row.paste(clean, (0, 0))
        row.paste(dirty, (cell_w + pad, 0))
        rows.append(row)
    grid = Image.new('RGB', (cell_w * 2 + pad, (config.IMG_H + pad) * len(rows)), (230, 230, 230))
    for i, r in enumerate(rows):
        grid.paste(r, (0, i * (config.IMG_H + pad)))
    if out_path:
        grid.save(out_path)
    return grid
