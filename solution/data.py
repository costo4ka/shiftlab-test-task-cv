from __future__ import annotations
import csv
import random
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from . import config, text_render


def letterbox(img: Image.Image, h: int, w: int, pad_color) -> Image.Image:
    img = img.convert('RGB')
    ow, oh = img.size
    scale = min(w / ow, h / oh)
    nw, nh = (max(1, round(ow * scale)), max(1, round(oh * scale)))
    img = img.resize((nw, nh), Image.BICUBIC)
    canvas = Image.new('RGB', (w, h), pad_color)
    canvas.paste(img, ((w - nw) // 2, (h - nh) // 2))
    return canvas


def _edge_color(img: Image.Image) -> tuple[int, int, int]:
    a = np.asarray(img.convert('RGB'))
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]], axis=0)
    return tuple((int(x) for x in np.median(border, axis=0)))


def pil_to_tensor(img: Image.Image) -> torch.Tensor:
    a = np.asarray(img.convert('RGB'), dtype=np.float32) / 255.0
    t = torch.from_numpy(a).permute(2, 0, 1)
    return t * 2.0 - 1.0


def tensor_to_pil(t: torch.Tensor) -> Image.Image:
    t = t.detach().cpu().clamp(-1, 1)
    a = ((t + 1.0) / 2.0 * 255.0).permute(1, 2, 0).numpy().astype(np.uint8)
    return Image.fromarray(a, 'RGB')


def build_clean_domain(n: int = config.N_CLEAN, seed: int = config.DEFAULT.seed, out_dir: Path | None = None) -> Path:
    out_dir = out_dir or config.DATASET_DIR / 'clean'
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_path = out_dir / 'labels.tsv'
    existing = list(out_dir.glob('*.png'))
    if len(existing) >= n and labels_path.exists():
        print(f'[clean] уже готово: {len(existing)} картинок в {out_dir}')
        return out_dir
    rng = random.Random(seed)
    with open(labels_path, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, delimiter='\t')
        for i in range(n):
            text = text_render.random_text(rng)
            img = text_render.render_text(text, rng)
            name = f'clean_{i:06d}.png'
            img.save(out_dir / name)
            w.writerow([name, text])
    print(f'[clean] сгенерировано {n} картинок -> {out_dir}')
    return out_dir


def build_degraded_domain(n: int = config.N_DEGRADED, seed: int = config.DEFAULT.seed,
                          out_dir: Path | None = None) -> Path:
    from .degrade import build_synthetic_degraded
    out_dir = out_dir or config.DATASET_DIR / 'degraded_synth'
    return build_synthetic_degraded(n=n, seed=seed, out_dir=out_dir)


def build_test_domain(n: int = config.N_TEST, seed: int = config.DEFAULT.seed + 777,
                      out_dir: Path | None = None) -> Path:
    out_dir = out_dir or config.DATASET_DIR / 'test_clean'
    return build_clean_domain(n=n, seed=seed, out_dir=out_dir)


def _read_labels(d: Path) -> list[tuple[str, str]]:
    rows = []
    with open(d / 'labels.tsv', encoding='utf-8') as f:
        for r in csv.reader(f, delimiter='\t'):
            if len(r) >= 2:
                rows.append((r[0], r[1]))
    return rows


class LabeledImageDataset(Dataset):

    def __init__(self, root: Path, domain: str, h: int = config.IMG_H, w: int = config.IMG_W):
        self.root = Path(root)
        self.domain = domain
        self.h, self.w = (h, w)
        self.rows = _read_labels(self.root)

    def __len__(self):
        return len(self.rows)

    def _load(self, name: str) -> Image.Image:
        img = Image.open(self.root / name).convert('RGB')
        pad = (255, 255, 255) if self.domain == 'A' else _edge_color(img)
        return letterbox(img, self.h, self.w, pad)

    def __getitem__(self, i: int):
        name, label = self.rows[i]
        return (pil_to_tensor(self._load(name)), label, name)


class UnpairedDataset(Dataset):

    def __init__(self, dir_A: Path, dir_B: Path, h: int = config.IMG_H, w: int = config.IMG_W, seed: int = 0):
        self.ds_A = LabeledImageDataset(dir_A, 'A', h, w)
        self.ds_B = LabeledImageDataset(dir_B, 'B', h, w)
        self.rng = random.Random(seed)
        self.n = max(len(self.ds_A), len(self.ds_B))

    def __len__(self):
        return self.n

    def __getitem__(self, i: int):
        a, _, _ = self.ds_A[i % len(self.ds_A)]
        b, _, _ = self.ds_B[self.rng.randint(0, len(self.ds_B) - 1)]
        return {'A': a, 'B': b}


def prepare_all(n_clean: int = config.N_CLEAN, n_degraded: int = config.N_DEGRADED, n_test: int = config.N_TEST) -> \
dict[str, Path]:
    return {'clean': build_clean_domain(n_clean), 'degraded': build_degraded_domain(n=n_degraded),
            'test_clean': build_test_domain(n_test)}
