from __future__ import annotations
import random
import cv2
import numpy as np
from PIL import Image


def _bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.asarray(img.convert('RGB')), cv2.COLOR_RGB2BGR)


def _pil(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))


def _np_rng(rng: random.Random) -> np.random.Generator:
    return np.random.default_rng(rng.randint(0, 2 ** 32 - 1))


def _tint_background(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    h, w = arr.shape[:2]
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    bg_mask = gray > 180
    base = rng.randint(205, 245)
    color = np.array([np.clip(base + rng.randint(-16, 16), 160, 255) for _ in range(3)], dtype=np.float32)
    grad = np.linspace(rng.uniform(0.92, 1.03), rng.uniform(0.92, 1.03), w, dtype=np.float32)
    bg = color[None, None, :] * grad[None, :, None]
    bg = np.broadcast_to(bg, arr.shape).astype(np.uint8)
    out = arr.copy()
    out[bg_mask] = bg[bg_mask]
    return out


def _add_noise(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    nrng = _np_rng(rng)
    mode = rng.choice(['gauss', 'sp', 'speckle'])
    a = arr.astype(np.float32)
    if mode == 'gauss':
        sigma = rng.uniform(5, 30)
        a += nrng.normal(0, sigma, arr.shape)
    elif mode == 'speckle':
        a += a * nrng.normal(0, rng.uniform(0.05, 0.18), arr.shape)
    else:
        amount = rng.uniform(0.01, 0.06)
        n = int(amount * arr.size / 3)
        ys = nrng.integers(0, arr.shape[0], n)
        xs = nrng.integers(0, arr.shape[1], n)
        a[ys, xs] = np.where(nrng.random((n, 1)) > 0.5, 255, 0)
    return np.clip(a, 0, 255).astype(np.uint8)


def _add_lines(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    out = arr.copy()
    h, w = arr.shape[:2]
    for _ in range(rng.randint(1, 3)):
        gray = rng.randint(30, 135)
        color = (gray, gray, gray)
        thick = rng.randint(1, 2)
        if rng.random() < 0.78:
            y = rng.randint(2, h - 3)
            x1 = rng.randint(0, max(1, w // 8))
            x2 = rng.randint(max(x1 + 20, w * 5 // 8), w - 1)
            cv2.line(out, (x1, y), (x2, y + rng.randint(-2, 2)), color, thick)
        else:
            x1 = rng.randint(0, w - 35)
            y1 = rng.randint(4, h - 5)
            dx = rng.randint(30, 110)
            dy = rng.randint(-8, 8)
            x2 = min(w - 1, x1 + dx)
            y2 = int(np.clip(y1 + dy, 0, h - 1))
            cv2.line(out, (x1, y1), (x2, y2), color, thick)
    return out


def _blur(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    k = rng.choice([3, 3, 5])
    if rng.random() < 0.5:
        return cv2.GaussianBlur(arr, (k, k), 0)
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    return cv2.filter2D(arr, -1, kernel)


def _jpeg(arr: np.ndarray, rng: random.Random) -> np.ndarray:
    q = rng.randint(20, 60)
    ok, enc = cv2.imencode('.jpg', arr, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR) if ok else arr


def degrade(img: Image.Image, rng: random.Random | None = None) -> Image.Image:
    rng = rng or random.Random()
    arr = _bgr(img)
    if rng.random() < 0.7:
        arr = _tint_background(arr, rng)
    if rng.random() < 0.45:
        arr = _add_lines(arr, rng)
    if rng.random() < 0.8:
        arr = _add_noise(arr, rng)
    if rng.random() < 0.5:
        arr = _blur(arr, rng)
    if rng.random() < 0.6:
        arr = _jpeg(arr, rng)
    return _pil(arr)


def build_synthetic_degraded(n: int, seed: int, out_dir, render_seed_offset: int = 999):
    import csv
    from pathlib import Path
    from . import config, text_render
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_path = out_dir / 'labels.tsv'
    rng = random.Random(seed)
    rng_txt = random.Random(seed + render_seed_offset)
    rows = []
    for i in range(n):
        text = text_render.random_text(rng_txt)
        clean = text_render.render_text(text, rng_txt)
        dirty = degrade(clean, rng)
        name = f'syn_{i:06d}.jpg'
        dirty.save(out_dir / name, quality=90)
        rows.append((name, text))
    with open(labels_path, 'w', encoding='utf-8', newline='') as f:
        csv.writer(f, delimiter='\t').writerows(rows)
    print(f'[synthetic-degraded] {n} картинок -> {out_dir}')
    return out_dir
