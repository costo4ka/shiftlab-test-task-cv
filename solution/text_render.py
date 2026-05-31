from __future__ import annotations
import random
from functools import lru_cache
from typing import Sequence
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from . import config

_EN_WORDS = 'Tesseract sample document invoice receipt customer balance account total address delivery payment order number date signature contract company name report summary section chapter version model neural network image dataset training accuracy quality recognition printed scanned handwritten language'.split()
_RU_WORDS = 'образец документ накладная квитанция клиент баланс счёт итого адрес доставка оплата заказ номер дата подпись договор компания наименование отчёт раздел глава версия модель нейросеть изображение датасет обучение точность качество распознавание печатный сканированный рукописный русский английский язык'.split()


def _random_token(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.45:
        return rng.choice(_EN_WORDS)
    if r < 0.9:
        return rng.choice(_RU_WORDS)
    if r < 0.97:
        return rng.choice([str(rng.randint(0, 9999)), f'{rng.randint(0, 999)}.{rng.randint(0, 99):02d}',
                           f'{rng.randint(1, 28):02d}.{rng.randint(1, 12):02d}.{rng.randint(2000, 2026)}'])
    alpha = config.ALPHABET_EN + config.DIGITS
    return ''.join((rng.choice(alpha) for _ in range(rng.randint(3, 7))))


def random_text(rng: random.Random, max_chars: int = 22) -> str:
    n = rng.randint(1, 4)
    tokens: list[str] = []
    length = 0
    for _ in range(n):
        tok = _random_token(rng)
        if length + len(tok) + 1 > max_chars and tokens:
            break
        tokens.append(tok)
        length += len(tok) + 1
    return ' '.join(tokens) if tokens else _random_token(rng)


@lru_cache(maxsize=1)
def available_fonts() -> tuple[str, ...]:
    from pathlib import Path
    fonts = [f for f in config.FONT_CANDIDATES if Path(f).exists()]
    if not fonts:
        try:
            import matplotlib
            ttf = Path(matplotlib.get_data_path()) / 'fonts' / 'ttf'
            for name in ('DejaVuSans.ttf', 'DejaVuSerif.ttf', 'DejaVuSansMono.ttf'):
                if (ttf / name).exists():
                    fonts.append(str(ttf / name))
        except Exception:
            pass
    if not fonts:
        raise RuntimeError(
            'Не найден ни один шрифт с кириллицей. На Linux: sudo apt-get install fonts-dejavu-core fonts-freefont-ttf')
    return tuple(fonts)


@lru_cache(maxsize=256)
def _load_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size)


def render_text(text: str, rng: random.Random | None = None, *, height: int = config.IMG_H, width: int = config.IMG_W,
                augment: bool = True) -> Image.Image:
    rng = rng or random.Random()
    fonts = available_fonts()
    canvas = Image.new('RGB', (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font_path = rng.choice(fonts) if augment else fonts[0]
    pad_x = rng.randint(4, 12) if augment else 6
    pad_y = rng.randint(2, 8) if augment else 4
    max_w = width - 2 * pad_x
    max_h = height - 2 * pad_y
    size = max_h
    font = _load_font(font_path, size)
    for _ in range(40):
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = (bbox[2] - bbox[0], bbox[3] - bbox[1])
        if tw <= max_w and th <= max_h:
            break
        size -= 1
        if size < 8:
            break
        font = _load_font(font_path, size)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = (bbox[2] - bbox[0], bbox[3] - bbox[1])
    x = (width - tw) // 2 - bbox[0]
    y = (height - th) // 2 - bbox[1]
    if augment:
        x += rng.randint(-pad_x // 2, pad_x // 2)
        y += rng.randint(-pad_y, pad_y)
    gray = rng.randint(0, 40) if augment else 0
    draw.text((x, y), text, font=font, fill=(gray, gray, gray))
    return canvas


def render_batch(texts: Sequence[str], rng: random.Random | None = None, **kwargs) -> list[Image.Image]:
    rng = rng or random.Random()
    return [render_text(t, rng, **kwargs) for t in texts]


def image_to_array(img: Image.Image) -> np.ndarray:
    return np.asarray(img.convert('RGB'), dtype=np.uint8)


if __name__ == '__main__':
    import sys

    rng = random.Random(0)
    out = Image.new('RGB', (config.IMG_W, config.IMG_H * 8 + 7), (200, 200, 200))
    for i in range(8):
        t = random_text(rng)
        im = render_text(t, rng)
        out.paste(im, (0, i * (config.IMG_H + 1)))
        print(f'[{i}] {t!r}')
    path = sys.argv[1] if len(sys.argv) > 1 else '/tmp/render_test.png'
    out.save(path)
    print('saved', path)
