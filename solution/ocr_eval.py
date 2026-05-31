from __future__ import annotations
import re
from functools import lru_cache
import jiwer
import numpy as np
from PIL import Image


@lru_cache(maxsize=2)
def get_reader(langs: tuple[str, ...] = ('ru', 'en'), gpu: bool = True):
    import easyocr
    return easyocr.Reader(list(langs), gpu=gpu, verbose=False)


def ocr_image(reader, img: Image.Image) -> str:
    arr = np.asarray(img.convert('RGB'))
    results = reader.readtext(arr, detail=1, paragraph=False)
    results.sort(key=lambda r: (round(r[0][0][1] / 10), r[0][0][0]))
    return ' '.join((r[1] for r in results)).strip()


def normalize(text: str) -> str:
    return re.sub('\\s+', ' ', text.lower()).strip()


def _safe_cer(refs: list[str], hyps: list[str]) -> float:
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    if not pairs:
        return float('nan')
    r, h = zip(*pairs)
    return float(jiwer.cer(list(r), list(h)))


def _safe_wer(refs: list[str], hyps: list[str]) -> float:
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    if not pairs:
        return float('nan')
    r, h = zip(*pairs)
    return float(jiwer.wer(list(r), list(h)))


def evaluate_ocr(images: list[Image.Image], labels: list[str], reader=None, gpu: bool = True,
                 n_examples: int = 8) -> dict:
    reader = reader or get_reader(gpu=gpu)
    refs, hyps = ([], [])
    examples = []
    for img, label in zip(images, labels):
        rec = ocr_image(reader, img)
        r, h = (normalize(label), normalize(rec))
        refs.append(r)
        hyps.append(h)
        if len(examples) < n_examples:
            examples.append({'truth': label, 'recognized': rec})
    acc = float(np.mean([r == h for r, h in zip(refs, hyps)])) if refs else float('nan')
    return {'n': len(refs), 'cer': _safe_cer(refs, hyps), 'wer': _safe_wer(refs, hyps), 'accuracy': acc,
            'examples': examples}
