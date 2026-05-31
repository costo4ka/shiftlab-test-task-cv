from __future__ import annotations
import csv
import json
from pathlib import Path
import torch
from PIL import Image
from . import config, infer, metrics, ocr_eval
from .data import LabeledImageDataset, letterbox, pil_to_tensor
from .train import load_generator


def _load_clean(test_dir: Path, n: int):
    rows = []
    with open(test_dir / 'labels.tsv', encoding='utf-8') as f:
        for r in csv.reader(f, delimiter='\t'):
            if len(r) >= 2:
                rows.append((r[0], r[1]))
    rows = rows[:n]
    imgs, labels = ([], [])
    for name, label in rows:
        im = Image.open(test_dir / name).convert('RGB')
        imgs.append(letterbox(im, config.IMG_H, config.IMG_W, (255, 255, 255)))
        labels.append(label)
    return (imgs, labels)


def _load_domain_B(degraded_dir: Path, n: int) -> torch.Tensor:
    ds = LabeledImageDataset(degraded_dir, 'B')
    n = min(n, len(ds))
    return torch.stack([ds[i][0] for i in range(n)], dim=0)


def run_full_evaluation(ckpt_path: Path, test_dir: Path | None = None, degraded_dir: Path | None = None,
                        n_test: int = config.N_TEST, n_real_fid: int = 1000, gpu: bool = True,
                        out_dir: Path = config.MODELS_DIR) -> dict:
    device = 'cuda' if gpu and torch.cuda.is_available() else 'cpu'
    test_dir = test_dir or config.DATASET_DIR / 'test_clean'
    degraded_dir = degraded_dir or config.DATASET_DIR / 'degraded'
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'[eval] устройство: {device}')
    G = load_generator(ckpt_path, device=device, which='A2B')
    clean_imgs, labels = _load_clean(test_dir, n_test)
    print(f'[eval] тестовых картинок: {len(clean_imgs)}')
    dirty_imgs, x_in, y_out = infer.batch_degrade(G, clean_imgs, device=device)
    reader = ocr_eval.get_reader(gpu=device == 'cuda')
    print('[eval] OCR по чистым картинкам…')
    ocr_clean = ocr_eval.evaluate_ocr(clean_imgs, labels, reader=reader)
    print('[eval] OCR по сгенерированным (зашумлённым) картинкам…')
    ocr_dirty = ocr_eval.evaluate_ocr(dirty_imgs, labels, reader=reader)
    print('[eval] FID и SSIM/PSNR…')
    domain_B = _load_domain_B(degraded_dir, n_real_fid) if degraded_dir.exists() else None
    fid = metrics.compute_fid(y_out, domain_B, device=device) if domain_B is not None else None
    sp = metrics.compute_ssim_psnr(y_out, x_in, device=device)
    report = {'checkpoint': str(ckpt_path), 'n_test': len(clean_imgs),
              'ocr_clean_input': {k: ocr_clean[k] for k in ('cer', 'wer', 'accuracy', 'n')},
              'ocr_degraded_output': {k: ocr_dirty[k] for k in ('cer', 'wer', 'accuracy', 'n')},
              'fid_vs_degraded_domain': fid, 'ssim_out_vs_in': sp['ssim'], 'psnr_out_vs_in': sp['psnr'],
              'ocr_examples': ocr_dirty['examples']}
    (out_dir / 'metrics.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    grid = infer.demo_grid(G, [labels[i] for i in range(min(10, len(labels)))], out_path=out_dir / 'eval_grid.png',
                           device=device)
    print_report(report)
    return report


def print_report(r: dict) -> None:
    print('\n================ РЕЗУЛЬТАТЫ ОЦЕНКИ ================')
    print(f"Тестовых картинок: {r['n_test']}")
    c, d = (r['ocr_clean_input'], r['ocr_degraded_output'])
    print(f"{'':22}{'CER':>8}{'WER':>8}{'Acc':>8}")
    print(f"{'OCR на чистом входе':22}{c['cer']:>8.3f}{c['wer']:>8.3f}{c['accuracy']:>8.3f}")
    print(f"{'OCR на выходе (шум)':22}{d['cer']:>8.3f}{d['wer']:>8.3f}{d['accuracy']:>8.3f}")
    fid = r.get('fid_vs_degraded_domain')
    if fid is not None:
        print(f'FID (выход vs домен B): {fid:.2f}  (меньше — реалистичнее)')
    print(f"SSIM(выход, вход): {r['ssim_out_vs_in']:.3f}   PSNR: {r['psnr_out_vs_in']:.2f} dB")
    print('Примеры распознавания:')
    for e in r['ocr_examples'][:6]:
        print(f"   истина: {e['truth']!r:30} -> OCR: {e['recognized']!r}")
    print('==================================================\n')
