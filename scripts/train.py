import argparse
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from solution import config
from solution.train import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=config.DEFAULT.n_epochs)
    ap.add_argument('--decay', type=int, default=config.DEFAULT.n_epochs_decay)
    ap.add_argument('--batch', type=int, default=config.DEFAULT.batch_size)
    ap.add_argument('--resblocks', type=int, default=config.DEFAULT.n_resblocks)
    ap.add_argument('--content', type=float, default=config.DEFAULT.lambda_content,
                    help='вес content loss: больше значение лучше сохраняет буквы, но ослабляет шум')
    ap.add_argument('--workers', type=int, default=config.DEFAULT.num_workers,
                    help='число воркеров DataLoader (на Windows при проблемах ставьте 0)')
    ap.add_argument('--degraded-dir', type=str, default=str(config.DATASET_DIR / 'degraded_synth'),
                    help='папка домена B')
    ap.add_argument('--out-models', type=str, default=str(config.MODELS_DIR))
    ap.add_argument('--out-samples', type=str, default=str(config.SAMPLES_DIR))
    ap.add_argument('--no-amp', action='store_true')
    args = ap.parse_args()
    cfg = replace(config.DEFAULT, n_epochs=args.epochs, n_epochs_decay=args.decay, batch_size=args.batch,
                  n_resblocks=args.resblocks, num_workers=args.workers, amp=not args.no_amp,
                  lambda_content=args.content)
    clean_dir = config.DATASET_DIR / 'clean'
    degraded_dir = Path(args.degraded_dir)
    assert clean_dir.exists() and degraded_dir.exists(), 'Сначала подготовьте данные: uv run python scripts/prepare_data.py'
    train(clean_dir, degraded_dir, cfg=cfg, out_models=Path(args.out_models), out_samples=Path(args.out_samples))


if __name__ == '__main__':
    main()
