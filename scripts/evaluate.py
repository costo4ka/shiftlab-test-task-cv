import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from solution import config
from solution.evaluate import run_full_evaluation


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=str, default=str(config.MODELS_DIR / 'cyclegan_last.pt'))
    ap.add_argument('--n-test', type=int, default=config.N_TEST)
    ap.add_argument('--n-fid', type=int, default=1000)
    ap.add_argument('--degraded-dir', type=str, default=str(config.DATASET_DIR / 'degraded_synth'),
                    help='папка домена B для FID')
    ap.add_argument('--out-dir', type=str, default=str(config.MODELS_DIR),
                    help='куда сохранять metrics.json и eval_grid.png')
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args()
    run_full_evaluation(Path(args.ckpt), degraded_dir=Path(args.degraded_dir), n_test=args.n_test,
                        n_real_fid=args.n_fid, out_dir=Path(args.out_dir), gpu=not args.cpu)


if __name__ == '__main__':
    main()
