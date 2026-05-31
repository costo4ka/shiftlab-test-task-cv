import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from solution import config, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-clean', type=int, default=config.N_CLEAN)
    ap.add_argument('--n-degraded', type=int, default=config.N_DEGRADED,
                    help='сколько процедурно зашумлённых картинок создать')
    ap.add_argument('--n-test', type=int, default=config.N_TEST)
    ap.add_argument('--synthetic', action='store_true',
                    help='устаревший флаг: домен B теперь всегда генерируется локально')
    args = ap.parse_args()
    print(f'DATASET_DIR = {config.DATASET_DIR}')
    data.build_clean_domain(args.n_clean)
    data.build_test_domain(args.n_test)
    data.build_degraded_domain(n=args.n_degraded)
    print('Готово.')


if __name__ == '__main__':
    main()
