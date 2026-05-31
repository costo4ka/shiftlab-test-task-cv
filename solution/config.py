from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path

PARTICIPANT_FIRST_INITIAL = os.environ.get('PARTICIPANT_FIRST_INITIAL', 'a')
PARTICIPANT_SURNAME = os.environ.get('PARTICIPANT_SURNAME', 'tebaikina')
DATASET_SLUG = 'ocr_degradation_dataset'
DATASET_DIR_NAME = f'{PARTICIPANT_FIRST_INITIAL}_{PARTICIPANT_SURNAME}_{DATASET_SLUG}'
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / DATASET_DIR_NAME
DATA_DIR = PROJECT_ROOT / 'data'
MODELS_DIR = PROJECT_ROOT / 'models'
SAMPLES_DIR = MODELS_DIR / 'samples'
for _p in (DATA_DIR, MODELS_DIR, SAMPLES_DIR):
    _p.mkdir(parents=True, exist_ok=True)
IMG_H = 64
IMG_W = 256
IMG_CH = 3
ALPHABET_EN = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
ALPHABET_RU = 'АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя'
DIGITS = '0123456789'
PUNCT = ' .,!?-:;()'
FONT_CANDIDATES = ['/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
                   '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
                   '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf',
                   '/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf',
                   '/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',
                   '/usr/share/fonts/truetype/freefont/FreeSans.ttf',
                   '/usr/share/fonts/truetype/freefont/FreeSerif.ttf', 'C:/Windows/Fonts/arial.ttf',
                   'C:/Windows/Fonts/arialbd.ttf', 'C:/Windows/Fonts/times.ttf', 'C:/Windows/Fonts/segoeui.ttf',
                   'C:/Windows/Fonts/calibri.ttf', '/System/Library/Fonts/Supplemental/Arial.ttf',
                   '/Library/Fonts/Arial.ttf']
N_CLEAN = 8000
N_DEGRADED = 8000
N_TEST = 400


@dataclass
class TrainConfig:
    gen_filters: int = 64
    disc_filters: int = 64
    n_resblocks: int = 9
    norm: str = 'instance'
    batch_size: int = 4
    lr: float = 0.0002
    beta1: float = 0.5
    beta2: float = 0.999
    n_epochs: int = 15
    n_epochs_decay: int = 15
    amp: bool = True
    lambda_cycle: float = 10.0
    lambda_identity: float = 5.0
    lambda_content: float = 1.5
    gan_mode: str = 'lsgan'
    pool_size: int = 50
    num_workers: int = 8
    seed: int = 42
    sample_every: int = 200
    log_every: int = 50
    save_every_epoch: int = 5

    @property
    def total_epochs(self) -> int:
        return self.n_epochs + self.n_epochs_decay


@dataclass
class SmokeConfig(TrainConfig):
    batch_size: int = 2
    n_resblocks: int = 2
    n_epochs: int = 1
    n_epochs_decay: int = 1
    sample_every: int = 5
    log_every: int = 1


DEFAULT = TrainConfig()
