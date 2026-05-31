# Тестовое задание ShiftLab 2024 - Computer Vision

**Автор:** Арина Тебайкина

## Задача

Обучить генеративную сеть, которая создаёт изображения текста на русском и английском с шумом,
линиями, фоном и артефактами так, чтобы текст по-прежнему распознавался OCR-моделью.

Поддерживаются два режима:

* **text2image** - на вход подаётся строка текста;
* **img2img** - на вход подаётся готовое чистое изображение текста.

## Идея решения

Задача решается как **image-to-image translation**:

| Домен | Что это | Откуда берём |
|---|---|---|
| **A - clean** | чистый чёрный текст на белом фоне | рендерим сами через PIL (`solution/text_render.py`) |
| **B - degraded** | похожие строки с шумом, линиями, фоном, JPEG-артефактами | генерируем локально через OpenCV (`solution/degrade.py`) |

Обучается **CycleGAN**:

```text
G_A2B: clean    -> degraded   # основной результат задания
G_B2A: degraded -> clean      # нужен для cycle-consistency
D_A: отличает настоящий clean от fake clean
D_B: отличает настоящий degraded от fake degraded
```

Дискриминаторы нужны только во время обучения. Они играют роль обучаемого критика:
`D_B` заставляет `G_A2B` делать выход похожим на целевой зашумлённый домен, а не просто
оставлять вход почти без изменений.

## Метрики

Главная проверка - OCR на выходе генератора:

* **CER** - доля ошибок по символам, самая полезная метрика для этой задачи;
* **WER** - доля ошибок по словам;
* **accuracy** - точное совпадение всей строки, очень строгая метрика;
* **FID** - похожесть на целевой degraded-домен;
* **SSIM / PSNR** - насколько выход отличается от чистого входа.

Если `D_B` в конце обучения немного растёт, это не обязательно ошибка. GAN обучается как игра:
генератор меняется, и дискриминатор может снова становиться увереннее на части примеров. Для этой
задачи главный критерий - не монотонное падение `D_B`, а OCR-метрики на сгенерированных картинках.

## Структура проекта

```text
solution/
  config.py       # гиперпараметры, пути, размеры изображений
  text_render.py  # text2image: рендер чистых RU/EN строк
  degrade.py      # локальные OpenCV-искажения для домена B
  data.py         # подготовка датасетов и PyTorch Dataset
  models.py       # CycleGAN: ResNet-генератор + PatchGAN-дискриминатор
  losses.py       # GAN loss и ImagePool
  train.py        # цикл обучения
  infer.py        # text2image/img2img инференс
  ocr_eval.py     # OCR-валидация через EasyOCR
  metrics.py      # FID, SSIM, PSNR
  evaluate.py     # сквозная оценка -> models/metrics.json
scripts/
  prepare_data.py # генерация clean/degraded/test наборов
  train.py        # обучение
  evaluate.py     # оценка
models/
  cyclegan_last.pt
  metrics.json
  eval_grid.png
```

## Установка

Нужны `uv`, Python ставить отдельно не обязательно.

```bash
uv sync
```

GPU NVIDIA желателен для обучения и OCR-оценки. CUDA-toolkit отдельно ставить не нужно: CUDA-рантайм
приходит вместе с PyTorch wheel.

Проверка GPU:

```bash
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Запуск

Подготовить данные:

```bash
uv run python scripts/prepare_data.py
```

Обучить модель:

```bash
uv run python scripts/train.py
```

Оценить модель:

```bash
uv run python scripts/evaluate.py
```

Быстро проверить весь пайплайн на маленьких данных:

```bash
uv run python scripts/smoke_test.py
```

При нехватке VRAM:

```bash
uv run python scripts/train.py --batch 2 --workers 0
```
 
Значение задаётся в `solution/config.py` или через переменные окружения:

```bash
export PARTICIPANT_FIRST_INITIAL=a
export PARTICIPANT_SURNAME=tebaikina
```
