# Воспроизведение экспериментов TruFor

Один запуск считает метрики на двух наборах. Сначала TruFor обрабатывает 512 подделок из CocoGlide и сравнивает результат со строкой Table 1 статьи [TruFor, CVPR 2023](https://openaccess.thecvf.com/content/CVPR2023/html/Guillaro_TruFor_Leveraging_All-Round_Clues_for_Trustworthy_Image_Forgery_Detection_and_CVPR_2023_paper.html). Затем модель обрабатывает 1 899 изображений из AIIJC 2026 / Open Images и сравнивает их с только что полученным результатом CocoGlide.

## 1. Установите зависимости

Нужны Git, Python 3.12 и NVIDIA GPU с драйвером, поддерживающим CUDA 12.1. Результаты займут около 16 ГБ на диске. Выполняйте команды из корня репозитория.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

## 2. Скачайте TruFor, веса и CocoGlide

```text
git clone https://github.com/grip-unina/TruFor.git third_party/TruFor
git -C third_party/TruFor checkout ae54475df6f41a491d7615100feb19263dec13f7
```

Скачайте и распакуйте официальные веса и CocoGlide в папки проекта одной командой.

- Windows — `.\.venv\Scripts\python.exe scripts/fetch_assets.py weights data`
- Linux — `python scripts/fetch_assets.py weights data`

Если у вас уже есть официальные `TruFor_weights.zip` и `CocoGlide.zip`, положите их в `downloads/` и выполните ту же команду.

## 3. Подготовьте данные AIIJC 2026

В папке [AIIJC2026 на Яндекс Диске](https://disk.yandex.ru/d/F5WkLdXEW30aOA) лежат архив с папками `img` и `mask` и отдельный `train.csv`. Скачайте оба файла. Это материалы основного этапа задания «Цифровой детектив» конкурса [AI Challenge 2026](https://aiijc.com/).

Если папка недоступна, запросите оба файла у автора репозитория. Версию CSV можно сверить по SHA-256 в [сохранённом отчёте AIIJC](reports/aiijc/report.md).

Положите CSV и распакованные файлы в следующую структуру. Папка `AIIJC2026` может находиться в любом месте.

```text
AIIJC2026/
└── data/
    └── train_stage1/
        └── stage1/
            ├── train.csv
            └── train/
                ├── img/
                └── mask/
```

## 4. Запустите оба эксперимента

Передайте путь к папке `AIIJC2026` из предыдущего шага.

- Windows — `.\.venv\Scripts\python.exe scripts/run_experiment.py 'D:\Datasets\AIIJC2026'`
- Linux — `python scripts/run_experiment.py /path/to/AIIJC2026`

## Результаты для сверки

| Набор | Изображений | F1-best | F1@0.5 | Отчёт после запуска |
| --- | ---: | ---: | ---: | --- |
| CocoGlide, Table 1 статьи | 512 | 0.720 | 0.523 | |
| CocoGlide, воспроизведение | 512 | 0.719951 | 0.522640 | `results/table1_baseline/report.md` |
| AIIJC 2026 / Open Images | 1 899 | 0.582394 | 0.491666 | `results/aiijc_openimages/report.md` |

Используются официальные веса TruFor, исходное разрешение изображений и метрики авторов. F1-best и F1@0.5 усредняются по изображениям. Для F1-best порог подбирается для каждого изображения. На CocoGlide F1@0.5 определена для 511 из 512 изображений. Отчёт AIIJC также показывает разбивку по методам редактирования.

Сохранённые результаты доступны в [таблице CocoGlide](reports/baseline/metrics/paper_comparison.csv) и [таблице AIIJC](reports/aiijc/dataset_comparison.csv).
