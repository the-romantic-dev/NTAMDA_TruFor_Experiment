# TruFor Experiment Reproduction

One command runs TruFor on two datasets. First, it evaluates 512 manipulated images from CocoGlide and compares the scores with the TruFor entry in Table 1 of the [CVPR 2023 paper](https://openaccess.thecvf.com/content/CVPR2023/html/Guillaro_TruFor_Leveraging_All-Round_Clues_for_Trustworthy_Image_Forgery_Detection_and_CVPR_2023_paper.html). It then evaluates 1,899 images from AIIJC 2026 / Open Images and compares their scores with the reproduced CocoGlide scores.

## 1. Install dependencies

You need Git, Python 3.12, and an NVIDIA GPU with a driver that supports CUDA 12.1. The runs generate about 16 GB of output. Allow additional space for the downloaded assets and their extracted contents. Run these commands from the repository root.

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

## 2. Download TruFor, the weights, and CocoGlide

```text
git clone https://github.com/grip-unina/TruFor.git third_party/TruFor
git -C third_party/TruFor checkout ae54475df6f41a491d7615100feb19263dec13f7
```

Use the following command to download and extract the official TruFor weights and the CocoGlide dataset into the project directories.

- Windows — `.\.venv\Scripts\python.exe scripts/fetch_assets.py weights data`
- Linux — `python scripts/fetch_assets.py weights data`

If you already have the official `TruFor_weights.zip` and `CocoGlide.zip` archives, place them in `downloads/` and run the same command.

## 3. Prepare the AIIJC 2026 dataset

Download `img_mask.zip` and `train.csv` from the [AIIJC2026 folder on Yandex Disk](https://disk.yandex.ru/d/F5WkLdXEW30aOA). These files come from the main stage of the Digital Detective task in [AI Challenge 2026](https://aiijc.com/). The archive is about 30 GB and contains the `img` and `mask` directories.

If you cannot access the folder, ask the repository author for both files. Verify your copy of `train.csv` using the SHA-256 checksum in the [saved AIIJC report](reports/aiijc/report.md).

Arrange the CSV and extracted directories as shown below. The `AIIJC2026` directory can be anywhere on your system.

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

## 4. Run both experiments

Pass the path to the `AIIJC2026` directory from the previous step.

- Windows — `.\.venv\Scripts\python.exe scripts/run_experiment.py 'D:\Datasets\AIIJC2026'`
- Linux — `python scripts/run_experiment.py /path/to/AIIJC2026`

## Expected results

| Dataset | Images | F1-best | F1@0.5 | Generated report |
| --- | ---: | ---: | ---: | --- |
| CocoGlide, published Table 1 | 512 | 0.720 | 0.523 | |
| CocoGlide, reproduced | 512 | 0.719951 | 0.522640 | `results/table1_baseline/report.md` |
| AIIJC 2026 / Open Images | 1,899 | 0.582394 | 0.491666 | `results/aiijc_openimages/report.md` |

Both runs use the official TruFor weights, native image resolutions, and the authors' metrics. The reported F1-best and F1@0.5 scores are means over images with valid scores for each metric. F1-best selects the threshold separately for each image. On CocoGlide, F1@0.5 is defined for 511 of the 512 images. The AIIJC report also breaks down the results by editing method.

Saved results are available in the [CocoGlide comparison table](reports/baseline/metrics/paper_comparison.csv) and the [AIIJC comparison table](reports/aiijc/dataset_comparison.csv).
