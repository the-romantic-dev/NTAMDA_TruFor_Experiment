"""Reproduce the CocoGlide and AIIJC Open Images results with TruFor."""

import argparse
from pathlib import Path

from aiijc import EXPECTED_METHOD_COUNTS, make_report, prepare_aiijc
from experiment import prepare, run
from fetch_assets import ROOT
from make_figures import make_figures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aiijc_root", type=Path, help="directory containing data/train_stage1")
    args = parser.parse_args()
    table = args.aiijc_root / "data/train_stage1/stage1/train.csv"
    if not table.is_file():
        parser.error(f"AIIJC train.csv not found at {table}. See README.md for the dataset layout.")

    data = ROOT / "data"
    checkpoint = ROOT / "weights/weights/trufor.pth.tar"
    coco_manifest = data / "manifest.json"
    aiijc_manifest = data / "aiijc_openimages_manifest.json"
    coco_output = ROOT / "results/table1_baseline"
    aiijc_output = ROOT / "results/aiijc_openimages"

    print("Preparing both datasets", flush=True)
    prepare(data, coco_manifest)
    prepare_aiijc(args.aiijc_root, aiijc_manifest, EXPECTED_METHOD_COUNTS)

    print("Running CocoGlide (512 images)", flush=True)
    run(coco_manifest, coco_output, checkpoint)
    make_figures(coco_output)

    print("Running AIIJC Open Images (1899 images)", flush=True)
    run(aiijc_manifest, aiijc_output, checkpoint)
    make_report(aiijc_output, coco_output)
    print(f"CocoGlide report: {coco_output / 'report.md'}")


if __name__ == "__main__":
    main()
