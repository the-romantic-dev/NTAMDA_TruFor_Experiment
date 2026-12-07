"""Prepare and report the AIIJC 2026 Open Images evaluation with TruFor."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import re

import numpy as np
from PIL import Image

from experiment import measure, read_json, source_hashes, write_csv, write_json
from fetch_assets import ROOT, digest


DATASET = "AIIJC 2026 / Open Images"
OPEN_IMAGES = re.compile(r"^[a-f0-9]+_openimages_([a-f0-9]{16})_([a-z0-9]+)_", re.IGNORECASE)
EXPECTED_METHOD_COUNTS = {"brushnet": 105, "inpaintanything": 788, "powerpaint": 102, "removeanything": 904}
F1_METRICS = ("f1_best", "f1_fixed")


def prepare_aiijc(root, output, expected_methods=None):
    data = Path(root).resolve() / "data/train_stage1"
    table = data / "stage1/train.csv"
    selected, exclusions = [], Counter()
    with table.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            image_name = Path(row["chng_img_path"]).name.lower()
            if "_openimages_" not in image_name:
                continue
            match = OPEN_IMAGES.match(image_name)
            if not match or not Path(row["orgl_img_path"]).stem.lower().endswith(match[1]):
                exclusions["unverified_source_id"] += 1
                continue
            source_id, method = match.groups()
            image, mask = [(data / row[key]).resolve() for key in ("chng_img_path", "gt_path")]
            if not image.is_relative_to(data) or not mask.is_relative_to(data):
                raise ValueError(f"AIIJC path escapes the dataset directory: {image_name}")
            with Image.open(image) as rgb, Image.open(mask) as ground_truth:
                width, height = rgb.size
                if ground_truth.size != rgb.size:
                    exclusions["size_mismatch"] += 1
                    continue
                gt = np.asarray(ground_truth.convert("L"))
            values = set(np.unique(gt))
            if not values.issubset({0, 255}):
                exclusions["nonbinary_mask"] += 1
                continue
            if values != {0, 255}:
                exclusions["one_class_mask"] += 1
                continue
            selected.append({"id": source_id, "method": method, "source": row["orgl_img_path"],
                             "image": row["chng_img_path"], "mask": row["gt_path"],
                             "image_sha256": digest(image), "mask_sha256": digest(mask),
                             "height": height, "width": width, "forged_pixels": int(np.count_nonzero(gt))})
    if not selected or len({row["id"] for row in selected}) != len(selected):
        raise ValueError("The AIIJC selection must contain one pair per distinct Open Images source")
    methods = dict(sorted(Counter(row["method"] for row in selected).items()))
    if expected_methods is not None and methods != expected_methods:
        raise ValueError(f"AIIJC selection changed: expected {expected_methods}, found {methods}")
    manifest = {"dataset": DATASET, "version": "train_stage1", "data_root": str(data),
                "table_sha256": digest(table), "count": len(selected), "method_counts": methods,
                "exclusions": dict(sorted(exclusions.items())),
                "mask_policy": "white 255=forged; black 0=pristine; binary masks at native resolution",
                "rows": sorted(selected, key=lambda row: row["id"])}
    write_json(output, manifest)
    return manifest


def summarize(group, rows):
    summary = {"group": group, "n_requested": len(rows)}
    for metric in F1_METRICS:
        values = [row[metric] for row in rows if row[metric] is not None]
        summary[metric] = float(np.mean(values)) if values else None
        summary["n_" + metric] = len(values)
    return summary


def completed_run(path, dataset, expected):
    manifest_path = path / "manifest.json"
    manifest = read_json(manifest_path)
    metadata = read_json(path / "metadata.json")
    status = read_json(path / "run_status.json")
    ids = [row["id"] for row in manifest["rows"]]
    if (manifest["dataset"] != dataset or metadata["dataset"] != dataset
            or manifest["count"] != expected or len(set(ids)) != expected or len(ids) != expected
            or status["requested"] != expected
            or not status["complete"] or status["failures"]):
        raise ValueError(f"Expected a complete {dataset} run on {expected} images at {path}")
    if ids != metadata["ids"] or digest(manifest_path) != metadata["manifest_sha256"]:
        raise ValueError(f"{dataset} inference does not match the saved selection")
    return metadata


def cocoglide_reference(cocoglide, metadata):
    metrics_path = cocoglide / "metrics/per_image.csv"
    provenance = read_json(cocoglide / "metrics/evaluation_provenance.json")
    if (provenance["evaluator_sha256"] != digest(ROOT / "scripts/experiment.py")
            or provenance["official_metrics_sha256"] != digest(ROOT / "third_party/TruFor/TruFor_train_test/metrics.py")):
        raise ValueError("Re-evaluate CocoGlide with the current metric code before comparing")
    with metrics_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if ([row["id"] for row in rows] != metadata["ids"]
            or any(row["status"] != "ok" or row["condition"] != "clean" for row in rows)):
        raise ValueError("CocoGlide metrics must cover the complete baseline run")
    values = [{key: float(row[key]) if row[key] else None for key in F1_METRICS} for row in rows]
    return summarize("CocoGlide", values)


def make_report(output, cocoglide):
    output, cocoglide = Path(output), Path(cocoglide)
    manifest_path = output / "manifest.json"
    manifest = read_json(manifest_path)
    metadata = completed_run(output, DATASET, manifest["count"])
    baseline = completed_run(cocoglide, "CocoGlide", 512)
    for key in ("checkpoint_sha256", "upstream_commit", "upstream_files", "runner_sha256", "protocol", "seed"):
        if metadata[key] != baseline[key]:
            raise ValueError(f"AIIJC and CocoGlide differ in {key}")
    if metadata["upstream_files"] != source_hashes():
        raise ValueError("Upstream metric code differs from inference provenance")
    reference = cocoglide_reference(cocoglide, baseline)
    baseline_metrics_hash = digest(cocoglide / "metrics/per_image.csv")

    rows = []
    methods = {method: [] for method in manifest["method_counts"]}
    for index, sample in enumerate(manifest["rows"], 1):
        path = output / "raw/clean" / (sample["id"] + ".npz")
        with np.load(path, allow_pickle=False) as prediction:
            for key in ("image_sha256", "mask_sha256"):
                if str(prediction[key]) != sample[key]:
                    raise ValueError(f"Saved prediction does not match the manifest: {path}")
            metrics = measure(prediction["map"], prediction["gt"])
        row = {"id": sample["id"], "method": sample["method"], **metrics}
        rows.append(row)
        methods[sample["method"]].append(row)
        if index % 100 == 0:
            print(f"Evaluated {index}/{manifest['count']}", flush=True)
    group_counts = {method: len(items) for method, items in methods.items()}
    if group_counts != manifest["method_counts"]:
        raise ValueError("Per-method counts do not match the saved selection")

    external = summarize(DATASET, rows)
    groups = [summarize(method, items) for method, items in methods.items()]
    comparisons = [reference, external, *groups]
    for comparison in comparisons:
        for metric in F1_METRICS:
            value, baseline_value = comparison[metric], reference[metric]
            comparison["delta_" + metric] = (
                value - baseline_value if value is not None and baseline_value is not None else None
            )
    write_csv(output / "metrics/per_image.csv", rows)
    write_csv(output / "metrics/dataset_comparison.csv", comparisons)
    write_json(output / "metrics/undefined_f1.json",
               [row for row in rows if any(row[metric] is None for metric in F1_METRICS)])
    write_json(output / "metrics/evaluation_provenance.json",
               {"reporter_sha256": digest(__file__), "evaluator_sha256": digest(ROOT / "scripts/experiment.py"),
                "official_metrics_sha256": digest(ROOT / "third_party/TruFor/TruFor_train_test/metrics.py"),
                "cocoglide_metrics_sha256": baseline_metrics_hash,
                "aiijc_manifest_sha256": digest(manifest_path)})

    exclusions = ", ".join(f"{key} = {count}" for key, count in manifest["exclusions"].items())
    no_forged_pixels = sum(row["miss_rate"] is None for row in rows)
    no_pristine_pixels = sum(row["false_positive_rate"] is None for row in rows)
    lines = ["# TruFor on AIIJC 2026 / Open Images", "",
             f"The selection contains {manifest['count']} modified images from distinct Open Images sources.",
             f"Selection exclusions: {exclusions}. Verified binary masks were evaluated at native resolution.",
             "", "| Dataset or edit method | Images | F1 best (n) | F1 @ 0.5 (n) | Δ best | Δ @ 0.5 |",
             "|---|---:|---:|---:|---:|---:|"]
    for comparison in comparisons:
        scores = [f"{comparison[key]:.6f} ({comparison['n_' + key]})"
                  if comparison[key] is not None else "undefined (0)" for key in F1_METRICS]
        deltas = [f"{comparison['delta_' + key]:+.6f}"
                  if comparison["delta_" + key] is not None else "undefined" for key in F1_METRICS]
        lines.append("| " + " | ".join([comparison["group"], str(comparison["n_requested"]), *scores, *deltas]) + " |")
    lines.extend(["", "Δ is the score minus the locally reproduced CocoGlide score. Each metric averages its",
                  "finite per-image values. The author evaluator excludes the mask boundary, chooses the",
                  "better orientation using ground truth, and selects the best threshold per image for F1 best.",
                  f"After boundary filtering, {no_forged_pixels} masks had no retained forged pixels and",
                  f"{no_pristine_pixels} had no retained pristine pixels. Finite author scores are kept for these masks.",
                  "", "Edit methods, input sizes, image encoding and mask distributions differ across datasets.",
                  "Method rows describe the selected subset and do not isolate the causal effect of the editing method.",
                  "Only aligned binary masks are included. The selection can therefore favor particular edit settings.",
                  "", f"Inference environment: {metadata['gpu']}, PyTorch {metadata['torch']}, seed {metadata['seed']}.",
                  f"Checkpoint SHA-256: `{metadata['checkpoint_sha256']}`.",
                  f"AIIJC source CSV SHA-256: `{manifest['table_sha256']}`.",
                  f"AIIJC run manifest SHA-256: `{digest(manifest_path)}`.",
                  f"CocoGlide per-image metrics SHA-256: `{baseline_metrics_hash}`.", ""])
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(output / "report.md", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--root", type=Path, required=True)
    prepare.add_argument("--manifest", type=Path, required=True)
    report = commands.add_parser("report")
    report.add_argument("--output", type=Path, required=True)
    report.add_argument("--cocoglide", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        manifest = prepare_aiijc(args.root, args.manifest, EXPECTED_METHOD_COUNTS)
        print(f"Frozen {manifest['count']} AIIJC pairs: {args.manifest}", flush=True)
    else:
        make_report(args.output, args.cocoglide)


if __name__ == "__main__":
    main()
