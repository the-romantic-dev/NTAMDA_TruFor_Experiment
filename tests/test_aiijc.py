"""Regression checks for the external Open Images benchmark."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


class AIIJCTests(unittest.TestCase):
    def test_manifest_freezes_only_well_formed_binary_openimages_pairs(self):
        from aiijc import prepare_aiijc

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            stage = root / "data/train_stage1/stage1"
            stage.mkdir(parents=True)
            mask = np.zeros((64, 64), np.uint8)
            mask[16:48, 16:48] = 255
            rows = []
            for n, source, tag, ground_truth in (
                (1, "openimages", "0000000000000001", mask),
                (2, "coco", "0000000000000002", mask),
                (3, "openimages", "0000000000000003", mask // 2),
                (4, "openimages", "0000000000000004", mask[:32]),
                (5, "openimages", "9", mask),
                (6, "openimages", "0000000000000006", mask * 0),
            ):
                image_name = f"stage1/aaaa_{source}_{tag}_brushnet_edit.png"
                original_name = f"stage1/src_{n:016x}.png"
                mask_name = f"stage1/mask{n}.png"
                Image.fromarray(mask).save(stage.parent / image_name)
                Image.fromarray(mask).save(stage.parent / original_name)
                Image.fromarray(ground_truth).save(stage.parent / mask_name)
                rows.append([original_name, image_name, mask_name])
            with (stage / "train.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["orgl_img_path", "chng_img_path", "gt_path"])
                writer.writerows(rows)

            path = root / "manifest.json"
            manifest = prepare_aiijc(root, path)
            self.assertEqual(manifest["count"], 1)
            self.assertEqual(manifest["method_counts"], {"brushnet": 1})
            self.assertEqual(manifest["exclusions"], {
                "nonbinary_mask": 1, "size_mismatch": 1, "unverified_source_id": 1, "one_class_mask": 1,
            })
            self.assertEqual(manifest["rows"][0]["id"], "0000000000000001")
            first = path.read_bytes()
            prepare_aiijc(root, path)
            self.assertEqual(path.read_bytes(), first)

    def test_group_means_use_each_metrics_own_denominator(self):
        from aiijc import summarize

        rows = [{"f1_best": .8, "f1_fixed": .7}, {"f1_best": .6, "f1_fixed": None}]
        summary = summarize("Open Images", rows)
        self.assertEqual(summary["n_requested"], 2)
        self.assertEqual(summary["n_f1_best"], 2)
        self.assertEqual(summary["n_f1_fixed"], 1)
        self.assertAlmostEqual(summary["f1_best"], .7)
        self.assertEqual(summary["f1_fixed"], .7)

    def test_report_compares_complete_compatible_runs(self):
        from aiijc import DATASET, make_report
        from experiment import source_hashes, write_json
        from fetch_assets import ROOT, digest

        with tempfile.TemporaryDirectory() as temporary:
            baseline = Path(temporary) / "baseline"
            output = Path(temporary) / "aiijc"
            manifest = output / "manifest.json"
            write_json(manifest, {"dataset": DATASET, "count": 1, "method_counts": {"brushnet": 1}, "exclusions": {},
                                  "table_sha256": "table",
                                  "rows": [{"id": "sample", "method": "brushnet",
                                            "image_sha256": "image", "mask_sha256": "mask"}]})
            shared = {"checkpoint_sha256": "checkpoint", "upstream_commit": "commit",
                      "upstream_files": source_hashes(), "runner_sha256": "runner", "protocol": "native", "seed": 42,
                      "gpu": "CPU", "torch": "test"}
            write_json(output / "metadata.json", {**shared, "dataset": DATASET, "ids": ["sample"],
                                                "manifest_sha256": digest(manifest)})
            ids = [str(i) for i in range(512)]
            baseline_manifest = baseline / "manifest.json"
            write_json(baseline_manifest, {"dataset": "CocoGlide", "count": 512, "rows": [{"id": i} for i in ids]})
            baseline_metadata = {**shared, "dataset": "CocoGlide", "ids": ids,
                                 "manifest_sha256": digest(baseline_manifest)}
            write_json(baseline / "metadata.json", baseline_metadata)
            for path, count in ((output, 1), (baseline, 512)):
                write_json(path / "run_status.json", {"complete": True, "requested": count, "failures": 0})
            write_json(baseline / "metrics/evaluation_provenance.json",
                       {"evaluator_sha256": digest(ROOT / "scripts/experiment.py"),
                        "official_metrics_sha256": digest(ROOT / "third_party/TruFor/TruFor_train_test/metrics.py")})
            with (baseline / "metrics/per_image.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["id", "status", "condition", "f1_best", "f1_fixed"])
                writer.writerows((i, "ok", "clean", .8, .7 if i != "0" else None) for i in ids)
            raw = output / "raw/clean"
            raw.mkdir(parents=True)
            gt = np.zeros((64, 64), bool)
            gt[16:48, 16:48] = True
            np.savez(raw / "sample.npz", map=gt.astype(float), gt=gt, image_sha256="image", mask_sha256="mask")
            make_report(output, baseline)
            with (output / "metrics/dataset_comparison.csv").open(newline="", encoding="utf-8") as stream:
                coco, aiijc, method = list(csv.DictReader(stream))
            self.assertEqual(coco["n_f1_fixed"], "511")
            self.assertEqual(method["group"], "brushnet")
            self.assertAlmostEqual(float(aiijc["delta_f1_best"]), .2)
            self.assertAlmostEqual(float(aiijc["delta_f1_fixed"]), .3)

            write_json(baseline / "metadata.json", {**baseline_metadata, "checkpoint_sha256": "different"})
            with self.assertRaisesRegex(ValueError, "checkpoint_sha256"):
                make_report(output, baseline)


if __name__ == "__main__":
    unittest.main()
