"""Evaluate one (model, dataset) combination.

Loads a Cityscapes-pretrained MMSegmentation checkpoint, runs inference
over a dataset's validation split in the 19-class Cityscapes ``trainId``
space, and writes:

* ``results/raw/<model>_<dataset>.json``    — metrics summary + provenance
* ``results/raw/<model>_<dataset>_confusion.npy`` — full confusion matrix

For ACDC, per-condition (fog / night / rain / snow) sub-summaries are
included automatically when conditions can be inferred from paths.

Example
-------
python -m avseg.cli.evaluate \\
    --config configs/experiment.yaml \\
    --model segformer \\
    --dataset acdc
"""

from __future__ import annotations

import sys
import json
import yaml
import logging
import argparse
import platform
import numpy as np
from tqdm import tqdm
from typing import Any
from pathlib import Path
from datetime import datetime, timezone

from avseg.metrics import SegmentationMetrics
from avseg import __version__ as avseg_version
from avseg.io import load_mask, resize_pred_to_target
from avseg.inference import init_segmentation_model, predict_mask
from avseg.datasets import infer_acdc_condition, pair_images_and_labels
from avseg.labels import CITYSCAPES_CLASSES, IGNORE_INDEX, NUM_CLASSES

log = logging.getLogger("avseg.evaluate")

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--config", required=True, type=Path, help="YAML experiment config.")
    parser.add_argument("--model", required=True, help="Model key from configs.models.")
    parser.add_argument("--dataset", required=True, help="Dataset key from configs.datasets.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory (defaults to config.output_dir).")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on the number of images (useful for smoke tests).")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()

def _provenance(args: argparse.Namespace, num_images: int) -> dict[str, Any]:
    """Capture the metadata needed to make a result row reproducible."""
    return {
        "avseg_version": avseg_version,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_path": str(args.config),
        "model": args.model,
        "dataset": args.dataset,
        "num_images": num_images}

def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if args.model not in cfg["models"]:
        raise SystemExit(f"Unknown model '{args.model}'. Available: {sorted(cfg['models'])}")
    if args.dataset not in cfg["datasets"]:
        raise SystemExit(
            f"Unknown dataset '{args.dataset}'. Available: {sorted(cfg['datasets'])}")

    model_cfg = cfg["models"][args.model]
    data_cfg = cfg["datasets"][args.dataset]
    out_dir = Path(args.output_dir or cfg.get("output_dir", "results/raw"))
    out_dir.mkdir(parents=True, exist_ok=True)

    log.info("Pairing images and labels for %s ...", args.dataset)
    pairs = pair_images_and_labels(data_cfg["image_glob"], data_cfg["label_glob"])
    if args.limit is not None:
        pairs = pairs[: args.limit]
        log.warning("Limiting to %d images (smoke test mode).", len(pairs))
    log.info("Found %d image/label pairs.", len(pairs))

    log.info("Loading model %s on %s ...", args.model, model_cfg.get("device", "cuda:0"))
    model = init_segmentation_model(
        config=model_cfg["config"],
        checkpoint=model_cfg["checkpoint"],
        device=model_cfg.get("device", "cuda:0"))

    overall = SegmentationMetrics(num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX)
    by_condition: dict[str, SegmentationMetrics] = {}
    image_occurrence = np.zeros(NUM_CLASSES, dtype=np.int64)

    is_acdc = args.dataset == "acdc"
    remap_bdd = bool(data_cfg.get("remap_bdd", False))

    for pair in tqdm(pairs, desc=f"{args.model}/{args.dataset}", unit="img"):
        target = load_mask(pair.label, remap_bdd=remap_bdd)
        pred = resize_pred_to_target(predict_mask(model, pair.image), target.shape)
        overall.update(pred, target)

        present = np.unique(target[target != IGNORE_INDEX])
        for c in present:
            ci = int(c)
            if 0 <= ci < NUM_CLASSES:
                image_occurrence[ci] += 1

        if is_acdc:
            condition = infer_acdc_condition(pair.image)
            if condition is not None:
                by_condition.setdefault(
                    condition, SegmentationMetrics(NUM_CLASSES, IGNORE_INDEX)
                ).update(pred, target)

    summary = overall.compute(CITYSCAPES_CLASSES).to_json_dict()
    summary["image_occurrence"] = {
        name: float(image_occurrence[i] / max(1, len(pairs)))
        for i, name in enumerate(CITYSCAPES_CLASSES)}
    summary["provenance"] = _provenance(args, num_images=len(pairs))
    summary["model"] = args.model
    summary["dataset"] = args.dataset

    if by_condition:
        summary["conditions"] = {
            cond: metric.compute(CITYSCAPES_CLASSES).to_json_dict()
            for cond, metric in sorted(by_condition.items())}

    prefix = f"{args.model}_{args.dataset}"
    confusion_path = out_dir / f"{prefix}_confusion.npy"
    json_path = out_dir / f"{prefix}.json"
    np.save(confusion_path, overall.confusion)
    with json_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, sort_keys=True)

    log.info("Wrote %s and %s", json_path, confusion_path)
    print(json.dumps({"model": args.model,
        "dataset": args.dataset,
        "mIoU": summary["mIoU"],
        "fwIoU": summary["fwIoU"],
        "pixel_accuracy": summary["pixel_accuracy"],
        "num_images": len(pairs)}, indent=2))

if __name__ == "__main__":
    main()
