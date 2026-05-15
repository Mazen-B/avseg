"""Aggregate per-experiment JSON results into report-ready tables and figures.

Inputs
------
``--results <dir>``  contains ``raw/<model>_<dataset>.json`` files written by
:mod:`avseg.cli.evaluate`.

Outputs
-------
``<out>/tables/`` — CSV and LaTeX tables.
``<out>/figures/`` — PNG figures suitable for inclusion in the essay.

Example
-------
.. code-block:: bash

    python -m avseg.cli.report --results results --out results
"""

from __future__ import annotations

import json
import logging
import argparse
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from avseg.labels import CITYSCAPES_CLASSES, SAFETY_CLASSES

log = logging.getLogger("avseg.report")

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()

def _load_summaries(raw_dir: Path) -> list[dict]:
    summaries = []
    for path in sorted(raw_dir.glob("*.json")):
        with path.open("r", encoding="utf-8") as fh:
            summaries.append(json.load(fh))
    if not summaries:
        raise FileNotFoundError(f"No JSON summaries found in {raw_dir}")
    return summaries

def _overall_table(summaries: list[dict]) -> pd.DataFrame:
    rows = [{"model": s["model"],
        "dataset": s["dataset"],
        "mIoU": s["mIoU"],
        "fwIoU": s.get("fwIoU"),
        "pixel_accuracy": s.get("pixel_accuracy"),
        "num_images": s.get("provenance", {}).get("num_images")}
        for s in summaries]
    return pd.DataFrame(rows).sort_values(["model", "dataset"]).reset_index(drop=True)

def _per_class_table(summaries: list[dict]) -> pd.DataFrame:
    rows = []
    for s in summaries:
        for cls in CITYSCAPES_CLASSES:
            rows.append({"model": s["model"],
                "dataset": s["dataset"],
                "class": cls,
                "IoU": s["per_class_iou"].get(cls)})
    return pd.DataFrame(rows)

def _conditions_table(summaries: list[dict]) -> pd.DataFrame:
    rows = []
    for s in summaries:
        for cond, cond_s in s.get("conditions", {}).items():
            rows.append(
                {"model": s["model"], "condition": cond, "mIoU": cond_s["mIoU"]})
    return pd.DataFrame(rows)

def _drop_table(overall: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model, group in overall.groupby("model"):
        if not (group["dataset"] == "cityscapes").any():
            continue
        base = float(group.loc[group["dataset"] == "cityscapes", "mIoU"].iloc[0])
        for _, row in group.iterrows():
            if row["dataset"] != "cityscapes":
                rows.append({"model": model,
                    "target_dataset": row["dataset"],
                    "absolute_drop_pp": 100.0 * (base - row["mIoU"]),
                    "relative_drop_pct": 100.0 * (1.0 - row["mIoU"] / base) if base > 0 else None})
    return pd.DataFrame(rows)

def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    raw_dir = args.results / "raw"
    table_dir = args.out / "tables"
    fig_dir = args.out / "figures"
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    summaries = _load_summaries(raw_dir)
    log.info("Loaded %d summaries from %s", len(summaries), raw_dir)

    # 1. Overall mIoU + fwIoU + pixel accuracy
    overall = _overall_table(summaries)
    overall.to_csv(table_dir / "overall.csv", index=False)
    overall_tex = overall.copy()
    for col in ("mIoU", "fwIoU", "pixel_accuracy"):
        if col in overall_tex.columns:
            overall_tex[col] = overall_tex[col].map(
                lambda x: "--" if pd.isna(x) else f"{100 * x:.1f}")
    overall_tex.to_latex(
        table_dir / "overall.tex",
        index=False,
        escape=False,
        caption="Cross-dataset segmentation performance (\\%).",
        label="tab:overall")

    # 2. Per-class IoU (long form CSV) + safety-class pivot
    per_class = _per_class_table(summaries)
    per_class.to_csv(table_dir / "per_class_iou.csv", index=False)
    safety = per_class[per_class["class"].isin(SAFETY_CLASSES)]
    safety_pivot = safety.pivot_table(
        index=["dataset", "model"], columns="class", values="IoU")
    safety_pivot.to_csv(table_dir / "safety_class_iou.csv")
    (safety_pivot * 100).round(1).to_latex(
        table_dir / "safety_class_iou.tex",
        caption="Safety-relevant per-class IoU (\\%).",
        label="tab:safety_iou")

    # 3. ACDC per-condition
    cond_df = _conditions_table(summaries)
    if not cond_df.empty:
        cond_df = cond_df.sort_values(["model", "condition"])
        cond_df.to_csv(table_dir / "acdc_conditions.csv", index=False)
        (cond_df.pivot(index="model", columns="condition", values="mIoU") * 100
        ).round(1).to_latex(
            table_dir / "acdc_conditions.tex",
            caption="ACDC condition-level mIoU (\\%).",
            label="tab:acdc_conditions")

    # 4. Cross-dataset drop
    drop = _drop_table(overall)
    if not drop.empty:
        drop.to_csv(table_dir / "miou_drop.csv", index=False)

    # ---- Figures ----
    plt.rcParams.update(
        {"figure.dpi": 200,
        "savefig.dpi": 200,
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.alpha": 0.25})

    # Figure 1: overall mIoU bar chart
    pivot = overall.pivot(index="dataset", columns="model", values="mIoU") * 100
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    pivot.plot(kind="bar", ax=ax, edgecolor="black", linewidth=0.6)
    ax.set_ylabel("mIoU (\\%)" if plt.rcParams["text.usetex"] else "mIoU (%)")
    ax.set_xlabel("Evaluation dataset")
    ax.set_title("Cross-dataset semantic segmentation performance")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
    plt.tight_layout()
    plt.savefig(fig_dir / "overall_miou.png")
    plt.close(fig)

    # Figure 2: drop relative to Cityscapes
    if not drop.empty:
        drop_pivot = drop.pivot(
            index="target_dataset", columns="model", values="absolute_drop_pp")
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        drop_pivot.plot(kind="bar", ax=ax, edgecolor="black", linewidth=0.6)
        ax.set_ylabel("Absolute mIoU drop (percentage points)")
        ax.set_xlabel("Target dataset")
        ax.set_title("Performance drop relative to Cityscapes")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        plt.tight_layout()
        plt.savefig(fig_dir / "miou_drop.png")
        plt.close(fig)

    # Figure 3: ACDC per-condition
    if not cond_df.empty:
        cond_pivot = cond_df.pivot(index="condition", columns="model", values="mIoU") * 100
        fig, ax = plt.subplots(figsize=(6.5, 4.0))
        cond_pivot.plot(kind="bar", ax=ax, edgecolor="black", linewidth=0.6)
        ax.set_ylabel("mIoU (%)")
        ax.set_xlabel("ACDC condition")
        ax.set_title("ACDC: performance by adverse condition")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        plt.tight_layout()
        plt.savefig(fig_dir / "acdc_conditions.png")
        plt.close(fig)

    log.info("Wrote tables to %s and figures to %s", table_dir, fig_dir)

if __name__ == "__main__":
    main()
