import csv
import logging
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from compresslab.utils.config import BenchmarkItemCfg

_NON_QUALITY_COLS = {
    "dataset",
    "name",
    "level",
    "bpp",
    "image_bpp",
    "caption_bpp",
    "encoding_time",
    "decoding_time",
}

_METRIC_LABELS = {
    "psnr": "PSNR (dB)",
    "psnr_y": "PSNR-Y (dB)",
    "psnr_u": "PSNR-U (dB)",
    "psnr_v": "PSNR-V (dB)",
    "psnr_yuv": "PSNR-YUV 6:1:1 (dB)",
    "mae": "MAE (↓)",
    "ssim": "SSIM",
    "ms_ssim": "MS-SSIM",
    "ms_ssim_db": "MS-SSIM (dB)",
    "lpips": "LPIPS (↓)",
    "dists": "DISTS (↓)",
    "fid": "FID (↓)",
    "kid": "KID (↓)",
    "niqe": "NIQE (↓)",
    "musiq": "MUSIQ (↑)",
    "clipiqa": "CLIP-IQA (↑)",
    "maniqa": "MANIQA (↑)",
}

_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "p", "h"]


def _parse_float(value: Optional[str]) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        val = float(value)
    except ValueError:
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    return val


def _is_quality_metric(col: str) -> bool:
    if col in _NON_QUALITY_COLS:
        return False
    if col.endswith("(ms)") or col.endswith("(s)"):
        return False
    return True


class Benchmark:
    """Aggregate per-model ``metrics.csv`` files in ``exp_dir`` and generate RD curves / BD-Rate."""

    PRESET_ITEMS = ("BD_RATE", "BD_CURVE")

    def __init__(
        self,
        exp_dir: Union[str, Path],
        eval_items: Optional[Union[BenchmarkItemCfg, List[BenchmarkItemCfg]]] = None,
    ):
        self.exp_dir = Path(exp_dir)
        # self.data[dataset][model_name] -> list of parsed row dicts sorted by bpp
        self.data: Dict[str, Dict[str, List[Dict[str, Union[str, float]]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self.all_rows: List[Dict[str, str]] = []
        self._load_metrics()
        self._save_summary_csv()

        if isinstance(eval_items, BenchmarkItemCfg):
            eval_items = [eval_items]

        for item in eval_items or []:
            key_upper = item.key.upper()
            if key_upper not in self.PRESET_ITEMS:
                logging.error(f"Unknown benchmark test item: {item.key}. Skipping...")
                continue
            getattr(self, key_upper.lower())(**item.params)

    def _load_metrics(self) -> None:
        exp_root = self.exp_dir.resolve()
        for root, _, files in os.walk(exp_root):
            root_path = Path(root)
            # Only read per-model subdirectories' metrics.csv (ignore root-level summary files)
            if root_path == exp_root:
                continue
            if "metrics.csv" not in files:
                continue

            csv_path = root_path / "metrics.csv"
            with open(csv_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    dataset = Path(str(row.get("dataset", "")).rstrip("/\\")).name or "default"
                    model_name = row.get("name") or root_path.name
                    level = row.get("level", "")

                    parsed: Dict[str, Union[str, float]] = {
                        "dataset": dataset,
                        "name": model_name,
                        "level": level,
                    }
                    for k, v in row.items():
                        if k in ("dataset", "name", "level"):
                            continue
                        fval = _parse_float(v)
                        if fval is not None:
                            parsed[k] = fval

                    self.data[dataset][model_name].append(parsed)
                    normalized_row = dict(row)
                    normalized_row["dataset"] = dataset
                    normalized_row["name"] = model_name
                    normalized_row["level"] = level
                    self.all_rows.append(normalized_row)

        # Sort each model's operating points by ascending bpp
        for dataset_models in self.data.values():
            for model_name, points in dataset_models.items():
                points.sort(key=lambda r: float(r.get("bpp", float("inf"))))

    def _save_summary_csv(self) -> None:
        if not self.all_rows:
            return
        headers: List[str] = ["dataset", "name", "level"]
        for row in self.all_rows:
            for k in row.keys():
                if k not in headers:
                    headers.append(k)

        sorted_rows = sorted(
            self.all_rows,
            key=lambda r: (
                r.get("dataset", ""),
                r.get("name", ""),
                _parse_float(r.get("bpp")) if _parse_float(r.get("bpp")) is not None else float("inf"),
                r.get("level", ""),
            ),
        )
        summary_path = self.exp_dir / "summary_metrics.csv"
        with open(summary_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            for row in sorted_rows:
                writer.writerow({h: row.get(h, "") for h in headers})

    def bd_curve(
        self,
        metrics: Optional[Sequence[str]] = None,
        formats: Sequence[str] = ("png", "pdf"),
        dpi: int = 200,
        **kwargs,
    ) -> List[Path]:
        """Plot RD curves of all models on the same figure, grouped by dataset and metric."""
        saved_paths: List[Path] = []
        if not self.data:
            logging.warning(f"No metrics found under {self.exp_dir}; skipping BD_CURVE.")
            return saved_paths

        if isinstance(metrics, str):
            metrics = [metrics]
        if isinstance(formats, str):
            formats = [formats]

        for dataset, models_dict in sorted(self.data.items()):
            # Determine which quality metrics are available for this dataset
            available_metrics: List[str] = []
            for points in models_dict.values():
                for p in points:
                    for col in p.keys():
                        if _is_quality_metric(col) and col not in available_metrics:
                            available_metrics.append(col)

            target_metrics = list(metrics) if metrics is not None else available_metrics

            for metric in target_metrics:
                fig, ax = plt.subplots(figsize=(7.5, 5.2))
                plotted_any = False

                for idx, (model_name, points) in enumerate(sorted(models_dict.items())):
                    xy: List[Tuple[float, float]] = [
                        (float(p["bpp"]), float(p[metric]))
                        for p in points
                        if "bpp" in p and metric in p
                    ]
                    if not xy:
                        continue
                    xy.sort(key=lambda t: t[0])
                    xs, ys = zip(*xy)
                    marker = _MARKERS[idx % len(_MARKERS)]
                    ax.plot(xs, ys, marker=marker, linewidth=1.8, markersize=5.5, label=model_name)
                    plotted_any = True

                if not plotted_any:
                    plt.close(fig)
                    continue

                ylabel = _METRIC_LABELS.get(metric, metric.upper())
                ax.set_xlabel("Bits per pixel (BPP)")
                ax.set_ylabel(ylabel)
                ax.set_title(f"RD Curve ({dataset} - {ylabel})")
                ax.grid(True, linestyle="--", alpha=0.5)
                ax.legend(loc="best", frameon=True)
                fig.tight_layout()

                for fmt in formats:
                    out_path = self.exp_dir / f"rd_curve_{dataset}_{metric}.{fmt.lstrip('.')}"
                    fig.savefig(out_path, dpi=dpi)
                    saved_paths.append(out_path)
                    logging.info(f"Saved RD curve to {out_path}")

                plt.close(fig)

        return saved_paths

    def _find_baseline(
        self, models_dict: Dict[str, List[Dict[str, Union[str, float]]]], baseline: str
    ) -> Optional[Tuple[str, List[Dict[str, Union[str, float]]]]]:
        if baseline in models_dict:
            return baseline, models_dict[baseline]
        lower_target = baseline.lower()
        for name, pts in models_dict.items():
            if name.lower() == lower_target or name.lower().startswith(lower_target):
                return name, pts
        return None

    def bd_rate(
        self,
        baseline: str = "JPEG",
        metric: str = "psnr",
        mode: int = 1,
        **kwargs,
    ) -> Dict[str, Dict[str, float]]:
        """Calculate BD-Rate (mode=1) or BD-Metric (mode=0) against ``baseline`` per dataset."""
        results: Dict[str, Dict[str, float]] = {}
        if not self.data:
            logging.warning(f"No metrics found under {self.exp_dir}; skipping BD_RATE.")
            return results

        col_name = "bd_rate(%)" if mode == 1 else f"bd_{metric}"

        for dataset, models_dict in sorted(self.data.items()):
            base_match = self._find_baseline(models_dict, baseline)
            if base_match is None:
                logging.warning(
                    f"Baseline '{baseline}' not found in dataset '{dataset}' "
                    f"(available: {sorted(models_dict.keys())}). Skipping BD_RATE for '{dataset}'."
                )
                continue

            base_name, base_points = base_match
            base_xy = sorted(
                [(float(p["bpp"]), float(p[metric])) for p in base_points if "bpp" in p and metric in p],
                key=lambda t: t[0],
            )
            if len(base_xy) < 2:
                logging.warning(f"Baseline '{base_name}' in '{dataset}' has fewer than 2 points; skipping BD_RATE.")
                continue
            base_bpp, base_val = zip(*base_xy)

            ds_rates: Dict[str, float] = {}
            for model_name, points in sorted(models_dict.items()):
                xy = sorted(
                    [(float(p["bpp"]), float(p[metric])) for p in points if "bpp" in p and metric in p],
                    key=lambda t: t[0],
                )
                if len(xy) < 2:
                    continue
                bpp, val = zip(*xy)
                try:
                    score = self._bj_delta(base_bpp, base_val, bpp, val, mode=mode)
                    ds_rates[model_name] = float(score)
                except ValueError as e:
                    logging.warning(f"Skipping BD_RATE for '{model_name}' on '{dataset}': {e}")

            if ds_rates:
                results[dataset] = ds_rates
                out_csv = self.exp_dir / f"bd_rate_{dataset}_{metric}.csv"
                with open(out_csv, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(["dataset", "name", "baseline", "metric", col_name])
                    for name, score in ds_rates.items():
                        writer.writerow([dataset, name, base_name, metric, f"{score:.4f}"])
                logging.info(f"Saved BD-Rate table to {out_csv}")

        return results

    # Based on https://github.com/Anserw/Bjontegaard_metric
    @staticmethod
    def _bj_delta(
        R1: Iterable[float],
        Q1: Iterable[float],
        R2: Iterable[float],
        Q2: Iterable[float],
        mode: int = 1,
    ) -> float:
        r1 = np.asarray(R1, dtype=np.float64)
        q1 = np.asarray(Q1, dtype=np.float64)
        r2 = np.asarray(R2, dtype=np.float64)
        q2 = np.asarray(Q2, dtype=np.float64)

        if np.any(r1 <= 0) or np.any(r2 <= 0):
            raise ValueError("Bitrate values must be strictly positive for BD-Rate calculation.")

        lr1 = np.log(r1)
        lr2 = np.log(r2)
        deg = min(3, len(r1) - 1, len(r2) - 1)
        if deg < 1:
            raise ValueError("At least 2 points are required on both curves.")

        if mode == 0:
            p1 = np.polyfit(lr1, q1, deg)
            p2 = np.polyfit(lr2, q2, deg)
            min_int = max(float(np.min(lr1)), float(np.min(lr2)))
            max_int = min(float(np.max(lr1)), float(np.max(lr2)))
            if max_int <= min_int:
                raise ValueError("No overlapping BPP interval between baseline and model.")

            p_int1 = np.polyint(p1)
            p_int2 = np.polyint(p2)
            int1 = np.polyval(p_int1, max_int) - np.polyval(p_int1, min_int)
            int2 = np.polyval(p_int2, max_int) - np.polyval(p_int2, min_int)
            return float((int2 - int1) / (max_int - min_int))
        else:
            p1 = np.polyfit(q1, lr1, deg)
            p2 = np.polyfit(q2, lr2, deg)
            min_int = max(float(np.min(q1)), float(np.min(q2)))
            max_int = min(float(np.max(q1)), float(np.max(q2)))
            if max_int <= min_int:
                raise ValueError("No overlapping quality metric interval between baseline and model.")

            p_int1 = np.polyint(p1)
            p_int2 = np.polyint(p2)
            int1 = np.polyval(p_int1, max_int) - np.polyval(p_int1, min_int)
            int2 = np.polyval(p_int2, max_int) - np.polyval(p_int2, min_int)
            avg_exp_diff = (int2 - int1) / (max_int - min_int)
            return float((np.exp(avg_exp_diff) - 1.0) * 100.0)
