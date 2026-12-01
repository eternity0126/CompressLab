import contextlib
import csv
import logging
import os
import time
from pathlib import Path
from typing import Dict, Tuple, Union

import numpy as np
import torch


def _normalize_dataset_name(dataset: Union[str, Path]) -> str:
    """Keep only the final path component for the CSV `dataset` column."""
    if not dataset:
        return "default"
    return Path(str(dataset).rstrip("/\\")).name or "default"


class MetricsLogger:
    """Logger that accumulates per-image metrics and saves them to a structured CSV.

    CSV columns always start with ``dataset, name, level`` followed by metric columns.
    Rows are uniquely keyed by ``(dataset, name, level)`` so sequential runs of
    different compression levels merge cleanly into one table without overwriting
    other levels.
    """

    KEY_COLUMNS = ("dataset", "name", "level")

    def __init__(self, save_dir: str = None, filename: str = "metrics"):
        self.metrics: Dict[Tuple[str, str, str], Dict[str, object]] = {}
        self.save_dir = save_dir
        self.filename = filename

    def _make_key(self, dataset: str, name: str, level: Union[str, int, float] = "") -> Tuple[str, str, str]:
        return (_normalize_dataset_name(dataset), str(name), str(level))

    @staticmethod
    def _to_scalar(v):
        if isinstance(v, torch.Tensor):
            return v.item()
        if isinstance(v, (np.floating, np.integer)):
            return v.item()
        return v

    def log(self, dataset: str, name: str, level: Union[str, int, float], log_dict: Dict[str, float]):
        if self.save_dir is None:
            raise ValueError("Please set `save_dir` before logging metrics.")
        row_key = self._make_key(dataset, name, level)
        bucket = self.metrics.setdefault(row_key, {})
        for k, v in log_dict.items():
            bucket.setdefault(k, []).append(self._to_scalar(v))

    def log_without_avg(self, dataset: str, name: str, level: Union[str, int, float], log_dict: Dict[str, float]):
        if self.save_dir is None:
            raise ValueError("Please set `save_dir` before logging metrics.")
        row_key = self._make_key(dataset, name, level)
        bucket = self.metrics.setdefault(row_key, {})
        for k, v in log_dict.items():
            bucket[k] = self._to_scalar(v)

    def save(self):
        """Aggregate accumulated metrics and merge-write them into ``<save_dir>/<filename>.csv``."""
        if self.save_dir is None:
            raise ValueError("Please set `save_dir` before saving metrics.")

        if not self.metrics:
            logging.warning("No metrics to save. The metrics dictionary is empty.")
            return

        # Compute averages (with IQR outlier removal for timing metrics)
        aggregated: Dict[Tuple[str, str, str], Dict[str, float]] = {}
        metric_cols = []
        for row_key, metrics in self.metrics.items():
            agg_row: Dict[str, float] = {}
            for key, values in metrics.items():
                if key not in metric_cols:
                    metric_cols.append(key)
                if isinstance(values, list) and len(values) > 0:
                    vals = values
                    if (key.endswith("(ms)") or key.endswith("(s)")) and len(vals) > 3:
                        q1 = np.percentile(vals, 25)
                        q3 = np.percentile(vals, 75)
                        iqr = q3 - q1
                        lower_bound = q1 - 1.5 * iqr
                        upper_bound = q3 + 1.5 * iqr
                        filtered = [v for v in vals if lower_bound <= v <= upper_bound]
                        if filtered:
                            vals = filtered
                    try:
                        agg_row[key] = float(sum(vals) / len(vals))
                    except Exception:
                        agg_row[key] = -1.0
                else:
                    try:
                        agg_row[key] = float(values)
                    except Exception:
                        agg_row[key] = -1.0
            aggregated[row_key] = agg_row

        os.makedirs(self.save_dir, exist_ok=True)
        csv_path = os.path.join(self.save_dir, f"{self.filename}.csv")

        existing_data: Dict[Tuple[str, str, str], Dict[str, str]] = {}
        headers = list(self.KEY_COLUMNS) + metric_cols

        if os.path.exists(csv_path):
            with open(csv_path, "r", newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                existing_headers = reader.fieldnames or []
                for row in reader:
                    rk = (
                        _normalize_dataset_name(row.get("dataset", "")),
                        row.get("name", ""),
                        row.get("level", ""),
                    )
                    existing_data[rk] = row
                headers = list(dict.fromkeys(list(self.KEY_COLUMNS) + existing_headers + headers))

        for row_key, metrics in aggregated.items():
            dataset, name, level = row_key
            row_data = {"dataset": dataset, "name": name, "level": level}
            prev = existing_data.get(row_key, {})
            for col in headers:
                if col in self.KEY_COLUMNS:
                    continue
                if col in metrics:
                    row_data[col] = f"{metrics[col]:.6f}"
                elif col in prev:
                    row_data[col] = prev[col]
                else:
                    row_data[col] = ""
            existing_data[row_key] = row_data

        def _sort_key(row: Dict[str, str]):
            bpp_raw = row.get("bpp", "")
            try:
                bpp_val = float(bpp_raw) if bpp_raw != "" else float("inf")
            except ValueError:
                bpp_val = float("inf")
            return (row.get("dataset", ""), row.get("name", ""), bpp_val, row.get("level", ""))

        sorted_rows = sorted(existing_data.values(), key=_sort_key)

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            for row_data in sorted_rows:
                writer.writerow({col: row_data.get(col, "") for col in headers})

    @contextlib.contextmanager
    def timer(
        self,
        dataset: str,
        name: str,
        level: Union[str, int, float],
        metric_name: str,
        cuda_sync: bool = False,
        unit: str = "ms",
        avg: int = 1,
    ):
        """Context manager to time a code block and log elapsed duration."""
        if self.save_dir is None:
            raise ValueError("Please set `save_dir` before timing metrics.")
        if cuda_sync:
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            yield
            end_event.record()
            torch.cuda.synchronize()
            elapsed_time = start_event.elapsed_time(end_event)
        else:
            start_time = time.time()
            yield
            elapsed_time = (time.time() - start_time) * 1000.0

        if unit == "ms":
            self.log(dataset, name, level, {f"{metric_name}({unit})": elapsed_time / avg})
        elif unit == "s":
            self.log(dataset, name, level, {f"{metric_name}({unit})": elapsed_time / avg / 1000.0})
        else:
            raise ValueError(f"Unsupported unit: {unit}. Supported units are 'ms' and 's'.")
