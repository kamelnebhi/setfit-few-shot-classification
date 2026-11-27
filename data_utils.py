"""Shared data loading for the SetFit and full fine-tuning scripts.

Two sources are supported:
  * a Hugging Face Hub dataset (``dataset_id``, optional ``dataset_config``), or
  * a local CSV file (``csv_path``) with a text column and a label column.

Labels can be integers, strings (e.g. CEFR levels "A1".."C2") or half-point scores
(e.g. 2.5); they are mapped to contiguous integer ids in sorted order, so ordinal
labels keep their order. If the source has no validation/test split, a stratified
70/15/15 split is created.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import pandas as pd
from datasets import ClassLabel, Dataset, DatasetDict, load_dataset


def _stratified_three_way_split(ds: Dataset, seed: int, test_size: float = 0.30) -> DatasetDict:
    first = ds.train_test_split(test_size=test_size, seed=seed, stratify_by_column="label")
    second = first["test"].train_test_split(test_size=0.5, seed=seed, stratify_by_column="label")
    return DatasetDict({"train": first["train"], "validation": second["train"], "test": second["test"]})


def _sort_key(value: Any):
    try:
        return (0, float(value))
    except (TypeError, ValueError):
        return (1, str(value))


def load_splits(data_cfg: dict, seed: int = 42) -> tuple[DatasetDict, list[str]]:
    """Return a DatasetDict with ``text``/``label`` columns and the ordered label names."""
    text_col = data_cfg.get("text_column", "text")
    label_col = data_cfg.get("label_column", "label")

    if data_cfg.get("csv_path"):
        df = pd.read_csv(data_cfg["csv_path"])
        df = df[[text_col, label_col]].dropna().rename(columns={text_col: "text", label_col: "label"})
        raw = DatasetDict({"train": Dataset.from_pandas(df, preserve_index=False)})
    else:
        raw = load_dataset(data_cfg["dataset_id"], data_cfg.get("dataset_config"))
        raw = raw.select_columns([text_col, label_col])
        if text_col != "text":
            raw = raw.rename_column(text_col, "text")
        if label_col != "label":
            raw = raw.rename_column(label_col, "label")

    first_split = next(iter(raw.values()))
    if isinstance(first_split.features["label"], ClassLabel):
        label_names = first_split.features["label"].names
    else:
        # Map raw label values to contiguous ids, preserving natural (numeric) order.
        values = sorted({v for split in raw.values() for v in split["label"]}, key=_sort_key)
        label_names = data_cfg.get("label_names") or [str(v) for v in values]
        if len(label_names) != len(values):
            raise ValueError(f"label_names has {len(label_names)} entries but the data has {len(values)} labels: {values}")
        to_id = {v: i for i, v in enumerate(values)}
        raw = raw.map(lambda ex: {"label": to_id[ex["label"]]})
        raw = raw.cast_column("label", ClassLabel(names=label_names))

    if {"train", "validation", "test"} <= set(raw):
        splits = DatasetDict({k: raw[k] for k in ("train", "validation", "test")})
    else:
        splits = _stratified_three_way_split(raw["train"], seed=seed)

    for name, split in splits.items():
        print(f"{name:>10}: {len(split):>6} rows  {dict(sorted(Counter(split['label']).items()))}")
    return splits, label_names
