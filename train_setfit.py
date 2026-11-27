"""Few-shot text classification with SetFit.

SetFit (Tunstall et al., 2022) fine-tunes a Sentence Transformer with a contrastive
objective on pairs built from a handful of labelled examples, then fits a light
classification head on the resulting embeddings. No prompts and no large LLM needed.

This script simulates the few-shot regime by sampling N examples per class from the
training split, for several values of N and several seeds, and reports test metrics
for each run.

Usage:
    python train_setfit.py --config configs/setfit_mpnet.yaml
    python train_setfit.py --config configs/setfit_mpnet.yaml --csv data/my_data.csv \
        --text-column text --label-column score
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import torch
import yaml
from setfit import SetFitModel, Trainer, TrainingArguments, sample_dataset

from data_utils import load_splits
from metrics import classification_metrics, print_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--csv", default=None, help="Local CSV file (overrides data.dataset_id).")
    parser.add_argument("--text-column", default=None)
    parser.add_argument("--label-column", default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def predict_ids(model: SetFitModel, texts: list[str], label_names: list[str], batch_size: int) -> np.ndarray:
    preds = model.predict(texts, batch_size=batch_size)
    preds = list(preds.tolist() if hasattr(preds, "tolist") else preds)
    if preds and isinstance(preds[0], str):
        lookup = {name: i for i, name in enumerate(label_names)}
        preds = [lookup[p] for p in preds]
    return np.asarray(preds, dtype=int)


def main() -> None:
    args = parse_args()
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    data_cfg = dict(cfg["data"])
    if args.csv:
        data_cfg["csv_path"] = args.csv
        data_cfg["label_names"] = None  # names in the config describe the default Hub dataset
    if args.text_column:
        data_cfg["text_column"] = args.text_column
    if args.label_column:
        data_cfg["label_column"] = args.label_column
    output_dir = args.output_dir or cfg["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    splits, label_names = load_splits(data_cfg, seed=cfg["seed"])
    eval_ds = splits["validation"]
    if data_cfg.get("max_eval_samples"):
        eval_ds = eval_ds.shuffle(seed=cfg["seed"]).select(range(min(data_cfg["max_eval_samples"], len(eval_ds))))
    test_ds = splits["test"]
    if data_cfg.get("max_test_samples"):
        test_ds = test_ds.shuffle(seed=cfg["seed"]).select(range(min(data_cfg["max_test_samples"], len(test_ds))))

    results = []
    for shots in cfg["shots_per_class"]:
        for seed in cfg["seeds"]:
            print(f"\n=== SetFit | {shots} examples per class | seed {seed} ===")
            train_ds = sample_dataset(splits["train"], label_column="label", num_samples=shots, seed=seed)

            model = SetFitModel.from_pretrained(cfg["model_id"], labels=label_names)
            training_args = TrainingArguments(
                output_dir=os.path.join(output_dir, "checkpoints"),
                batch_size=cfg["batch_size"],
                num_epochs=cfg["num_epochs"],
                num_iterations=cfg.get("num_iterations"),
                eval_strategy="epoch",
                save_strategy="epoch",
                load_best_model_at_end=True,
                seed=seed,
                report_to="none",
            )
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=train_ds,
                eval_dataset=eval_ds,
                metric="accuracy",
                column_mapping={"text": "text", "label": "label"},
            )
            trainer.train()

            y_pred = predict_ids(model, test_ds["text"], label_names, cfg["batch_size"])
            metrics = classification_metrics(test_ds["label"], y_pred)
            print_report(test_ds["label"], y_pred, label_names)
            print({k: round(v, 4) for k, v in metrics.items()})
            results.append({"method": "setfit", "model": cfg["model_id"], "shots_per_class": shots,
                            "seed": seed, "train_size": len(train_ds), **metrics})

            if cfg.get("save_model"):
                model.save_pretrained(os.path.join(output_dir, f"setfit-{shots}shot-seed{seed}"))
            del model, trainer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(output_dir, "setfit_results.csv"), index=False)
    summary = df.groupby("shots_per_class")[["accuracy", "macro_f1", "qwk"]].agg(["mean", "std"]).round(4)
    print("\n=== Test metrics (mean / std over seeds) ===")
    print(summary.to_string())


if __name__ == "__main__":
    main()
