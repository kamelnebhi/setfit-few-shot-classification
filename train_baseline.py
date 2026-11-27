"""Full fine-tuning baseline (BERT-style encoder + classification head).

Trains ``AutoModelForSequenceClassification`` on the same data as ``train_setfit.py``,
either on the full training split or on the same N-shot subsets (``--shots``), so the
two approaches can be compared on equal footing.

Usage:
    python train_baseline.py --config configs/baseline_bert.yaml
    python train_baseline.py --config configs/baseline_bert.yaml --shots 16 --seed 0
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import yaml
from setfit import sample_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from data_utils import load_splits
from metrics import classification_metrics, print_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--csv", default=None, help="Local CSV file (overrides data.dataset_id).")
    parser.add_argument("--text-column", default=None)
    parser.add_argument("--label-column", default=None)
    parser.add_argument("--shots", type=int, default=None, help="Examples per class; default: full train split.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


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
    seed = args.seed if args.seed is not None else cfg["seed"]
    run_name = f"{cfg['model_id'].split('/')[-1]}-{'full' if args.shots is None else f'{args.shots}shot'}-seed{seed}"
    output_dir = os.path.join(args.output_dir or cfg["output_dir"], run_name)

    splits, label_names = load_splits(data_cfg, seed=cfg["seed"])
    if args.shots is not None:
        splits["train"] = sample_dataset(splits["train"], label_column="label", num_samples=args.shots, seed=seed)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=cfg["max_length"])

    tokenized = splits.map(tokenize, batched=True, remove_columns=["text"])

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model_id"],
        num_labels=len(label_names),
        id2label=dict(enumerate(label_names)),
        label2id={name: i for i, name in enumerate(label_names)},
        ignore_mismatched_sizes=True,  # allows starting from a checkpoint with a different head
    )

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        return classification_metrics(labels, np.argmax(logits, axis=-1))

    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model=cfg.get("metric_for_best_model", "qwk"),
        learning_rate=cfg["learning_rate"],
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        num_train_epochs=cfg["num_epochs"],
        weight_decay=cfg["weight_decay"],
        warmup_ratio=cfg.get("warmup_ratio", 0.0),
        fp16=cfg.get("fp16", False),
        seed=seed,
        report_to="wandb" if os.environ.get("WANDB_PROJECT") else "none",
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    prediction = trainer.predict(tokenized["test"])
    y_pred = np.argmax(prediction.predictions, axis=-1)
    y_true = prediction.label_ids
    print_report(y_true, y_pred, label_names)
    metrics = classification_metrics(y_true, y_pred)
    print({k: round(v, 4) for k, v in metrics.items()})

    with open(os.path.join(output_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"run": run_name, "train_size": len(tokenized["train"]), **metrics}, f, indent=2)
    if cfg.get("save_model"):
        trainer.save_model(os.path.join(output_dir, "best"))


if __name__ == "__main__":
    main()
