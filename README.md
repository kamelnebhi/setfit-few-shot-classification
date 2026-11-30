# setfit-few-shot-classification

How far can you get with **8–64 labelled examples per class**? This repo compares
[SetFit](https://github.com/huggingface/setfit), a prompt-free few-shot method, with standard
**full fine-tuning** of a BERT classifier on an ordinal 5-class task.

## Problem

Labelling text for a new classification task, such as proficiency levels or review ratings, is slow and expensive. Full fine-tuning of a transformer usually needs thousands of labelled examples. SetFit claims competitive accuracy from a few dozen.

## Approach

| | SetFit (`train_setfit.py`) | Baseline (`train_baseline.py`) |
|---|---|---|
| Backbone | `sentence-transformers/paraphrase-mpnet-base-v2` | `bert-base-uncased` |
| Training | 1) contrastive fine-tuning of the Sentence Transformer on pairs generated from the N-shot set; 2) logistic-regression head on the embeddings | cross-entropy fine-tuning of encoder + linear head |
| Data | N ∈ {8, 16, 32, 64} examples per class × 3 seeds | full train split, or the same N-shot subsets (`--shots`) |

Both scripts share `data_utils.py`, which handles a Hub dataset or a local CSV, label mapping and stratified splits. They also share `metrics.py`. Because the labels are ordinal, the reported metrics are accuracy, macro-F1, **quadratic weighted kappa (QWK)** and adjacent accuracy (|error| ≤ 1).

## Data

The default is [`SetFit/sst5`](https://huggingface.co/datasets/SetFit/sst5) (Stanford Sentiment Treebank, 5 classes from *very negative* to *very positive*; 8.5k train / 1.1k validation / 2.2k test).

Any CSV with a text column and a label column works. Labels can be integers, strings or half-point scores; they're mapped to ids in sorted order. Two ordinal tasks that fit language assessment well:

- **ELLIPSE** ([github.com/scrosseye/ELLIPSE-Corpus](https://github.com/scrosseye/ELLIPSE-Corpus), CC BY 4.0): learner essays with analytic scores.
  `--csv data/ELLIPSE_Final_github_train.csv --text-column full_text --label-column Grammar`
- **Speak & Improve Corpus 2025** (Cambridge, available under a licence agreement): transcribed learner speech with CEFR levels. Export the transcripts and CEFR labels to a CSV, then pass `--text-column`/`--label-column`.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Few-shot sweep: 4 shot sizes x 3 seeds -> outputs/setfit/setfit_results.csv
python train_setfit.py --config configs/setfit_mpnet.yaml

# Full fine-tuning baseline (all training data)
python train_baseline.py --config configs/baseline_bert.yaml

# Baseline on the same 16-shot subset, for a like-for-like comparison
python train_baseline.py --config configs/baseline_bert.yaml --shots 16 --seed 0

# Same experiments on ELLIPSE grammar scores (9 classes, 1.0-5.0)
python train_setfit.py --config configs/setfit_mpnet.yaml \
  --csv data/ELLIPSE_Final_github_train.csv --text-column full_text --label-column Grammar
```

## Expected results

> **Status:** experiments in progress. The table below will be filled with measured numbers (no estimates).

Test split, mean ± std over seeds:

| Method | Examples / class | Accuracy | Macro-F1 | QWK |
|---|---|---|---|---|
| SetFit (mpnet) | 8 | _TBD_ | _TBD_ | _TBD_ |
| SetFit (mpnet) | 16 | _TBD_ | _TBD_ | _TBD_ |
| SetFit (mpnet) | 32 | _TBD_ | _TBD_ | _TBD_ |
| SetFit (mpnet) | 64 | _TBD_ | _TBD_ | _TBD_ |
| BERT fine-tuning | 16 | _TBD_ | _TBD_ | _TBD_ |
| BERT fine-tuning | full (8.5k) | _TBD_ | _TBD_ | _TBD_ |

The pattern to look for, reported in the SetFit paper: SetFit is much stronger than full fine-tuning at very small N, and the gap closes as N grows.

## Credits

- SetFit: Tunstall, L., et al. (2022). *Efficient Few-Shot Learning Without Prompts.* [arXiv:2209.11055](https://arxiv.org/abs/2209.11055). The training loop follows the SetFit documentation quickstart.
- SST-5: Socher, R., et al. (2013). *Recursive Deep Models for Semantic Compositionality Over a Sentiment Treebank.*
- ELLIPSE: Crossley, S. A., et al. (2023). IJLCR 9(2).

## License

MIT (see `LICENSE`).
