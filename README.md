# Sentiment Analysis: BERT vs RoBERTa vs DistilBERT on IMDb

Term Project #2 — LLM Course 

## Overview

This project compares three transformer-based models for binary sentiment classification on the IMDb movie review dataset:
- **BERT** (bert-base-uncased)
- **RoBERTa** (roberta-base)
- **DistilBERT** (distilbert-base-uncased)

## Project Structure

```
├── train.py           # Main training and evaluation script
├── requirements.txt   # Python dependencies
├── results/           # Saved model checkpoints and metrics (JSON)
└── figures/           # Generated plots (confusion matrices, loss curves, comparison bar chart)
```

## Setup

```bash
pip install -r requirements.txt
```

## Running

```bash
python train.py
```

By default, the script uses a 2,000-sample subset of IMDb for faster training.  
To run on the full dataset, change `sample_size=2000` to `sample_size=25000` in `main()`.

## Results

Results are saved to `results/results.json` and printed as a summary table after training.  
Figures are saved to the `figures/` directory.

## Dataset

[IMDb Large Movie Review Dataset](https://huggingface.co/datasets/imdb) via HuggingFace Datasets.

## References

1. Devlin et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL.
2. Liu et al. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* arXiv:1907.11692.
3. Sanh et al. (2019). *DistilBERT, a distilled version of BERT.* arXiv:1910.01108.
