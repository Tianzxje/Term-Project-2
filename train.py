"""
Sentiment Analysis: Comparing BERT, RoBERTa, and DistilBERT on IMDb Dataset
Term Project #2 - LLM Course
"""

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
import torch

# ─── Configuration ────────────────────────────────────────────────────────────
MODELS = {
    "bert-base-uncased": "BERT",
    "roberta-base": "RoBERTa",
    "distilbert-base-uncased": "DistilBERT",
}
MAX_LENGTH = 512
BATCH_SIZE = 16
EPOCHS = 1
OUTPUT_DIR = "./results"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs("./figures", exist_ok=True)


# ─── Data Loading ─────────────────────────────────────────────────────────────
def load_data(sample_size=2000):
    """Load and subsample IMDb dataset for faster experimentation."""
    print("Loading IMDb dataset...")
    dataset = load_dataset("stanfordnlp/imdb")

    # Subsample for faster training (remove this for full training)
    train_data = dataset["train"].shuffle(seed=42).select(range(sample_size))
    test_data = dataset["test"].shuffle(seed=42).select(range(sample_size // 2))

    print(f"Train size: {len(train_data)}, Test size: {len(test_data)}")
    return train_data, test_data


# ─── Tokenization ─────────────────────────────────────────────────────────────
def tokenize_dataset(dataset, tokenizer, max_length=MAX_LENGTH):
    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )

    tokenized = dataset.map(tokenize_fn, batched=True)
    tokenized = tokenized.rename_column("label", "labels")
    tokenized.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    return tokenized


# ─── Metrics ──────────────────────────────────────────────────────────────────
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="binary")
    return {"accuracy": acc, "f1": f1}


# ─── Training ─────────────────────────────────────────────────────────────────
def train_model(model_name, train_dataset, test_dataset):
    print(f"\n{'='*60}")
    print(f"Training: {MODELS[model_name]}")
    print(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    train_tok = tokenize_dataset(train_dataset, tokenizer)
    test_tok = tokenize_dataset(test_dataset, tokenizer)

    training_args = TrainingArguments(
        output_dir=f"{OUTPUT_DIR}/{model_name.replace('/', '_')}",
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        warmup_steps=100,
        weight_decay=0.01,
        logging_dir=f"{OUTPUT_DIR}/logs",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        report_to="none",
        seed=42,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_tok,
        eval_dataset=test_tok,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    results = trainer.evaluate()
    print(f"Results for {MODELS[model_name]}: {results}")

    # Get predictions for confusion matrix
    preds_output = trainer.predict(test_tok)
    predictions = np.argmax(preds_output.predictions, axis=-1)
    labels = preds_output.label_ids

    return results, predictions, labels, trainer.state.log_history


# ─── Visualization ────────────────────────────────────────────────────────────
def plot_results(all_results):
    """Bar chart comparing accuracy and F1 across models."""
    model_names = [MODELS[m] for m in all_results]
    accuracies = [all_results[m]["eval_accuracy"] for m in all_results]
    f1_scores = [all_results[m]["eval_f1"] for m in all_results]

    x = np.arange(len(model_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))
    bars1 = ax.bar(x - width / 2, accuracies, width, label="Accuracy", color="#4C72B0")
    bars2 = ax.bar(x + width / 2, f1_scores, width, label="F1 Score", color="#DD8452")

    ax.set_xlabel("Model", fontsize=13)
    ax.set_ylabel("Score", fontsize=13)
    ax.set_title("Model Comparison: Accuracy and F1 Score on IMDb", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontsize=12)
    ax.set_ylim(0.8, 1.0)
    ax.legend(fontsize=11)

    for bar in bars1:
        ax.annotate(f"{bar.get_height():.4f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)
    for bar in bars2:
        ax.annotate(f"{bar.get_height():.4f}", xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig("./figures/model_comparison.png", dpi=150)
    plt.close()
    print("Saved: ./figures/model_comparison.png")


def plot_confusion_matrix(predictions, labels, model_display_name):
    """Confusion matrix for a single model."""
    cm = confusion_matrix(labels, predictions)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Negative", "Positive"],
                yticklabels=["Negative", "Positive"], ax=ax)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    ax.set_title(f"Confusion Matrix — {model_display_name}", fontsize=13)
    plt.tight_layout()
    fname = f"./figures/cm_{model_display_name.lower().replace(' ', '_')}.png"
    plt.savefig(fname, dpi=150)
    plt.close()
    print(f"Saved: {fname}")


def plot_training_loss(log_history, model_display_name):
    """Training loss curve."""
    losses = [(e["epoch"], e["loss"]) for e in log_history if "loss" in e]
    if not losses:
        return
    epochs, loss_vals = zip(*losses)
    plt.figure(figsize=(7, 4))
    plt.plot(epochs, loss_vals, marker="o", color="#4C72B0")
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.title(f"Training Loss — {model_display_name}")
    plt.tight_layout()
    fname = f"./figures/loss_{model_display_name.lower().replace(' ', '_')}.png"
    plt.savefig(fname, dpi=150)
    plt.close()


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    train_data, test_data = load_data(sample_size=500)

    all_results = {}
    all_predictions = {}

    for model_name in MODELS:
        results, predictions, labels, log_history = train_model(
            model_name, train_data, test_data
        )
        all_results[model_name] = results
        all_predictions[model_name] = (predictions, labels)
        plot_confusion_matrix(predictions, labels, MODELS[model_name])
        plot_training_loss(log_history, MODELS[model_name])

    # Save results to JSON
    with open(f"{OUTPUT_DIR}/results.json", "w") as f:
        json.dump({MODELS[k]: v for k, v in all_results.items()}, f, indent=2)

    plot_results(all_results)

    # Print summary table
    print("\n" + "=" * 50)
    print(f"{'Model':<15} {'Accuracy':>10} {'F1 Score':>10} {'Loss':>10}")
    print("=" * 50)
    for model_name, res in all_results.items():
        print(
            f"{MODELS[model_name]:<15} "
            f"{res['eval_accuracy']:>10.4f} "
            f"{res['eval_f1']:>10.4f} "
            f"{res['eval_loss']:>10.4f}"
        )
    print("=" * 50)


if __name__ == "__main__":
    main()
