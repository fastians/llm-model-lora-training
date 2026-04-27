"""Load and format the Alpaca dataset for Qwen2 chat-template training."""

from __future__ import annotations

from pathlib import Path

SYSTEM_PROMPT = "You are a helpful assistant."


def format_example(instruction: str, input_text: str, output: str) -> str:
    user = instruction if not input_text.strip() else f"{instruction}\n\nInput: {input_text}"
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{output}<|im_end|>"
    )


def load_alpaca(
    train_size: int = 1000,
    val_size: int = 100,
    processed_dir: str | None = None,
    seed: int = 42,
):
    """Return (train_dataset, val_dataset) with a 'text' column."""
    from datasets import load_dataset, load_from_disk, Dataset

    if processed_dir and Path(processed_dir).exists():
        train_path = Path(processed_dir) / "train.jsonl"
        val_path = Path(processed_dir) / "val.jsonl"
        if train_path.exists() and val_path.exists():
            train_ds = Dataset.from_json(str(train_path))
            val_ds = Dataset.from_json(str(val_path))
            print(f"Loaded from {processed_dir}: {len(train_ds)} train, {len(val_ds)} val")
            return train_ds, val_ds

    print("Downloading tatsu-lab/alpaca from HuggingFace Hub ...")
    raw = load_dataset("tatsu-lab/alpaca", split="train").shuffle(seed=seed)

    def _format(examples):
        texts = [
            format_example(i, inp, o)
            for i, inp, o in zip(examples["instruction"], examples["input"], examples["output"])
        ]
        return {"text": texts}

    total = train_size + val_size
    subset = raw.select(range(total))
    formatted = subset.map(_format, batched=True, remove_columns=subset.column_names)

    train_ds = formatted.select(range(train_size))
    val_ds = formatted.select(range(train_size, total))
    print(f"Prepared {len(train_ds)} train, {len(val_ds)} val examples")
    return train_ds, val_ds
