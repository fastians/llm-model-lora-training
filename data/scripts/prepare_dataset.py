"""Download Stanford Alpaca from HuggingFace and prepare a 1 000-example subset."""

import sys
from pathlib import Path

SYSTEM_PROMPT = "You are a helpful assistant."


def format_example(instruction: str, input_text: str, output: str) -> str:
    """Format one Alpaca row as a Qwen2 chat template string."""
    user_content = instruction
    if input_text.strip():
        user_content = f"{instruction}\n\nInput: {input_text}"

    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_content}<|im_end|>\n"
        f"<|im_start|>assistant\n{output}<|im_end|>"
    )


def main(train_size: int = 1000, val_size: int = 100, output_dir: str = "data/processed"):
    try:
        from datasets import load_dataset
    except ImportError:
        print("Run: pip install datasets")
        sys.exit(1)

    print("Downloading tatsu-lab/alpaca ...")
    raw = load_dataset("tatsu-lab/alpaca", split="train")
    print(f"Total examples: {len(raw)}")

    raw = raw.shuffle(seed=42)
    train_raw = raw.select(range(train_size))
    val_raw = raw.select(range(train_size, train_size + val_size))

    def process(examples):
        texts = []
        for inst, inp, out in zip(examples["instruction"], examples["input"], examples["output"]):
            texts.append(format_example(inst, inp, out))
        return {"text": texts}

    train_ds = train_raw.map(process, batched=True, remove_columns=train_raw.column_names)
    val_ds = val_raw.map(process, batched=True, remove_columns=val_raw.column_names)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train_ds.to_json(out / "train.jsonl")
    val_ds.to_json(out / "val.jsonl")
    print(f"Saved {len(train_ds)} train and {len(val_ds)} val examples to {out}/")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--train-size", type=int, default=1000)
    p.add_argument("--val-size", type=int, default=100)
    p.add_argument("--output-dir", default="data/processed")
    args = p.parse_args()
    main(args.train_size, args.val_size, args.output_dir)
