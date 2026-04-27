"""CLI entry point: run before-inference, fine-tune, run after-inference."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Allow `python src/train.py` from the project root
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv()

from src.dataset.loader import load_alpaca
from src.evaluate import evaluate_and_print
from src.inference import TEST_PROMPTS, print_comparison, run_inference, save_results
from src.trainer.trainer import build_model_and_tokenizer, build_sft_trainer
from src.utils.config import load_all_configs
from src.utils.environment import get_env_config, setup_hf_cache


def parse_args():
    p = argparse.ArgumentParser(description="Train Qwen2-0.5B-Instruct with LoRA")
    p.add_argument("--config-dir", default="configs")
    p.add_argument("--skip-before", action="store_true", help="Skip before-training inference")
    p.add_argument("--skip-training", action="store_true", help="Skip training (evaluate only)")
    p.add_argument("--adapter-path", default=None, help="Load existing adapter for after-inference")
    return p.parse_args()


def main():
    args = parse_args()

    env = get_env_config()
    setup_hf_cache(env.hf_cache)
    print(f"Environment: {env.name}  |  output_dir: {env.output_dir}")

    cfg = load_all_configs(args.config_dir)
    output_dir = env.output_dir
    before_path = f"{output_dir}/before_training.json"
    after_path = f"{output_dir}/after_training.json"
    adapter_out = f"{output_dir}/checkpoints"

    # ── 1. Load base model ──────────────────────────────────────────────────
    print("\n[1/5] Loading base model ...")
    model, tokenizer = build_model_and_tokenizer(cfg.model, cfg.lora)

    # ── 2. Before-training inference ─────────────────────────────────────────
    if not args.skip_before:
        print("\n[2/5] Before-training inference ...")
        before_results = run_inference(model, tokenizer, TEST_PROMPTS, cfg.model.generation)
        save_results(before_results, before_path)
    else:
        print("\n[2/5] Skipping before-training inference.")

    # ── 3. Train ─────────────────────────────────────────────────────────────
    if not args.skip_training:
        print("\n[3/5] Loading dataset ...")
        train_ds, val_ds = load_alpaca(
            train_size=cfg.training.train_size,
            val_size=int(cfg.training.train_size * cfg.training.eval_fraction),
        )

        print("\n[4/5] Training ...")
        trainer = build_sft_trainer(
            model, tokenizer, train_ds, val_ds, cfg.lora, cfg.training, adapter_out
        )
        trainer.train()
        trainer.save_model(adapter_out)
        print(f"Adapter saved → {adapter_out}")
    else:
        print("\n[3/5] Skipping training.")
        adapter_out = args.adapter_path or adapter_out

    # ── 4. After-training inference ───────────────────────────────────────────
    print("\n[4/5] After-training inference ...")
    from peft import PeftModel

    model.load_adapter(adapter_out)
    after_results = run_inference(model, tokenizer, TEST_PROMPTS, cfg.model.generation)
    save_results(after_results, after_path)

    # ── 5. Compare & evaluate ─────────────────────────────────────────────────
    print("\n[5/5] Comparison:")
    if Path(before_path).exists():
        print_comparison(before_path, after_path)
    evaluate_and_print(before_path, after_path)


if __name__ == "__main__":
    main()
