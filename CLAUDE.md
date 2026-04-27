# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Common Commands

```bash
make install        # install dependencies
make data           # download & prepare Alpaca 1k subset
make train          # full pipeline: before → train → after → compare
make train-fast     # same, skip before-training inference
make resume         # re-run after-inference on an existing adapter
make evaluate       # ROUGE table from saved JSON results
make compare        # side-by-side before/after responses
make tensorboard    # launch TensorBoard on port 6006
make clean          # remove outputs (keeps directory structure)
make install-qlora  # add bitsandbytes (only needed when mode: qlora)
```

Underlying CLI (used by Makefile):
```bash
python src/train.py [--skip-before] [--skip-training] [--adapter-path PATH]
./scripts/train.sh          # AWS / local GPU wrapper
```

## Architecture

The pipeline has five stages that run in sequence:

```
configs/*.yaml
      │
      ▼
src/utils/config.py          load_all_configs() → SimpleNamespace (model, lora, training)
      │
      ▼
src/utils/environment.py     get_env_config() → EnvConfig (paths, batch_size per environment)
      │
      ├──► src/inference.py   run_inference()   before training → outputs/before_training.json
      │
      ├──► src/dataset/loader.py  load_alpaca() → (train_ds, val_ds) with 'text' column
      │
      ├──► src/trainer/trainer.py
      │         build_model_and_tokenizer()  loads Qwen2, applies BitsAndBytes if mode=qlora
      │         build_sft_trainer()          wraps SFTTrainer + LoraConfig
      │         trainer.train()
      │
      ├──► src/inference.py   run_inference()   after training  → outputs/after_training.json
      │
      └──► src/evaluate.py    evaluate_and_print()  ROUGE table
```

`src/train.py` is the CLI entry point that wires all five stages together. The two notebooks (`notebooks/kaggle_training.ipynb`, `notebooks/colab_training.ipynb`) replicate the same stages inline — they are the primary way to run the project.

## Config System

All hyperparameters live in `configs/`. They are loaded into `SimpleNamespace` objects (not dataclasses) via `src/utils/config.py:load_all_configs()`. Nested YAML keys become nested namespaces, e.g. `cfg.model.generation.max_new_tokens`.

**Switching LoRA ↔ QLoRA:** change one field in `configs/lora_config.yaml`:
```yaml
mode: lora    # → qlora  enables 4-bit NF4 via bitsandbytes
```
`src/trainer/trainer.py:build_model_and_tokenizer()` reads `lora_cfg.mode` and conditionally builds a `BitsAndBytesConfig`.

## Environment Detection

`src/utils/environment.py:detect()` returns `"kaggle" | "colab" | "aws" | "local"` and drives output paths and default batch sizes. The notebooks call `get_env_config()` but also set `OUTPUT_DIR` and `HF_CACHE` directly so they are fully self-contained without importing from `src/`.

## Data Format

Every training example is a single string in Qwen2 chat-template format:

```
<|im_start|>system
You are a helpful assistant.<|im_end|>
<|im_start|>user
{instruction}[\n\nInput: {input}]<|im_end|>
<|im_start|>assistant
{output}<|im_end|>
```

`src/dataset/loader.py:format_example()` and the notebooks both use this same format. The dataset column passed to `SFTTrainer` is always `"text"` (set via `training_config.yaml:dataset_text_field`).

## Outputs

| Path | Content |
|------|---------|
| `outputs/before_training.json` | list of `{prompt, response}` from base model |
| `outputs/after_training.json` | same prompts, fine-tuned model responses |
| `outputs/checkpoints/` | LoRA adapter weights saved by SFTTrainer |
| `outputs/logs/tensorboard/` | TensorBoard event files |

On Kaggle everything lands under `/kaggle/working/qwen2-lora/`; on Colab under `/content/drive/MyDrive/lora-training/` (or `/content/lora-training/` if Drive is not mounted).

## Key Constraints

- `model.config.use_cache = False` is required whenever `gradient_checkpointing=True` — do not remove it.
- `tokenizer.padding_side = "right"` is required for Qwen2 causal LM training.
- Qwen2's MLP uses SwiGLU: all three projection layers (`gate_proj`, `up_proj`, `down_proj`) must be in `target_modules` or ~35% of MLP parameters are left frozen.
- `bitsandbytes` is only needed when `mode: qlora`; standard LoRA has no quantization dependency.
