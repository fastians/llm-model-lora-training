# Qwen2-0.5B-Instruct — LoRA Fine-Tuning

A learning project to fine-tune **Qwen2-0.5B-Instruct** with **LoRA** on Stanford Alpaca and compare model behavior before and after training.

## Quick Start

### On Kaggle (recommended)
1. Create a new notebook → upload `notebooks/kaggle_training.ipynb`
2. Set Accelerator to **GPU T4 x2**
3. Run all cells top-to-bottom

### On Google Colab
1. Upload `notebooks/colab_training.ipynb`
2. Set Runtime → **T4 GPU**
3. Run all cells — it will mount your Google Drive automatically

### On AWS EC2 (GPU instance)
```bash
git clone <this-repo>
cd llm-lora-training
cp .env.example .env          # add your HF_TOKEN if needed
pip install -r requirements.txt
./scripts/train.sh
```

## Project Structure

```
├── configs/           YAML configs for model, LoRA, training
├── data/
│   ├── raw/           5-row sample for reference
│   └── scripts/       prepare_dataset.py — download Alpaca 1k subset
├── notebooks/
│   ├── kaggle_training.ipynb   ← start here on Kaggle
│   └── colab_training.ipynb    ← start here on Colab
├── src/
│   ├── train.py       CLI entry point
│   ├── inference.py   before/after inference comparison
│   ├── evaluate.py    ROUGE metrics
│   ├── dataset/       Alpaca loader + Qwen2 formatter
│   ├── trainer/       SFTTrainer builder
│   └── utils/         environment detection, config, logging
├── scripts/           shell scripts for AWS
└── docker/            Dockerfile for containerized training
```

## What You Will See

| Step | Output |
|------|--------|
| Before inference | Base model's raw responses to 5 prompts |
| Training | Live loss curve (TensorBoard in notebook) |
| After inference | Fine-tuned responses to same 5 prompts |
| Comparison | Side-by-side diff + ROUGE score table |

## Key Config Files

| File | Purpose |
|------|---------|
| `configs/lora_config.yaml` | LoRA rank, alpha, target layers |
| `configs/training_config.yaml` | learning rate, batch size, epochs |
| `configs/model_config.yaml` | model name, dtype, generation params |

## Switching to QLoRA

In `configs/lora_config.yaml`, change `mode: lora` → `mode: qlora`. This enables 4-bit NF4 quantization via bitsandbytes (saves ~50% VRAM at a small quality cost).

## Dependencies

```
torch, transformers, peft, trl, accelerate, datasets, bitsandbytes, rouge-score, tensorboard
```

Install: `pip install -r requirements.txt`
