.DEFAULT_GOAL := help
PYTHON        := python
ADAPTER_PATH  := ./outputs/checkpoints

# ── Help ─────────────────────────────────────────────────────────────────────

.PHONY: help
help:
	@echo ""
	@echo "  Qwen2-0.5B LoRA Fine-Tuning"
	@echo "  ════════════════════════════"
	@echo ""
	@echo "  Setup"
	@echo "    make install          Install core dependencies"
	@echo "    make install-qlora    Install + bitsandbytes (needed for QLoRA mode)"
	@echo "    make data             Download & prepare Alpaca 1k subset"
	@echo ""
	@echo "  Training"
	@echo "    make train            Full pipeline: before → train → after → compare"
	@echo "    make train-fast       Same, but skip before-training inference"
	@echo "    make resume           Skip training, re-run after-inference on saved adapter"
	@echo ""
	@echo "  Evaluation"
	@echo "    make evaluate         Print ROUGE table from saved JSON results"
	@echo "    make compare          Print side-by-side before/after responses"
	@echo "    make tensorboard      Launch TensorBoard (port 6006)"
	@echo ""
	@echo "  Housekeeping"
	@echo "    make clean            Remove outputs (checkpoints, logs, JSON results)"
	@echo "    make clean-cache      Remove HuggingFace model cache"
	@echo ""

# ── Setup ────────────────────────────────────────────────────────────────────

.PHONY: install
install:
	pip install -r requirements.txt

.PHONY: install-qlora
install-qlora:
	pip install -r requirements.txt
	pip install bitsandbytes>=0.42.0

.PHONY: data
data:
	$(PYTHON) data/scripts/prepare_dataset.py --train-size 1000 --val-size 100

# ── Training ─────────────────────────────────────────────────────────────────

.PHONY: train
train:
	$(PYTHON) src/train.py --config-dir configs

.PHONY: train-fast
train-fast:
	$(PYTHON) src/train.py --config-dir configs --skip-before

.PHONY: resume
resume:
	$(PYTHON) src/train.py --config-dir configs --skip-training --adapter-path $(ADAPTER_PATH)

# ── Evaluation ───────────────────────────────────────────────────────────────

.PHONY: evaluate
evaluate:
	$(PYTHON) -c "\
from src.evaluate import evaluate_and_print; \
evaluate_and_print('outputs/before_training.json', 'outputs/after_training.json')"

.PHONY: compare
compare:
	$(PYTHON) -c "\
from src.inference import print_comparison; \
print_comparison('outputs/before_training.json', 'outputs/after_training.json')"

.PHONY: tensorboard
tensorboard:
	tensorboard --logdir outputs/logs/tensorboard --port 6006

# ── Housekeeping ─────────────────────────────────────────────────────────────

.PHONY: clean
clean:
	rm -rf outputs/checkpoints outputs/merged_model outputs/logs \
	       outputs/before_training.json outputs/after_training.json
	mkdir -p outputs/checkpoints outputs/logs outputs/merged_model

.PHONY: clean-cache
clean-cache:
	rm -rf hf_cache ~/.cache/huggingface/hub/models--Qwen--Qwen2-0.5B-Instruct
