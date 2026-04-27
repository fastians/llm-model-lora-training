"""Thin logging wrapper: TensorBoard always on, wandb optional."""

import os
from pathlib import Path
from typing import Any


class TrainingLogger:
    def __init__(self, log_dir: str, run_name: str, config: dict[str, Any] | None = None):
        self._tb = None
        self._wandb = None

        tb_dir = Path(log_dir) / "tensorboard" / run_name
        tb_dir.mkdir(parents=True, exist_ok=True)
        try:
            from torch.utils.tensorboard import SummaryWriter
            self._tb = SummaryWriter(str(tb_dir))
            print(f"TensorBoard → {tb_dir}  (run: tensorboard --logdir {log_dir}/tensorboard)")
        except ImportError:
            print("tensorboard not installed — skipping TB logging")

        if os.getenv("WANDB_API_KEY"):
            try:
                import wandb
                self._wandb = wandb.init(
                    project="qwen2-lora-training",
                    name=run_name,
                    config=config or {},
                    sync_tensorboard=self._tb is not None,
                )
                print(f"wandb → {self._wandb.url}")
            except ImportError:
                print("wandb not installed — skipping wandb logging")

    def log(self, step: int, metrics: dict[str, float]) -> None:
        if self._tb:
            for k, v in metrics.items():
                self._tb.add_scalar(k, v, step)
        if self._wandb:
            self._wandb.log({**metrics, "step": step})

    def finish(self) -> None:
        if self._tb:
            self._tb.close()
        if self._wandb:
            self._wandb.finish()
