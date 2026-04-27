"""Detect the current execution environment and return sensible defaults."""

import os
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class EnvConfig:
    name: str
    output_dir: str
    hf_cache: str
    batch_size: int
    bf16: bool


def detect() -> str:
    """Return one of: kaggle | colab | aws | local."""
    if os.getenv("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    if "google.colab" in sys.modules:
        return "colab"
    if _is_aws():
        return "aws"
    return "local"


def _is_aws() -> bool:
    try:
        import urllib.request
        urllib.request.urlopen(
            "http://169.254.169.254/latest/meta-data/instance-id", timeout=1
        )
        return True
    except Exception:
        return False


def get_env_config() -> EnvConfig:
    env = detect()
    if env == "kaggle":
        return EnvConfig(
            name="kaggle",
            output_dir="/kaggle/working/outputs",
            hf_cache="/kaggle/working/hf_cache",
            batch_size=8,
            bf16=True,
        )
    if env == "colab":
        gdrive = "/content/drive/MyDrive/lora-training"
        return EnvConfig(
            name="colab",
            output_dir=f"{gdrive}/outputs",
            hf_cache=f"{gdrive}/hf_cache",
            batch_size=8,
            bf16=True,
        )
    if env == "aws":
        return EnvConfig(
            name="aws",
            output_dir="./outputs",
            hf_cache=os.getenv("HF_HOME", str(Path.home() / ".cache/huggingface")),
            batch_size=16,
            bf16=True,
        )
    # local fallback
    return EnvConfig(
        name="local",
        output_dir="./outputs",
        hf_cache=os.getenv("HF_HOME", str(Path.home() / ".cache/huggingface")),
        batch_size=2,
        bf16=False,
    )


def setup_hf_cache(cache_dir: str) -> None:
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = cache_dir
    os.environ["HF_HUB_CACHE"] = str(Path(cache_dir) / "hub")
    os.environ["HF_DATASETS_CACHE"] = str(Path(cache_dir) / "datasets")
