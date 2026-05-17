"""
Utilities: config loading, seeding, checkpoint save/load, logging helpers.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML config file as a dict."""
    path = Path(path)
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def save_config(cfg: Dict[str, Any], path: str | Path) -> None:
    """Save a config dict as YAML (useful for logging actual used config)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """Set all RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
def get_device(prefer: Optional[str] = None) -> torch.device:
    """Return the best available device.
    prefer: 'cuda', 'mps', 'cpu', or None for auto.

    NOTE: We intentionally SKIP MPS in auto-select because PyTorch's MPS
    backend does not support Conv3D (as of torch 2.2) nor `aten::mean.dim`
    on 5D tensors. Pass prefer='mps' explicitly if you know your ops work.
    """
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Results directory
# ---------------------------------------------------------------------------
def make_result_dir(root: str | Path, exp_name: str,
                    overwrite: bool = False) -> Path:
    """Create a results/<exp_name>/ directory. Returns its Path."""
    root = Path(root)
    result_dir = root / exp_name
    result_dir.mkdir(parents=True, exist_ok=overwrite)
    (result_dir / "checkpoints").mkdir(exist_ok=True)
    (result_dir / "logs").mkdir(exist_ok=True)
    return result_dir


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
def save_checkpoint(path: str | Path, epoch: int, model: torch.nn.Module,
                    optimizer: Optional[torch.optim.Optimizer] = None,
                    scheduler=None, extra: Optional[Dict[str, Any]] = None) -> None:
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(path: str | Path, model: torch.nn.Module,
                    optimizer: Optional[torch.optim.Optimizer] = None,
                    scheduler=None, map_location: Any = "cpu") -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=map_location)
    model.load_state_dict(ckpt["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
    return ckpt


# ---------------------------------------------------------------------------
# JSON metrics log
# ---------------------------------------------------------------------------
def append_jsonl(path: str | Path, record: Dict[str, Any]) -> None:
    """Append one JSON record per line (JSONL format)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def dump_json(path: str | Path, data: Dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
