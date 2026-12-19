"""Shared training utilities: seeding, EMA, checkpointing, device selection."""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def configure_threads(threads: int | None = None) -> int:
    """Tell torch how many CPU threads to use.

    torch defaults to one thread unless it is told otherwise, which leaves
    most of the machine idle. On the two-core development box that is nearly
    a factor of two of training throughput left on the table. The count can be
    overridden with `GENYX_THREADS`; otherwise it follows the number of cores.
    """

    if threads is None:
        override = os.environ.get("GENYX_THREADS") or os.environ.get("GENYX_THREADS")
        if override:
            threads = int(override)
        else:
            threads = os.cpu_count() or 1
    threads = max(1, int(threads))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(max(1, threads // 2))
    except RuntimeError:
        # The inter-op pool can only be set once, before any parallel work.
        # A second call (or an import order that already did) is harmless.
        pass
    return threads


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    configure_threads()


def pick_device(requested: str = "auto") -> torch.device:
    """Resolve a device string, falling back to CPU when CUDA is absent."""

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested)


class autocast:
    """`torch.autocast` when the device is CUDA and AMP is enabled, else a no-op.

    Mixed precision roughly doubles the speed on a T4, which is what makes a
    free GPU session long enough to actually train the model.
    """

    def __init__(self, device: torch.device, enabled: bool = False):
        self.enabled = bool(enabled) and device.type == "cuda"
        self._context = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if self.enabled
            else nullcontext()
        )

    def __enter__(self):
        return self._context.__enter__()

    def __exit__(self, *exc_info):
        return self._context.__exit__(*exc_info)


def make_scaler(device: torch.device, enabled: bool = False):
    """A gradient scaler for AMP; a disabled one on CPU."""

    if enabled and device.type == "cuda":
        return torch.amp.GradScaler("cuda")
    return torch.amp.GradScaler("cuda", enabled=False)


class EMA:
    """Exponential moving average of model weights.

    EMA weights are what you sample from — they are noticeably smoother than
    the raw weights and are the difference between a noisy model and a usable
    one, especially at small scale where every step matters.

    The decay is warmed up: a fixed decay of 0.999 leaves ~45 % of the random
    initialisation in the average after only 800 steps, which is enough to
    turn a good decoder into coloured noise. Ramping the decay in
    (`(1 + step) / (10 + step)`, the usual schedule) keeps the average close to
    the recent weights while the run is short and settles to `decay` later.
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.steps = 0
        self.shadow = {
            k: v.detach().clone().float() for k, v in model.state_dict().items()
        }

    def current_decay(self) -> float:
        """The decay for the current step, warmed up from a low value."""

        return min(self.decay, (1.0 + self.steps) / (10.0 + self.steps))

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        decay = self.current_decay()
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(decay).add_(v.detach().float(), alpha=1 - decay)
            else:
                self.shadow[k].copy_(v.detach())
        self.steps += 1

    def state_dict(self) -> dict:
        return {"shadow": self.shadow, "steps": self.steps, "decay": self.decay}

    def load_state_dict(self, state: dict) -> None:
        if "shadow" in state:
            self.shadow = {k: v.clone() for k, v in state["shadow"].items()}
            self.steps = int(state.get("steps", 0))
            self.decay = float(state.get("decay", self.decay))
        else:
            # A checkpoint written before the warmup schedule: the average is
            # unknown, so it is treated as unusable rather than silently mixed
            # with the random initialisation.
            self.shadow = {k: v.clone() for k, v in state.items()}
            self.steps = 0


def free_disk_gb(path: str | Path) -> float:
    """Free space on the filesystem that holds `path`."""

    probe = Path(path)
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return usage.free / 1e9


def check_disk_headroom(path: str | Path, required_gb: float = 1.5) -> float:
    """Refuse to write a checkpoint that would fill the disk.

    A full disk once truncated a long-running decoder to a zero-byte file.
    Raising here keeps the previous checkpoint intact and says why.
    """

    free = free_disk_gb(path)
    if free < required_gb:
        raise OSError(
            f"only {free:.1f} GB free on the filesystem holding {path}; "
            f"refusing to write a checkpoint that would fill the disk"
        )
    return free


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    ema: EMA | None = None,
    optimizer: torch.optim.AdamW | None = None,
    step: int = 0,
    config: dict | None = None,
) -> None:
    """Write a checkpoint atomically.

    The write goes to a temporary file in the same directory and is renamed
    into place. A crash or a full disk during the write therefore leaves the
    *previous* checkpoint intact instead of replacing it with a truncated
    file — which is exactly how a long CPU run lost its decoder once.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "step": step,
        "config": config or {},
    }
    if ema is not None:
        payload["ema"] = ema.state_dict()
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()

    temporary = path.with_name(path.name + ".tmp")
    try:
        check_disk_headroom(path)
        torch.save(payload, temporary)
        os.replace(temporary, path)
    except OSError as error:
        temporary.unlink(missing_ok=True)
        raise OSError(
            f"could not write the checkpoint to {path} "
            f"({free_disk_gb(path):.1f} GB free): {error}"
        ) from error


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    ema: EMA | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> int:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    # `strict=False` keeps older checkpoints loadable after the architecture
    # gains or loses a parameter; anything genuinely missing is reported.
    result = model.load_state_dict(payload["model"], strict=False)
    if result.missing_keys:
        print(f"[genyx] checkpoint {path} is missing keys: {result.missing_keys}")
    if result.unexpected_keys:
        print(f"[genyx] checkpoint {path} has unused keys: {result.unexpected_keys}")
    if ema is not None and "ema" in payload:
        ema.load_state_dict(payload["ema"])
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    return int(payload.get("step", 0))


def warmup_lr(step: int, base_lr: float, warmup_steps: int) -> float:
    """Linear warmup then constant (a cosine decay is added when a GPU is in play)."""

    if warmup_steps <= 0:
        return base_lr
    if step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    return base_lr


def cosine_lr(step: int, base_lr: float, warmup_steps: int, max_steps: int, min_lr: float = 0.0) -> float:
    """Warmup followed by cosine decay to `min_lr` at `max_steps`.

    A long CPU run needs the decay: a constant learning rate keeps bouncing
    the weights around and the final reconstruction stays soft.
    """

    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * (step + 1) / warmup_steps
    if max_steps <= warmup_steps:
        return base_lr
    progress = min(max((step - warmup_steps) / (max_steps - warmup_steps), 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + (base_lr - min_lr) * cosine


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


class Timer:
    def __init__(self) -> None:
        self.start = time.time()

    @property
    def elapsed(self) -> float:
        return time.time() - self.start


def format_metrics(metrics: dict[str, float]) -> str:
    return " ".join(f"{k}={v:.4f}" for k, v in metrics.items())


def write_jsonl(path: str | Path, record: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps(record) + "\n")
