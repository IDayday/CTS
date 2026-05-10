from __future__ import annotations

import json
import os
import random
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def now_str() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


def get_git_commit(cwd: Optional[str | Path] = None) -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return "unknown"


class JsonlLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        ensure_dir(self.path.parent)
        self.f = self.path.open("a", buffering=1)

    def write(self, row: Dict[str, Any]) -> None:
        clean = {}
        for k, v in row.items():
            if isinstance(v, (np.integer, np.floating)):
                clean[k] = v.item()
            elif isinstance(v, np.ndarray):
                clean[k] = v.tolist()
            else:
                clean[k] = v
        self.f.write(json.dumps(clean, ensure_ascii=False) + "\n")

    def close(self) -> None:
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


@contextmanager
def timer(name: str):
    start = time.time()
    yield
    dur = time.time() - start
    print(f"[timer] {name}: {dur:.3f}s", flush=True)


def to_device(x: Any, device: torch.device | str, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    if torch.is_tensor(x):
        return x.to(device=device, dtype=dtype if dtype is not None else x.dtype)
    return torch.as_tensor(x, device=device, dtype=dtype if dtype is not None else torch.float32)


def detach_np(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().numpy()


def polyak_update(source: torch.nn.Module, target: torch.nn.Module, tau: float) -> None:
    with torch.no_grad():
        for p, p_targ in zip(source.parameters(), target.parameters()):
            p_targ.data.mul_(1.0 - tau).add_(p.data, alpha=tau)


def hard_update(source: torch.nn.Module, target: torch.nn.Module) -> None:
    target.load_state_dict(source.state_dict())


def safe_mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    if len(xs) == 0:
        return float("nan")
    return float(np.mean(xs))


def atomic_torch_save(obj: Any, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json_dump(obj: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def parse_int_list(text: str | None) -> list[int] | None:
    if text is None or text == "":
        return None
    return [int(x) for x in text.split(",") if x.strip()]
