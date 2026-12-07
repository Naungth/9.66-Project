"""Run WebPPL programs in a subprocess and summarise posterior results."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEBPPL = str(ROOT / "node_modules" / ".bin" / "webppl")


class WebPPLError(RuntimeError):
    pass


def run(code: str, timeout: float = 180, seed: int | None = None) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".wppl", delete=False, dir=ROOT / "tmp") as f:
        f.write(code)
        path = f.name
    cmd = [WEBPPL, path]
    if seed is not None:
        cmd += ["--random-seed", str(seed)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                           env={**os.environ, "NODE_OPTIONS": "--max-old-space-size=4096"})
    except subprocess.TimeoutExpired:
        raise WebPPLError("timeout")
    finally:
        os.unlink(path)
    for line in p.stdout.splitlines()[::-1]:
        if line.startswith("__RESULT__"):
            return json.loads(line[len("__RESULT__"):])
    err = (p.stderr or p.stdout).strip().splitlines()
    raise WebPPLError("\n".join(err[:6])[:1500] or f"no result (exit {p.returncode})")


def summarise(result: dict) -> dict:
    """{query_k: {mean, sd, samples(list, resampled to 200)}} from weighted support."""
    probs = np.asarray(result["probs"], float)
    probs = probs / probs.sum()
    out = {}
    rng = np.random.default_rng(0)
    for k, vals in result["values"].items():
        v = np.asarray(vals, float)
        mean = float(np.sum(probs * v))
        sd = float(np.sqrt(np.sum(probs * (v - mean) ** 2)))
        idx = rng.choice(len(v), size=200, p=probs)
        out[k] = dict(mean=mean, sd=sd, samples=v[idx].round(3).tolist())
    return out


(ROOT / "tmp").mkdir(exist_ok=True)
