"""Compute reference-model posteriors for every scenario (parallel WebPPL runs)."""
from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import stimuli
import wppl

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = (ROOT / "reference" / "reference_model.wppl").read_text()
OUT = ROOT / "results" / "reference.json"


def spec(sc: stimuli.Scenario) -> dict:
    return dict(sport=sc.sport, outcomes=sc.outcomes, considerations=sc.considerations,
                queries=[asdict(q) for q in sc.queries])


def run_one(sc: stimuli.Scenario, nsamples: int = 3000) -> dict:
    code = f"var SPEC = {json.dumps(spec(sc))};\nvar NSAMPLES = {nsamples};\n" + TEMPLATE
    return wppl.summarise(wppl.run(code, timeout=900, seed=1))


def main(nsamples: int = 3000):
    scs = stimuli.load_all()
    OUT.parent.mkdir(exist_ok=True)
    res = json.load(open(OUT)) if OUT.exists() else {}
    todo = [s for s in scs if s.id not in res]
    with ThreadPoolExecutor(10) as ex:
        for sc, r in zip(todo, ex.map(lambda s: run_one(s, nsamples), todo)):
            res[sc.id] = r
            print(sc.id, {k: round(v["mean"], 1) for k, v in r.items()}, flush=True)
    json.dump(res, open(OUT, "w"))


if __name__ == "__main__":
    main()
