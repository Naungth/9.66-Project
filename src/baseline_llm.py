"""Plain-LLM baseline (authors' LM-only prompt): the LM answers every query directly,
giving 5 judgments on the 0-100 scale per query (multi-click paradigm).

Modes: direct (3 simulated participants) and cot (1 participant, chain of thought).
"""
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import llm
import stimuli

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / ("llm_baseline.json" if llm.DEFAULT_MODEL == "opus" else f"llm_baseline_{llm.DEFAULT_MODEL}.json")
TEMPLATE = (ROOT / "external/msa-data/lm-only-baseline-prompts/lm-only-baseline-prompt").read_text()
WALK = (ROOT / "external/msa-data/model-olympics-human-experiment/e1/initial-sport-walkthrough-backgrounds.txt").read_text()
WALK_TAG = {"tug-of-war": "TUG-OF-WAR", "canoe": "CANOE-RACING", "biathlon": "BIATHALON"}

INSTRUCTIONS = ("In this experiment you will read about athletes competing in a sports tournament, "
                "and answer questions about the athletes and the matches. For each question, give 5 "
                "different answers on the scale shown, reflecting your uncertainty: if you are sure, "
                "your answers can be close together; if you are unsure, spread them out.")


def scale_text(q: stimuli.Query) -> str:
    if q.kind == "rank":
        return f"{q.text}\n0 = Better than 0 athletes\n25 = Better than 25 athletes\n50 = Better than 50 athletes\n75 = Better than 75 athletes\n100 = Better than 100 athletes"
    if q.kind == "effort":
        return f"{q.text}\n0 = No effort at all\n50 = Half of maximum effort\n100 = Maximum effort"
    if q.kind == "accuracy":
        return f"{q.text}\n0 = Zero accuracy\n50 = Hit half of the targets\n100 = Perfect accuracy"
    return (f"{q.text}\n0 = Team 1 would definitely win, by a lot\n25 = Team 1 would probably win\n"
            f"50 = Even match\n75 = Team 2 would probably win\n100 = Team 2 would definitely win, by a lot")


def prompt(sc: stimuli.Scenario, cot: bool) -> str:
    domain = ""
    if sc.condition == "explicit":
        tag = WALK_TAG[sc.sport]
        domain = WALK.split(f"<{tag}>")[1].strip()
    seen, scales = set(), []
    for q in sc.queries:
        key = (q.kind,)
        if key not in seen:
            seen.add(key)
            scales.append(scale_text(q))
    head, tail = TEMPLATE.split("# Example scale shown below.")
    tail = tail.split("***", 2)[2]  # drop example scale block
    p = (head.replace("[Insert Experiment Instructions]", INSTRUCTIONS)
         .replace("[Insert Domain background Information]", domain)
         + "\n***\n" + "\n***\n".join(scales) + "\n***" + tail)
    body = sc.text.split("QUERIES")[0].strip()
    qs = "\n".join(f"Query {q.idx}: {q.text}" for q in sc.queries)
    p = p.replace("[Insert Scenario]", body).replace("[Insert 8 Questions]", qs)
    p = p.split("#If using Chain-of-Thought:")[0]
    if cot:
        p += "\nYou may first write out your thoughts and then provide your responses. End with the JSON object."
    else:
        p += "\nRespond with the JSON object only."
    return p


def parse_answer(text: str, sc) -> dict:
    m = re.findall(r"\{[^{}]*\"query1\"[^{}]*\}", text, re.S)
    if not m:
        raise ValueError("no json")
    d = json.loads(m[-1])
    out = {}
    for q in sc.queries:
        v = [float(x) for x in d[f"query{q.idx}"]]
        assert len(v) >= 1 and all(0 <= x <= 100 for x in v)
        out[f"query{q.idx}"] = v
    return out


def run_one(sc, mode, rep):
    for t in range(3):
        txt = llm.complete(prompt(sc, mode == "cot"), "", tag=f"lm-{mode}-{rep}-{t}")
        try:
            return parse_answer(txt, sc)
        except Exception as e:  # noqa: BLE001
            print("baseline parse fail", sc.id, e, flush=True)
    return None


def main(workers=4):
    scs = stimuli.load_all()
    res = json.load(open(OUT)) if OUT.exists() else {}
    jobs = [(sc, mode, r) for sc in scs for mode, n in [("direct", 3), ("cot", 1)] for r in range(n)
            if f"{mode}|{r}" not in res.get(sc.id, {})]
    lock = threading.Lock()

    def go(j):
        sc, mode, r = j
        a = run_one(sc, mode, r)
        with lock:
            res.setdefault(sc.id, {})[f"{mode}|{r}"] = a
            json.dump(res, open(OUT, "w"))
            print(sc.id, mode, r, "ok" if a else "FAIL", flush=True)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(go, jobs))


if __name__ == "__main__":
    main()
