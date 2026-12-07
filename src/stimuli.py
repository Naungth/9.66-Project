"""Load Model Olympics stimuli (Wong et al., 2025) and build new-consideration variants.

Three conditions:
  explicit : Exp. 1 vignettes, detailed background stated.
  implicit : Exp. 2 vignettes, background left implicit.
  novel    : implicit vignettes extended with new considerations (injury before a
             match, fatigue / cold hands during a match), following the Exp. 3 format.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "external" / "msa-data" / "model-olympics-human-experiment"

ORDINALS = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh"]
SPORT_OF_PREFIX = {"tug-of-war": "tug-of-war", "canoe-race": "canoe", "biathalon": "biathlon"}
EVENT_WORD = {"tug-of-war": "match", "canoe": "race", "biathlon": "round"}

OUTCOME_RE = re.compile(
    r"^In the (\w+) (match|race|round), (.+?) (beat|lost to) (.+?)\.\s*$")
RANK_RE = re.compile(r"where do you think (\w+) ranks in terms of intrinsic strength")
LATENT_RE = re.compile(
    r"how (?:much effort|accurate) do you think (\w+) (?:put into|was at shooting in) the (\w+) (?:match|race|round)")
NEWMATCH_RE = re.compile(r"between (.+?) \(Team 1\) and (.+?) \(Team 2\)")


def _names(s: str) -> list[str]:
    return [n.strip().lower() for n in re.split(r",| and ", s) if n.strip()]


@dataclass
class Query:
    idx: int            # 1-based
    text: str
    kind: str           # rank | effort | accuracy | win
    athlete: str | None = None
    match: int | None = None
    team1: list[str] | None = None
    team2: list[str] | None = None


@dataclass
class Scenario:
    id: str             # e.g. explicit/tug-of-war_effort_team-explain-away-11-...
    condition: str      # explicit | implicit | novel
    sport: str          # tug-of-war | canoe | biathlon
    pattern: str        # e.g. explain-away-11
    background: str
    conditions: list[str]
    outcomes: list[dict]          # {match, team1, team2, team1_won}
    considerations: list[dict] = field(default_factory=list)  # {type, athlete, match, text}
    queries: list[Query] = field(default_factory=list)
    text: str = ""

    @property
    def event(self) -> str:
        return EVENT_WORD[self.sport]

    def to_json(self):
        d = asdict(self)
        return d


def _pattern_from_name(stem: str) -> str:
    m = re.search(r"_team-(.+?)-dec_", stem)
    return m.group(1)


def parse_scenario_text(text: str, sid: str, condition: str, sport: str, pattern: str) -> Scenario:
    bg = text.split("CONDITIONS")[0].replace("BACKGROUND", "").strip()
    cond_block = text.split("CONDITIONS")[1].split("QUERIES")[0]
    q_block = text.split("QUERIES")[1]
    conds = [l.strip() for l in cond_block.strip().splitlines() if l.strip()]
    outcomes = []
    for c in conds:
        m = OUTCOME_RE.match(c)
        if not m:
            continue
        outcomes.append(dict(match=ORDINALS.index(m.group(1)) + 1,
                             team1=_names(m.group(3)), team2=_names(m.group(5)),
                             team1_won=(m.group(4) == "beat")))
    queries = []
    for line in q_block.strip().splitlines():
        line = line.strip()
        m = re.match(r"Query (\d+): (.*)", line)
        if not m:
            continue
        i, q = int(m.group(1)), m.group(2)
        if (r := RANK_RE.search(q)):
            queries.append(Query(i, q, "rank", athlete=r.group(1).lower()))
        elif (r := LATENT_RE.search(q)):
            kind = "accuracy" if "accurate" in q else "effort"
            queries.append(Query(i, q, kind, athlete=r.group(1).lower(),
                                 match=ORDINALS.index(r.group(2)) + 1))
        elif (r := NEWMATCH_RE.search(q)):
            queries.append(Query(i, q, "win", team1=_names(r.group(1)), team2=_names(r.group(2)),
                                 match=len(outcomes) + 1))
        else:
            raise ValueError(f"Unparsed query in {sid}: {q}")
    return Scenario(sid, condition, sport, pattern, bg, conds, outcomes, [], queries, text.strip())


def render(sc: Scenario) -> str:
    lines = ["BACKGROUND", sc.background, "", "CONDITIONS", *sc.conditions, "", "QUERIES",
             *[f"Query {q.idx}: {q.text}" for q in sc.queries]]
    return "\n".join(lines)


def _consideration_texts(sport: str, athlete: str, match: int, ctype: str) -> str:
    A = athlete.capitalize()
    ev = EVENT_WORD[sport]
    o = ORDINALS[match - 1]
    if ctype == "injury":
        part = {"tug-of-war": "a shoulder", "canoe": "a wrist", "biathlon": "a knee"}[sport]
        return f"{A} injured {part} right before the {o} {ev}."
    if ctype == "fatigue":
        if sport == "biathlon":
            return f"{A}'s hands were numb from the cold during the {o} {ev}."
        return f"{A} was feeling very fatigued during the {o} {ev}."
    raise ValueError(ctype)


def make_novel(base: Scenario) -> Scenario:
    """Add two new considerations to an implicit-background vignette.

    injury : the Query-1 athlete is injured right before the match asked about in Query 4.
    fatigue: the Query-3 athlete is fatigued (cold hands for biathlon) during the match
             asked about in Query 6.
    """
    q = {qq.idx: qq for qq in base.queries}
    plays = lambda a, m: any(o["match"] == m and (a in o["team1"] or a in o["team2"]) for o in base.outcomes)
    cons = []
    a1, m4 = q[1].athlete, q[4].match
    assert q[4].athlete == a1 and plays(a1, m4), base.id
    cons.append(dict(type="injury", athlete=a1, match=m4,
                     text=_consideration_texts(base.sport, a1, m4, "injury")))
    a3, m6 = q[3].athlete, q[6].match
    assert q[6].athlete == a3 and plays(a3, m6), base.id
    cons.append(dict(type="fatigue", athlete=a3, match=m6,
                     text=_consideration_texts(base.sport, a3, m6, "fatigue")))
    sc = Scenario(base.id.replace("implicit/", "novel/").replace("_implicit_", "_novel_"),
                  "novel", base.sport, base.pattern, base.background,
                  base.conditions + [c["text"] for c in cons], base.outcomes, cons,
                  base.queries)
    sc.text = render(sc)
    return sc


def load_all() -> list[Scenario]:
    out = []
    for cond, exp in [("explicit", "e1"), ("implicit", "e2")]:
        for f in sorted((DATA / exp / "scenarios").glob("*.txt")):
            sport = SPORT_OF_PREFIX[f.stem.split("_")[0]]
            sc = parse_scenario_text(f.read_text(), f"{cond}/{f.stem}", cond, sport,
                                     _pattern_from_name(f.stem))
            out.append(sc)
    out += [make_novel(s) for s in out if s.condition == "implicit"]
    return out


def by_id() -> dict[str, Scenario]:
    return {s.id: s for s in load_all()}


if __name__ == "__main__":
    scs = load_all()
    from collections import Counter
    print(len(scs), Counter(s.condition for s in scs), Counter(s.sport for s in scs))
    print(len({s.pattern for s in scs}), "patterns:", sorted({s.pattern for s in scs}))
    for s in scs:
        assert len(s.queries) == 8, s.id
        assert len(s.outcomes) == len([c for c in s.conditions if c.startswith("In the")]), s.id
    print(render([s for s in scs if s.condition == "novel"][5]))
    (ROOT / "data").mkdir(exist_ok=True)
    json.dump([s.to_json() for s in scs], open(ROOT / "data" / "stimuli.json", "w"), indent=1)
