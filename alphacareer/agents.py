"""The employer and seeker agents f_m of Eq. 1 (Sec. 4.2, Appendix A.1-A.2): one LLM call scores the whole pool
on the six dimensions, ranks it holistically and gives evidence for its top five. The reply becomes a
decision trace {"call", "side", "sid", "agent", "industry", "gt", "cands", "scores", "rationale"}: cands =
the ranked pool members (first occurrence) in holistic order, so h(y) = 1 + cands.index(y); scores rounded
half up and clipped to 0..10 (missing -> None); rationales for ranked ids. A call whose ranking omits y*
or ranks fewer than two counterparts gives no trace and is skipped for training and evaluation.
"""
import json
import math

from .features import num
from .llm import parse_json, pmap
from .prompts import AXES, EMPLOYER_PROMPT, SEEKER_PROMPT, fill

RANK_KEY = {"employer": "ranked_uids", "seeker": "ranked_job_keys"}


def render(call, market):
    """The Appendix A.1 / A.2 prompt of one agent: its own side, its observations and its pool, as JSON."""
    own, pool = market.shown(call)
    obs = market.observations(call)
    peers = json.dumps(obs, indent=2) if obs else "None"
    if call["side"] == "employer":
        return fill(EMPLOYER_PROMPT, n=len(pool), jd=json.dumps(own, indent=2), peers_block=peers,
                    applicants=json.dumps(pool, indent=2))
    return fill(SEEKER_PROMPT, n=len(pool), profile=json.dumps(own, indent=2), peers_block=peers,
                jds=json.dumps(pool, indent=2))


def _score(v):
    x = num(v)
    return None if x is None else min(10, max(0, math.floor(x + 0.5)))


def _axis_value(entry, axis):
    if axis in entry:
        return entry[axis]
    norm = lambda s: " ".join(str(s).lower().replace("/", " / ").split())
    return next((v for k, v in entry.items() if norm(k) == norm(axis)), None)


def parse(text, call):
    """The trace of one agent reply, or None when y* is not ranked or fewer than two are."""
    r = parse_json(text, "object") or {}
    pool, cands = set(call["pool"]), []
    ranked = r.get(RANK_KEY[call["side"]])
    for x in ranked if isinstance(ranked, list) else []:
        x = str(x).strip()
        if x in pool and x not in cands:
            cands.append(x)
    if call["gt"] not in cands or len(cands) < 2:
        return None
    scores = {str(k).strip(): v for k, v in r["scores"].items()} if isinstance(r.get("scores"), dict) else {}
    notes = r.get("rationale_top5") if isinstance(r.get("rationale_top5"), dict) else {}
    notes = {str(k).strip(): v.strip() for k, v in notes.items() if isinstance(v, str) and v.strip()}
    row = lambda e: [_score(_axis_value(e, a)) for a in AXES[call["side"]]] if isinstance(e, dict) else [None] * 6
    return {**{k: call[k] for k in ("call", "side", "sid", "agent", "industry", "gt")}, "cands": cands,
            "scores": {c: row(scores.get(c)) for c in cands},
            "rationale": {c: notes[c] for c in cands if c in notes}}


def run(calls, market, llm, workers=16):
    """Algorithm 1, line 1, for every call: the traces (None where the reply is unusable)."""
    texts = pmap(lambda c: llm(render(c, market)), calls, workers)
    return [parse(t, c) for t, c in zip(texts, calls)]
