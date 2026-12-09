"""Learning: insight extraction from mismatches (Sec. 5.2, Appendix A.4).

The record of a failed ranking holds the agent's own view, the top N_ABOVE counterparts ranked above the
realized one, the realized one, the N_BELOW just below it (utility ranks under L_{t-1}; scores, evidence
and as-of record of each) and the per-dimension gap between the mean score of all of M(x) and y*; this
record and the verification record round a seeker's salary to the nearest 1,000. The extractor sees it
with the industry's current insights and returns ADD operations; code validates each scope
(scope.validate), pins the industry to I(x), sets the provenance and id, and drops repeats within a round.
Theory anchoring and the guardrail are stated in the prompt and not re-checked by code.
"""
import json
import math

from .features import as_int, as_salary
from .library import Insight, insight_id
from .llm import parse_json, pmap
from .prompts import AXES, EXAMPLE_APP, EXTRACT_PROMPT, SIDE_WORDS, fill, naics_label
from .scope import validate

N_ABOVE, N_BELOW, MAX_OPS = 3, 2, 3
TEXT = ("claim", "mechanism", "condition_text", "inapplicability")


def window(order, gt):
    """(top min(N_ABOVE, pos) of the ranking, pos of y*, the N_BELOW just below y*)."""
    pos = order.index(gt)
    return order[:min(N_ABOVE, pos)], pos, order[pos + 1:pos + 1 + N_BELOW]


def rounded(view):
    """A view as the learning and verification records show it: a seeker's salary rounded to the nearest 1,000
    (half up)."""
    if "salary" not in view:
        return view
    x = as_salary(view["salary"])
    return {**view, "salary": None if x is None else 1000 * math.floor(x / 1000 + 0.5)}


def item(case, y):
    tr = case.trace
    out = {"rank": case.order.index(y) + 1, "id": y, "scores": dict(zip(AXES[tr["side"]], tr["scores"][y]))}
    if tr["rationale"].get(y):
        out["rationale"] = tr["rationale"][y]
    out["record"] = rounded(case.cps[y])
    return out


def record(case):
    """The complete record of one ranking (the {case} of the extraction prompt)."""
    tr, order = case.trace, case.order
    above, pos, below = window(order, tr["gt"])
    gaps = {}
    for d, axis in enumerate(AXES[tr["side"]]):
        s_gt, vals = tr["scores"][tr["gt"]][d], [tr["scores"][y][d] for y in order[:pos]]
        vals = [v for v in vals if v is not None]
        gaps[axis] = round(math.fsum(vals) / len(vals) - s_gt, 2) if vals and s_gt is not None else None
    return {SIDE_WORDS[tr["side"]]["fixed_key"]: rounded(case.agent),
            "ranked_above_the_real_hire": [item(case, y) for y in above],
            "the_real_hire": item(case, tr["gt"]),
            "ranked_just_below_the_real_hire": [item(case, y) for y in below],
            "axis_score_gaps": dict(sorted(gaps.items(), key=lambda kv: (kv[1] is None, -(kv[1] or 0.0))))}


def prompt(case, lib):
    tr, side = case.trace, case.trace["side"]
    above, pos, below = window(case.order, tr["gt"])
    current = sorted((i for i in lib.insights if i.general or i.industry == tr["industry"]),
                     key=lambda i: (not i.general, i.id))
    lines = [json.dumps({"id": i.id, "taxonomy_l1": i.taxonomy_l1, "taxonomy_l2": i.taxonomy_l2,
                         "claim": i.claim, "applicability": i.applicability}) for i in current]
    return fill(EXTRACT_PROMPT, **SIDE_WORDS[side], mm_id=tr["call"], naics=tr["industry"],
                naics_label=naics_label(tr["industry"]), n_above=len(above), n_above_total=pos,
                gt_rank=pos + 1, pool_n=len(case.order), n_below=len(below),
                n_below_total=len(case.order) - pos - 1, case=json.dumps(record(case), indent=1),
                library="\n".join(lines) or "(empty)", taxonomy=json.dumps(AXES[side], indent=1),
                example_app=json.dumps(EXAMPLE_APP[side]))


def text(v):
    return " ".join(v.split()) if isinstance(v, str) else ""


def sub_label(v):
    """taxonomy_l2: the LLM's sub-label in lowercase, or None."""
    return text(v).lower() or None


def _insight(op, case, t, n_above):
    """The insight of one ADD operation, or None if it is invalid."""
    d = op.get("insight") if isinstance(op, dict) and str(op.get("op", "")).strip().upper() == "ADD" else None
    side = case.trace["side"]
    if not isinstance(d, dict) or d.get("taxonomy_l1") not in AXES[side]:
        return None
    rule = {f: text(d.get(f)) for f in TEXT}
    app = validate(d.get("applicability"), side)
    if not rule["claim"] or not rule["mechanism"] or app is None:
        return None
    n = max(0, min(as_int(d.get("n_support_in_call")) or 0, n_above))
    industry, evidence = case.trace["industry"], [case.trace["call"]]
    return Insight(insight_id(side, t, industry, AXES[side].index(d["taxonomy_l1"]), rule, app, evidence),
                   side, industry, d["taxonomy_l1"], sub_label(d.get("taxonomy_l2")), **rule, applicability=app,
                   evidence=evidence, n_support_in_call=n, evidence_strength="recurring" if n >= 2 else "single",
                   round_created=t, round_updated=t, op="extract")


def extract(mismatches, lib, t, llm, workers=16):
    """New insights of round t from the mismatch cases (each with its order under L_{t-1})."""
    replies = pmap(lambda c: llm(prompt(c, lib)), mismatches, workers)
    out, seen = [], set()
    for case, reply in zip(mismatches, replies):
        n_above = len(window(case.order, case.trace["gt"])[0])
        for op in (parse_json(reply, "array") or [])[:MAX_OPS]:
            ins = _insight(op, case, t, n_above)
            key = ins and (ins.industry, ins.taxonomy_l1, json.dumps(ins.applicability, sort_keys=True), ins.claim)
            if ins and key not in seen:
                seen.add(key)
                out.append(ins)
    return out
