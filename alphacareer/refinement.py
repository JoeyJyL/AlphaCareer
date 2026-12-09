"""Refinement (Sec. 5.3, Appendix A.5-A.6): Consolidation and Verification.

Consolidation runs the consolidation prompt once per taxonomy cell (industry, dimension) that received a
new insight and holds at least two (general insights excluded). Each MERGE / AGGREGATE operation needs
>= 2 known, unused members including a new one. MERGE takes the scope all members share (scope.shared)
and keeps the first existing member's id; AGGREGATE takes the LLM's scope if it is valid and implied by
every member, else the shared one, under a new id. Evidence is united; validity and beta are reset.
Insights no operation uses are kept. Verification judges every non-general insight on up to M of its
applicable rankings of S^(1:t) (each ranked in its own round, the insight's evidence rankings excluded):
a ranking applies when phi_k (under the skill_match of the library being built) is not constant on its
window W(x). It keeps n+ > n- with v_k = (n+ - n-) / (n+ + n-).
"""
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import replace

from .learning import TEXT, item, rounded, sub_label, text, window
from .library import Insight, insight_id, phi, pinned
from .llm import parse_json, pmap
from .prompts import AXES, CONSOLIDATE_PROMPT, SIDE_WORDS, VERIFY_PROMPT, VOCABULARY, fill, naics_label
from .scope import implies, shared, validate

M_VERIFY = 30


def _cell_prompt(industry, l1, existing, new, side):
    entry = lambda label, i: {"id": label, "taxonomy_l2": i.taxonomy_l2, **{f: getattr(i, f) for f in TEXT},
                              "applicability": i.applicability}
    cell = {"existing_rules": [entry(f"E{n}", i) for n, i in enumerate(existing, 1)],
            "new_insights": [entry(f"N{n}", i) for n, i in enumerate(new, 1)]}
    w = SIDE_WORDS[side]
    words = {k: w[k] for k in ("items", "req_prefix", "eff_prefix")}
    return fill(CONSOLIDATE_PROMPT, naics=industry, naics_label=naics_label(industry), l1=l1, **words,
                cell=json.dumps(cell, indent=1), vocabulary=fill(VOCABULARY, naics=industry, **words))


def _combine(kind, members, n_existing, d, t, side):
    """The insight replacing `members` (existing ones first), or None if the operation is skipped."""
    first = members[0]
    rule = {f: text(d.get(f)) for f in TEXT}
    if kind == "MERGE":
        app = validate(shared([m.applicability for m in members], side), side, max_keys=None)
        rule = {f: rule[f] or getattr(first, f) for f in TEXT}
        level2 = sub_label(d.get("taxonomy_l2")) or first.taxonomy_l2
    else:
        app = validate(d.get("applicability"), side, max_keys=None)
        if app is None or not all(implies(m.applicability, app, side) for m in members):
            app = validate(shared([m.applicability for m in members], side), side, max_keys=None)
        level2 = sub_label(d.get("taxonomy_l2"))
    if app is None or not rule["claim"] or not rule["mechanism"]:
        return None
    evidence = sorted({e for m in members for e in m.evidence})
    keep = first if kind == "MERGE" and n_existing else None
    iid = keep.id if keep else insight_id(side, t, first.industry, AXES[side].index(first.taxonomy_l1), rule,
                                          app, evidence)
    n = sum(m.n_support_in_call for m in members)
    return Insight(iid, side, first.industry, first.taxonomy_l1, level2, **rule, applicability=app,
                   evidence=evidence, n_support_in_call=n, evidence_strength="recurring" if n >= 2 else "single",
                   round_created=keep.round_created if keep else t, round_updated=t, op=kind.lower(),
                   merged_from=sorted(({m.id for m in members} | {x for m in members for x in m.merged_from})
                                      - {iid}))


def _apply(ops, existing, new, t, side):
    labels = {**{f"E{n}": i for n, i in enumerate(existing, 1)}, **{f"N{n}": i for n, i in enumerate(new, 1)}}
    used, made = set(), []
    for op in ops if isinstance(ops, list) else []:
        kind = str(op.get("op", "")).strip().upper() if isinstance(op, dict) else ""
        names = list(dict.fromkeys(str(m).strip() for m in op.get("members") or [])) if kind else []
        if (kind not in ("MERGE", "AGGREGATE") or len(names) < 2 or not any(n.startswith("N") for n in names)
                or any(n not in labels or n in used for n in names)):
            continue
        names.sort(key=lambda n: n[0] != "E")  # existing members first, in the LLM's order
        res = _combine(kind, [labels[n] for n in names], sum(n[0] == "E" for n in names),
                       op.get("insight") if isinstance(op.get("insight"), dict) else {}, t, side)
        if res is not None:
            used.update(names)
            made.append(res)
    return sorted([i for n, i in labels.items() if n not in used] + made, key=lambda i: i.id)


def consolidate(previous, new, t, side, llm, workers=16):
    """E_{t-1} and the new insights of round t, consolidated cell by cell (general insights first)."""
    cells = defaultdict(lambda: ([], []))
    for k, group in ((0, previous), (1, new)):
        for ins in group:
            if not ins.general:
                cells[ins.industry, ins.taxonomy_l1][k].append(ins)
    for ex, nw in cells.values():
        ex.sort(key=lambda i: i.id)
        nw.sort(key=lambda i: i.id)
    todo = [key for key in sorted(cells) if cells[key][1] and len(cells[key][0]) + len(cells[key][1]) >= 2]
    replies = dict(zip(todo, pmap(lambda key: llm(_cell_prompt(*key, *cells[key], side)), todo, workers)))
    out = [i for i in previous if i.general]
    for key in sorted(cells):
        ops = parse_json(replies[key], "array") if key in replies else []
        out += _apply(ops, *cells[key], t, side)
    return out


def _verify_prompt(ins, case, flags):
    tr, w = case.trace, SIDE_WORDS[case.trace["side"]]
    above, pos, below = window(case.order, tr["gt"])
    it = lambda y: {**item(case, y), "in_scope": flags[y]}
    body = {"rule": {f: getattr(ins, f) for f in TEXT}, w["fixed_key"]: rounded(case.agent),
            "ranked_above_the_real_hire": [it(y) for y in above], "the_real_hire": it(tr["gt"]),
            "ranked_just_below_the_real_hire": [it(y) for y in below]}
    return fill(VERIFY_PROMPT, **w, naics=ins.industry, naics_label=naics_label(ins.industry), l1=ins.taxonomy_l1,
                n_above=len(above), gt_rank=pos + 1, pool_n=len(case.order), n_below=len(below),
                case=json.dumps(body, indent=1))


def verify(insights, history, side, llm, workers=16, skill_match="substring"):
    """The insights retained by Verification (general insights pass through); phi_k under `skill_match`."""
    jobs = []
    for k, ins in enumerate(insights):
        if ins.general:
            continue
        found = []
        for case in history:
            tr = case.trace
            if tr["call"] in ins.evidence or not pinned(ins, tr["industry"], side):
                continue
            above, _, below = window(case.order, tr["gt"])
            agent_f, cp_f = case.features
            flags = {y: bool(phi(ins, side, tr["industry"], agent_f, cp_f[y], skill_match=skill_match))
                     for y in above + [tr["gt"]] + below}
            if len(set(flags.values())) > 1:
                found.append((hashlib.sha1(f"{ins.id}|{tr['call']}".encode()).hexdigest(), tr["call"], case, flags))
        jobs += [(k, case, flags) for *_, case, flags in sorted(found, key=lambda f: f[:2])[:M_VERIFY]]
    replies = pmap(lambda job: llm(_verify_prompt(insights[job[0]], job[1], job[2])), jobs, workers)
    counts = defaultdict(Counter)
    for (k, _, _), reply in zip(jobs, replies):
        verdict = (parse_json(reply, "object") or {}).get("verdict")
        verdict = verdict.strip().lower() if isinstance(verdict, str) else ""
        counts[k][verdict if verdict in ("supports", "contradicts") else "inconclusive"] += 1
    out = []
    for k, ins in enumerate(insights):
        pos, neg, inc = counts[k]["supports"], counts[k]["contradicts"], counts[k]["inconclusive"]
        if ins.general:
            out.append(ins)
        elif pos > neg:
            v = (pos - neg) / (pos + neg)
            out.append(replace(ins, validity={"n_pos": pos, "n_neg": neg, "n_inc": inc, "v": v}))
    return out
