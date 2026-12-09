"""The self-evolving cycle for one side (Sec. 5.1, Algorithm 2), and its command line.

Round t ranks the batch S^(t) with L_{t-1} (Algorithm 1), learns from its mismatches, consolidates the new
insights with E_{t-1}, verifies every insight on the rankings of S^(1:t), seeds the general insight
scheduled for round t, and calibrates L_t on S^(1:t) with mu and lambda selected on the validation
scenarios. After the last round, beta is refit with every insight applied wherever its scope matches
(beta_cross_industry, the fit behind the paper's headline tables) and L_T is saved with both fits. The
agents' LLM calls do not depend on the library, so each agent is called once and its trace is reused;
recorded traces (traces.jsonl) can be replayed instead of calling the agents.

    python -m alphacareer.cycle --data DIR --side employer --out runs/employer \\
        --llm-url http://127.0.0.1:8000/v1 --model Qwen3.5-9B [--traces runs/employer/traces.jsonl]
"""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from . import agents, calibration, learning, refinement
from .data import Market
from .features import GENERAL, GENERAL_SCHEDULE, load_j2j
from .library import K_HIT, Library, general_insight, metrics, rank
from .llm import LLM


def assign_rounds(scenarios, T=4, seed=1028):
    """Batches S^(1..T): scenarios stratified by anchor industry and dealt round-robin after a shuffle."""
    groups, rng, batches, offset = defaultdict(list), random.Random(seed), [[] for _ in range(T)], 0
    for s in scenarios:
        groups[str(s.get("industry"))].append(s["id"])
    for ind in sorted(groups):
        ids = sorted(groups[ind])
        rng.shuffle(ids)
        for j, sid in enumerate(ids):
            batches[(offset + j) % T].append(sid)
        offset += len(ids)
    return [sorted(b) for b in batches]


def evaluate(cases, lib):
    """Metrics of the realized counterparts' ranks under a library (Sec. 6.2, Metrics)."""
    return metrics([rank(c.trace, c.utility(lib)).index(c.trace["gt"]) + 1 for c in cases])


def run(market, llm, side, out, T=4, batches=None, general=None, traces=(), workers=16):
    """Algorithm 2 for `side`; writes library_round{t}.json, traces.jsonl and summary.json (the last round also
    under the cross-industry fit) to `out` and returns (L_T with both fits, per-round summary). `llm` is any
    prompt -> str callable (an `LLM` uses per-stage limits). `general` = {round: pair feature} (default
    GENERAL_SCHEDULE[side]) is checked, like the validation split, before any LLM call."""
    general = GENERAL_SCHEDULE[side] if general is None else general
    if batches is None and T < 1:
        raise ValueError(f"T = {T}: the cycle needs at least one round")
    if batches is None:
        batches = assign_rounds([market.scenarios[s] for s in market.split("train")], T)
    if (any(k not in GENERAL[side] or not 1 <= t <= len(batches) for t, k in general.items())
            or len(set(general.values())) < len(general)):
        raise ValueError(f"general-insight schedule {general}: each of {sorted(GENERAL[side])} at most once, "
                         f"in rounds 1..{len(batches)}")
    if not market.split("val"):
        raise ValueError("no validation scenarios (split 'val'): Calibration selects mu and lambda on them")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    stage = llm.for_stage if hasattr(llm, "for_stage") else (lambda name: llm)
    recorded = {tr["call"]: tr for tr in traces if tr.get("side") == side}

    def cases(sids):
        calls = market.calls(side, sids)
        todo = [c for c in calls if c["call"] not in recorded]
        for call, tr in zip(todo, agents.run(todo, market, stage("agent"), workers)):
            if tr is not None:
                recorded[call["call"]] = tr
        return [market.case(recorded[c["call"]]) for c in calls if c["call"] in recorded]

    val, test = cases(market.split("val")), cases(market.split("test"))
    lib, seen, summary = Library.uniform(side), [], []
    for t in range(1, len(batches) + 1):
        batch = cases(batches[t - 1])
        for case in batch:  # Ranking with L_{t-1}
            case.order = rank(case.trace, case.utility(lib))
        mismatches = [c for c in batch if c.order.index(c.trace["gt"]) >= K_HIT]
        new = learning.extract(mismatches, lib, t, stage("extract"), workers)  # Learning
        merged = refinement.consolidate(lib.insights, new, t, side, stage("consolidate"), workers)
        seen += batch
        kept = refinement.verify(merged, seen, side, stage("verify"), workers, lib.skill_match)  # Refinement
        if general.get(t):
            kept.append(general_insight(side, general[t], t))
        lib = calibration.calibrate(seen, val, kept, side, t, lib.skill_match)  # Calibration -> L_t
        lib.save(out / f"library_round{t}.json")
        with open(out / "traces.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(tr) + "\n" for tr in recorded.values())
        summary.append({"round": t, "rankings": len(batch), "mismatches": len(mismatches), "new": len(new),
                        "consolidated": len(merged), "insights": len(kept),
                        "active": sum(1 for i in lib.insights if i.beta), "hyper": lib.hyper,
                        "val": evaluate(val, lib), "test": evaluate(test, lib) if test else None})
    lib = calibration.refit_cross_industry(lib, seen, val)  # after the last round: beta_cross_industry
    path = out / f"library_round{lib.round}.json"
    lib.save(path)  # L_T with both fits
    cross = Library.load(path, cross_industry=True)
    summary[-1].update({"val_cross_industry": evaluate(val, cross),
                        "test_cross_industry": evaluate(test, cross) if test else None})
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    return lib, summary


def parse_schedule(text):
    """--general: '2:affil,3:jaccard' -> {2: 'affil', 3: 'jaccard'}; 'none' -> {}."""
    if text.strip().lower() == "none":
        return {}
    out = {}
    for part in filter(str.strip, text.split(",")):
        t, _, key = part.partition(":")
        if not (t.strip().isdecimal() and key.strip()) or int(t) in out:
            raise argparse.ArgumentTypeError(f"expected 'round:feature,...' with each round once, or 'none': {text!r}")
        out[int(t)] = key.strip()
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m alphacareer.cycle",
                                 description="AlphaCareer self-evolving cycle (Algorithm 2) for one side.")
    ap.add_argument("--data", required=True, help="folder with postings.json, profiles.json, scenarios.json")
    ap.add_argument("--side", required=True, choices=("employer", "seeker"))
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--llm-url", required=True, help="vLLM (OpenAI-compatible) endpoint, e.g. http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True, help="served model name, e.g. Qwen3.5-9B")
    ap.add_argument("--rounds", type=int, default=4, help="T, the number of batches of training scenarios")
    ap.add_argument("--traces", help="recorded agent traces (traces.jsonl) to replay instead of agent calls")
    ap.add_argument("--cache", help="JSONL file caching every LLM reply (re-runs are then free)")
    ap.add_argument("--general", type=parse_schedule,
                    help='general-insight schedule, e.g. "2:affil,3:jaccard,4:j2j" or "none"')
    ap.add_argument("--j2j", help="NAICS-2 transition matrix JSON (default: library/j2j_naics2.json)")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args(argv)
    traces = [json.loads(line) for line in Path(a.traces).read_text(encoding="utf-8").splitlines()] if a.traces else ()
    _, summary = run(Market.load(a.data, load_j2j(a.j2j) if a.j2j else None), LLM(a.llm_url, a.model, cache=a.cache),
                     a.side, a.out, a.rounds, general=a.general, traces=traces, workers=a.workers)
    print(json.dumps(summary[-1], indent=1))


if __name__ == "__main__":
    main()
