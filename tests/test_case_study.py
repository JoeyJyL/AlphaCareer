"""The paper's case study (scenario 947) replayed with the shipped library, through the public API only.

    python tests/test_case_study.py      # prints both case tables and the example insights, then tests

Checks: the shipped libraries are exactly what Library.save writes; the features and pair features of every
counterpart and agent equal the case file's reference values; u and the ranks under both fits (industry-scoped
beta, and beta_cross_industry with the pin dropped) equal the reference; the rows of the paper's tables
"Employer-side rankings" and "Seeker side rankings" (2 decimals); the betas of Table "Example insights".
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import alphacareer as ac  # noqa: E402

CASE_FILE, LIBRARY = ROOT / "examples" / "case947.json", {s: ROOT / "library" / f"{s}.json" for s in ac.SIDE_WORDS}
ROWS = (1, 2, 3, 4, 6)  # holistic ranks of the five rows the paper shows
# (Agg., LLM rank by Agg., Ins., u, rank) of each row, library fit (paper Tables case-employer/seeker-eval)
PAPER = {"employer": [(8.71, 1, -1.18, 2.93, 4), (7.96, 2, 0.00, 4.26, 1), (6.64, 4, -1.52, 1.02, 10),
                      (6.74, 3, -1.68, 1.67, 7), (6.52, 5, 0.17, 3.39, 2)],
         # realized row: Ins. = role_ever's in-industry beta (+2.17), as in every other row of the table
         "seeker": [(6.14, 1, 0.50, 4.43, 2), (5.92, 2, 0.00, 0.57, 7), (5.85, 3, 0.97, 3.48, 4),
                    (5.35, 6, 0.36, 3.75, 3), (5.48, 4, 2.17, 5.96, 1)]}
EXAMPLE_BETAS = {"E4-61-2-05d938ef93": 0.557, "E4-32-0-250b8f9c8f": -0.274, "E3-62-3-fd3c33be25": 0.261,
                 "S3-61-0-62f510e7ab": 0.475, "S3-GEN-role_ever": 2.055, "S1-52-1-26aabb2ce3": 0.078}
HEADERS = {"employer": ("Cand.", "Aff.", "Ski.", "Tra.", "Sen.", "Pay", "Edu."),
           "seeker": ("Posting", "Gro.", "Pay", "Out.", "Cul.", "Cmt.", "Sel.")}


def load_case():
    return json.loads(CASE_FILE.read_text(encoding="utf-8"))


def decision(case, side):
    """(trace, agent view, {counterpart id: view}) of one call of the case file."""
    block = case[side]
    cps = sorted(block["counterparts"], key=lambda c: c["h"])
    trace = {"call": block["call"], "side": side, "sid": case["scenario"], "agent": block["agent"]["id"],
             "industry": block["industry"], "gt": block["gt"], "cands": [c["id"] for c in cps],
             "scores": {c["id"]: c["scores"] for c in cps},
             "rationale": {c["id"]: c["rationale"] for c in cps if c.get("rationale")}}
    return trace, block["agent"], {c["id"]: c["view"] for c in cps}


def table(case, side, cross_industry=False):
    """The five shown rows: scores, h, Agg. and its rank (no library); Ins., u and rank (library)."""
    trace, agent, views = decision(case, side)
    res = ac.utility(trace, ac.Library.load(LIBRARY[side], cross_industry), agent, views)
    agg, by_agg, by_u = ac.aggregate(trace), ac.rank(trace, ac.aggregate(trace)), ac.rank(trace, res)
    return [{"id": c, "h": h, "scores": trace["scores"][c], "agg": agg[c], "agg_rank": by_agg.index(c) + 1,
             "ins": res[c]["ins"], "u": res[c]["u"], "rank": by_u.index(c) + 1, "gt": c == trace["gt"]}
            for h, c in ((h, trace["cands"][h - 1]) for h in ROWS)]


def same(test, mine, ref, what):
    """Feature values equal: the same keys, sets as sorted lists, numbers to 1e-9."""
    test.assertEqual(set(mine), set(ref), what)
    for key, want in ref.items():
        got = mine.get(key)
        if isinstance(got, (set, frozenset)):
            got = sorted(got)
        if isinstance(want, (int, float)) and isinstance(got, (int, float)):
            test.assertAlmostEqual(got, want, delta=1e-9, msg=f"{what} {key}")
        else:
            test.assertEqual(got, sorted(want) if isinstance(want, list) else want, f"{what} {key}")


class TestCaseStudy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.case = load_case()

    def test_0_library_files(self):
        """L_4 as shipped: 379 / 409 insights, and a load / save round trip reproduces each file byte for byte."""
        with tempfile.TemporaryDirectory() as d:
            for side, n in (("employer", 379), ("seeker", 409)):
                lib, out = ac.Library.load(LIBRARY[side]), Path(d) / f"{side}.json"
                self.assertEqual((lib.side, lib.round, len(lib.insights)), (side, 4, n))
                lib.save(out)
                self.assertEqual(out.read_bytes(), LIBRARY[side].read_bytes(), side)

    def test_1_features(self):
        j2j = ac.load_j2j()
        for side in ac.SIDE_WORDS:
            trace, agent, views = decision(self.case, side)
            ref = self.case["reference"][side]
            self.assertEqual([c["h"] for c in self.case[side]["counterparts"]], list(range(1, len(views) + 1)))
            feats = ac.posting_features(agent) if side == "employer" else ac.seeker_features(agent)
            same(self, feats, ref[trace["agent"]]["features"], f"{side} agent")
            for cp, view in views.items():
                feats = ac.seeker_features(view) if side == "employer" else ac.posting_features(view)
                same(self, feats, ref[cp]["features"], f"{side} {cp}")
                pair = ac.pair_features(view, agent, j2j) if side == "employer" else ac.pair_features(agent, view, j2j)
                for key, want in ref[cp]["pair"].items():
                    self.assertAlmostEqual(pair[key], want, delta=1e-12, msg=f"{side} {cp} pair {key}")

    def test_2_utilities_and_ranks(self):
        for cross, sfx in ((False, ""), (True, "_cross_industry")):
            for side in ac.SIDE_WORDS:
                trace, agent, views = decision(self.case, side)
                res = ac.utility(trace, ac.Library.load(LIBRARY[side], cross_industry=cross), agent, views)
                order, ref = ac.rank(trace, res), self.case["reference"][side]
                for cp in trace["cands"]:
                    want_u, want_rank = ref[cp]["u" + sfx], ref[cp]["rank" + sfx]
                    self.assertAlmostEqual(res[cp]["u"], want_u, delta=1e-9, msg=f"{side} {cp}{sfx}")
                    self.assertEqual(order.index(cp) + 1, want_rank, f"{side} {cp}{sfx}")

    def check_table(self, side):
        for row, (agg, agg_rank, ins, u, rank) in zip(table(self.case, side), PAPER[side]):
            msg = f"{side} row h={row['h']}"
            self.assertEqual(round(row["agg"], 2), agg, msg)
            self.assertEqual(row["agg_rank"], agg_rank, msg)
            self.assertEqual(round(abs(row["ins"]), 2), abs(ins), msg)  # B: -0.0011 prints as 0.00
            if ins:
                self.assertEqual(row["ins"] > 0, ins > 0, msg)
            self.assertEqual(round(row["u"], 2), u, msg)
            self.assertEqual(row["rank"], rank, msg)

    def test_3_employer_table(self):
        self.assertEqual([r["id"] for r in table(self.case, "employer")], ["A", "B", "C", "D", "E"])
        self.check_table("employer")

    def test_4_seeker_table(self):
        self.check_table("seeker")

    def test_5_example_insights(self):
        betas = {i.id: i.beta_cross_industry for side in ac.SIDE_WORDS
                 for i in ac.Library.load(LIBRARY[side]).insights}
        for iid, beta in EXAMPLE_BETAS.items():
            self.assertEqual(round(betas[iid], 3), beta, iid)

    def test_6_realized_counterparts(self):
        for side, (by_library, by_agg) in (("employer", (1, 2)), ("seeker", (1, 4))):
            gt = next(r for r in table(self.case, side) if r["gt"])
            self.assertEqual((gt["rank"], gt["agg_rank"]), (by_library, by_agg), side)


def show(case):
    for side, title in (("employer", "Employer-side rankings with/without the library (scenario 947)"),
                        ("seeker", "Seeker-side rankings with/without the library (scenario 947)")):
        print(f"\n{title}\n{'':34}{'LLM (no library)':^41}| AlphaCareer")
        print(f"{HEADERS[side][0]:34}" + "".join(f"{h:>5}" for h in HEADERS[side][1:])
              + f"{'Hol.':>5}{'Agg.':>6}{'Rank':>5} |{'Ins.':>6}{'u':>6}{'Rank':>5}")
        label = {c["id"]: (c.get("display") or {}).get("label") for c in case[side]["counterparts"]}
        for r in table(case, side):  # rows named as in the paper (display labels of the case file)
            name = label[r["id"]] or r["id"] + (" (realized)" if r["gt"] else "")
            scores = "".join(f"{'-' if s is None else s:>5}" for s in r["scores"])
            ins = "0.00" if round(r["ins"], 2) == 0 else f"{r['ins']:+.2f}"
            print(f"{name:34}{scores}{r['h']:>5}{r['agg']:>6.2f}{r['agg_rank']:>5} |"
                  f"{ins:>6}{r['u']:>6.2f}{r['rank']:>5}")
    print("\nExample insights (Table 'Example insights'): beta of the shipped library / cross-industry refit")
    for side in ac.SIDE_WORDS:
        for ins in ac.Library.load(LIBRARY[side]).insights:
            if ins.id in EXAMPLE_BETAS:
                print(f"  {ins.id:22} {side:8} {ins.industry:>2} {ins.taxonomy_l1:42} "
                      f"{ins.beta:+.3f} / {ins.beta_cross_industry:+.3f}")


if __name__ == "__main__":
    show(load_case())
    sys.stdout.flush()
    unittest.main(argv=sys.argv[:1], verbosity=2)
