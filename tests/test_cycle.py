"""Algorithm 2 end to end on a synthetic market with a scripted mock LLM (also through the command line and
the LLM client), and unit checks of the scope vocabulary and of the two calibration solvers. No network: the
mock answers every prompt by its first line.

    python -m unittest discover -s tests -p 'test_cycle.py' -v
"""
import hashlib
import io
import json
import random
import re
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import alphacareer as ac  # noqa: E402
from alphacareer import cycle, llm  # noqa: E402

ROLES = {"assembler": "51", "analyst": "13", "technician": "17", "clerk": "43"}
SKILLS = ["welding", "excel", "forklift operation", "data analysis", "customer service", "quality control",
          "accounting", "python"]
SCALES = ["Startup(<50)", "Small(50-200)", "Medium(200-1k)", "Large(1k-10k)", "Enterprise(>10k)"]


def make_market():
    """16 scenarios (10 train / 3 val / 3 test) in industries 31 and 52: 6 postings, 10 seekers and 3 hires
    each. Planted: in industry 31 the hired seekers have held at most two jobs; hires take the
    high-intensity postings; some hires return to a company they worked for (affil)."""
    rng, postings, profiles, scenarios = random.Random(7), [], [], []
    for s, split in enumerate(["train"] * 10 + ["val"] * 3 + ["test"] * 3):
        ind, decided = ("31", "52")[s % 2], f"2024-0{rng.randint(6, 9)}-01"
        pids = [f"p{s}-{j}" for j in range(6)]
        for j, pid in enumerate(pids):
            role, low = rng.choice(sorted(ROLES)), 30000 + 1000 * rng.randint(0, 30)
            postings.append({"id": pid, "company": f"co{s}-{j}", "role": role, "role_family": ROLES[role],
                             "naics2": ind if j < 4 else "54", "seniority": rng.randint(1, 4),
                             "company_scale": rng.choice(SCALES), "salary_low": low,
                             "salary_high": low + 1000 * rng.randint(5, 40),
                             "work_intensity": "high" if j < 3 else rng.choice(["low", "moderate"]),
                             "core_skill_requirements": rng.sample(SKILLS, 3), "title": role.title()})
        uids, hires = [f"u{s}-{k}" for k in range(10)], []
        for k, uid in enumerate(uids):
            n_jobs = rng.randint(1, 2) if k < 3 and ind == "31" else rng.randint(3, 5)
            hist = [{"company": f"x{rng.randint(0, 40)}", "role": rng.choice(sorted(ROLES)),
                     "naics2": rng.choice(["31", "52", "54"]), "seniority": rng.randint(1, 4),
                     "salary": 30000 + 1000 * rng.randint(0, 50),
                     "startdate": f"{2012 + 2 * n}-0{rng.randint(1, 9)}-01"}
                    for n in range(n_jobs)]
            if k < 3:  # a realized hire: seeker k takes posting k (one of the high-intensity ones)
                j = postings[-6 + k]
                start = f"2024-0{rng.randint(1, 5)}-15"
                if k == 0 and s % 3 == 0:  # a return to a former employer
                    hist.insert(0, {"company": j["company"], "role": "clerk" if j["role"] != "clerk" else "analyst",
                                    "naics2": j["naics2"], "seniority": 1, "salary": 30000, "startdate": "2010-03-01"})
                hist.append({"company": j["company"], "role": j["role"], "naics2": j["naics2"],
                             "seniority": j["seniority"], "salary": j["salary_low"], "startdate": start})
                hires.append({"posting": j["id"], "seeker": uid, "startdate": start})
            for e in hist:
                e["role_family"] = ROLES.get(e["role"])
            profiles.append({"id": uid, "degree": rng.choice(["Bachelor", "Master", "high school"]),
                             "skills": rng.sample(SKILLS, 3), "work_history": hist, "sex": "x"})
        scenarios.append({"id": s, "industry": ind, "decision_date": decided, "split": split,
                          "postings": rng.sample(pids, 6), "seekers": rng.sample(uids, 10), "hires": hires})
    return ac.Market(postings, profiles, scenarios, j2j={"31": {"31": 0.5, "52": 0.1}, "52": {"52": 0.6}})


def _noise(*key):
    return int(hashlib.sha1("|".join(map(str, key)).encode()).hexdigest()[:4], 16) % 5


def _json_between(prompt, start, end):
    i = prompt.index("\n", prompt.index(start) + len(start)) + 1
    return json.loads(prompt[i:prompt.index(end, i)])


def _agent_reply(ids, scores, rank_key):
    order = sorted(ids, key=lambda i: (-sum(scores[i].values()), i))
    return json.dumps({"scores": scores, rank_key: order, "rationale_top5": {i: "fit evidence" for i in order[:5]}})


def mock_llm(prompt):
    first = prompt.split("\n", 1)[0]
    if first.startswith("You are an HR recruiter"):
        job = _json_between(prompt, "Job posting:", "\nPast hiring observation:")
        pool = _json_between(prompt, "\nApplicants (", "\n\nOutput STRICT JSON only")
        scores = {}
        for p in pool:
            hist, skills = p["work_history"], set(p["skills"])
            base = {a: 3 + _noise(a, p["id"]) for a in ac.AXES["employer"]}
            base["Skill & Requirement Coverage"] += 2 * len(skills & set(job["core_skill_requirements"]))
            base["Industry & Organizational Affiliation Fit"] += len(hist) <= 2  # the signal, faintly
            base["Seniority Fit"] += 3 - abs((hist[-1]["seniority"] if hist else 1) - job["seniority"])
            scores[p["id"]] = base
        return _agent_reply([p["id"] for p in pool], scores, "ranked_uids")
    if first.startswith("You are a job seeker"):
        me = _json_between(prompt, "Your profile:", "\nPeers' career trajectory observation:")
        pool = _json_between(prompt, "\nJob postings (", "\n\nOutput STRICT JSON only")
        scores = {}
        for j in pool:
            base = {a: 3 + _noise(a, me["id"], j["id"]) for a in ac.AXES["seeker"]}
            base["Compensation Expectation"] += j["salary_high"] // 20000
            base["Industry Outlook & Risk"] += j["work_intensity"] == "high"  # the signal, faintly
            scores[j["id"]] = base
        return _agent_reply([j["id"] for j in pool], scores, "ranked_job_keys")
    if first.startswith("You diagnose"):
        industry = re.search(r"Industry \(NAICS-2\): (\d+)", prompt).group(1)
        empty = "existing one.\n(empty)\n" in prompt
        if "the_job_posting" in prompt:  # an empty library and a filled one get different scopes
            l1 = "Role-Trajectory Fit"
            apps = ({"jd_seniority_min": 1, "seeker_n_jobs_max": 2}, {"jd_seniority_min": 2, "seeker_n_jobs_max": 1})
        else:
            l1 = "Industry Outlook & Risk"
            apps = ({"seeker_n_jobs_max": 2, "jd_work_intensity_in": ["high"]},
                    {"seeker_n_jobs_max": 3, "jd_work_intensity_in": ["High", "extreme"]})
        app = apps[0] if empty else apps[1]
        claim = "When short histories meet busy roles, the ranker under-scores them." + ("" if empty else " Again.")
        return json.dumps([{"op": "ADD", "insight": {
            "industry": industry, "taxonomy_l1": l1, "taxonomy_l2": "Short History", "applicability": app,
            "condition_text": "Applies when the history is short.", "inapplicability": "Does NOT apply otherwise.",
            "claim": claim, "mechanism": "Few jobs signal focus; on their own they do not signal weakness.",
            "evidence": ["ignored"], "n_support_in_call": 2, "evidence_strength": "single"}},
            {"op": "ADD", "insight": {"taxonomy_l1": "Not an axis", "claim": "x", "mechanism": "y",
                                      "applicability": app}}])
    if first.startswith("You maintain"):  # cells of industry 31 MERGE E1 + N1, the others AGGREGATE them
        cell = _json_between(prompt, "  and applicability.", "\n\n# TASK")
        if not (cell["existing_rules"] and cell["new_insights"]):
            return "[]"
        ops = [{"op": op, "members": ["E1", "N1"], "insight": {
            "taxonomy_l2": "", "claim": "Short histories are under-scored.", "mechanism": "Focus, not weakness.",
            "condition_text": "Applies when the history is short.", "inapplicability": "",
            "applicability": {"seeker_n_jobs_max": 3, "jd_work_intensity_in": ["high", "extreme"]}}}
            for op in ("MERGE", "AGGREGATE")]  # the second op reuses members and is skipped
        return "```json\n" + json.dumps(ops if "cell: industry 31 " in prompt else ops[::-1]) + "\n```"
    if first.startswith("You check one rule"):
        return '<think>\nreasoning\n</think>\n{"verdict": "supports", "reason": "the realized one would rise"}'
    raise AssertionError(f"unexpected prompt: {first}")


class TestCycle(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.market, cls.tmp = make_market(), tempfile.TemporaryDirectory()
        cls.runs = {}
        for side in ac.SIDE_WORDS:
            for rep in (1, 2):
                out = Path(cls.tmp.name) / f"{side}{rep}"
                cls.runs[side, rep] = (out, *ac.run(cls.market, mock_llm, side, out, T=2, general={2: "affil"},
                                                    workers=4))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_outputs(self):
        merged, aggregated = [], []  # a round-2 MERGE keeps its existing member's id and round_created
        for side in ac.SIDE_WORDS:
            out, _, summary = self.runs[side, 1]
            for name in ("library_round1.json", "library_round2.json", "traces.jsonl", "summary.json"):
                self.assertTrue((out / name).exists(), name)
            saved = ac.Library.load(out / "library_round2.json")
            traces = [json.loads(line) for line in (out / "traces.jsonl").read_text().splitlines()]
            train = set(self.market.split("train"))
            self.assertEqual(set(saved.weights), {tr["industry"] for tr in traces if tr["sid"] in train}, side)
            self.assertTrue(all(len(w) == 7 for w in saved.weights.values()))
            learned = [i for i in saved.insights if not i.general]
            self.assertTrue(any(i.beta is not None and i.validity for i in learned), side)
            merged += [i for i in learned if i.op == "merge" and i.round_created == 1 and len(i.merged_from) == 1]
            aggregated += [i for i in learned if i.op == "aggregate" and i.round_created == 2 and
                           i.applicability == {"jd_work_intensity_in": ["extreme", "high"], "seeker_n_jobs_max": 3}]
            letter = "E" if side == "employer" else "S"
            seeded = [i for i in saved.insights if i.id == f"{letter}2-GEN-affil"]
            self.assertEqual(len(seeded), 1)
            self.assertIsInstance(seeded[0].beta, float)
            for split in ("val", "test"):
                for key in ("R@1", "R@3", "R@5", "R@7", "NDCG@3", "NDCG@5", "NDCG@7", "MRR"):
                    self.assertIn(key, summary[-1][split])
            self.assertEqual(summary[-1]["val"]["n"], 9)
            self.assertTrue(any(s["mismatches"] for s in summary))
        self.assertTrue(merged and aggregated)

    def test_cross_industry_refit(self):
        """After run() every insight of L_T has beta_cross_industry, and Library.load(path, cross_industry=True)
        ranks with it: insight term sum_k beta_cross_industry_k phi_k without the pin, the summary's metrics."""
        val = set(self.market.split("val"))
        for side in ac.SIDE_WORDS:
            out, lib, summary = self.runs[side, 1]
            path = out / "library_round2.json"
            self.assertTrue(all(isinstance(i.beta_cross_industry, float) for i in ac.Library.load(path).insights))
            cross = ac.Library.load(path, cross_industry=True)
            self.assertRaises(ValueError, cross.save, out / "cross.json")  # its beta is beta_cross_industry
            self.assertRaises(ValueError, ac.Library.load, out / "library_round1.json", True)  # no such beta
            traces = [json.loads(line) for line in (out / "traces.jsonl").read_text().splitlines()]
            cases = [self.market.case(tr) for tr in traces if tr["sid"] in val]
            for case in cases:
                (agent_f, cp_f), ind = case.features, case.trace["industry"]
                for y, row in case.utility(cross).items():
                    want = sum(i.beta_cross_industry * ac.phi(i, side, ind, agent_f, cp_f[y], case.pair[y], True)
                               for i in lib.insights)
                    self.assertAlmostEqual(row["ins"], want, delta=1e-12, msg=(side, y))
            ranks = [ac.rank(c.trace, c.utility(cross)).index(c.trace["gt"]) + 1 for c in cases]
            self.assertEqual(ac.metrics(ranks), summary[-1]["val_cross_industry"], side)

    def test_deterministic(self):
        for side in ac.SIDE_WORDS:
            a, b = self.runs[side, 1][0], self.runs[side, 2][0]
            for name in ("library_round1.json", "library_round2.json", "summary.json", "traces.jsonl"):
                self.assertEqual((a / name).read_text(), (b / name).read_text(), (side, name))

    def test_replay(self):
        """Recorded traces replace every agent call."""
        out = self.runs["seeker", 1][0]
        traces = [json.loads(line) for line in (out / "traces.jsonl").read_text().splitlines()]

        def no_agents(prompt):
            assert not prompt.startswith("You are"), "an agent was called"
            return mock_llm(prompt)
        with tempfile.TemporaryDirectory() as d:
            ac.run(self.market, no_agents, "seeker", d, T=2, general={2: "affil"}, traces=traces, workers=4)
            self.assertEqual((Path(d) / "library_round2.json").read_text(), (out / "library_round2.json").read_text())

    def test_cli(self):
        """cycle.main through the LLM client (urlopen patched to the mock) equals run(); a re-run is served
        entirely from --cache."""
        bodies = []

        def urlopen(req, timeout):
            bodies.append(json.loads(req.data))
            text = mock_llm(bodies[-1]["messages"][0]["content"])
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": text}}]}).encode())
        with tempfile.TemporaryDirectory() as d:
            for name in ("postings", "profiles", "scenarios"):
                (Path(d) / f"{name}.json").write_text(json.dumps(list(getattr(self.market, name).values())))
            (Path(d) / "j2j.json").write_text(json.dumps(self.market.j2j))
            argv = ["--data", d, "--side", "seeker", "--llm-url", "http://127.0.0.1:9/v1", "--model", "mock",
                    "--rounds", "2", "--general", "2:affil", "--j2j", f"{d}/j2j.json", "--cache", f"{d}/cache.jsonl"]
            with mock.patch("alphacareer.llm.urllib.request.urlopen", urlopen), redirect_stdout(io.StringIO()):
                cycle.main(argv + ["--out", f"{d}/run1"])
                n = len(bodies)
                cycle.main(argv + ["--out", f"{d}/run2"])
            self.assertEqual(len(bodies), n)  # the second run made no request
            self.assertEqual({b["max_tokens"] for b in bodies}, set(llm.MAX_TOKENS.values()))
            self.assertTrue(all(b["temperature"] == 0.2 and b["chat_template_kwargs"] == {"enable_thinking": False}
                                for b in bodies))
            for rep in (1, 2):
                self.assertEqual((Path(d) / f"run{rep}" / "library_round2.json").read_text(),
                                 (self.runs["seeker", 1][0] / "library_round2.json").read_text())

    def test_input_errors(self):
        """Inputs the cycle cannot use raise ValueError before any LLM call."""
        hires = [{"posting": "p", "seeker": "u"}, {"posting": "p", "seeker": "v"}]
        with self.assertRaisesRegex(ValueError, "two hires"):
            ac.Market([{"id": "p"}], [{"id": "u"}, {"id": "v"}], [{"id": 0, "industry": "52", "hires": hires}])
        with self.assertRaisesRegex(ValueError, "no industry"):
            ac.Market([{"id": "p"}], [{"id": "u"}], [{"id": 0, "hires": hires[:1]}])
        out = Path(self.tmp.name) / "never-written"
        for general in ({2: "skills"}, {3: "affil"}, {1: "affil", 2: "affil"}):
            self.assertRaisesRegex(ValueError, "schedule", ac.run, self.market, None, "seeker", out, 2, None, general)
        self.assertRaisesRegex(ValueError, "validation", ac.calibrate, [], [], [], "seeker", 1)

    def test_agent_prompt_and_views(self):
        call = self.market.calls("employer", [0])[0]
        text = ac.render_prompt(call, self.market)
        self.assertNotIn('"salary": ', text)  # past salaries are not shown, current_salary is
        self.assertNotIn('"sex"', text)
        self.assertIn('"current_salary"', text)
        self.assertNotIn("{n}", text)
        agent, cps = self.market.views(call, call["pool"])
        gt = cps[call["gt"]]
        self.assertFalse(any((e["company"], e["role"]) == (agent["company"], agent["role"]) for e in gt["history"]))
        obs = self.market.observations(call)
        self.assertLessEqual(len(obs), 5)
        self.assertTrue(all(set(o) == {"prior", "held"} for o in obs))


class TestScope(unittest.TestCase):
    def setUp(self):
        hist = [{"company": "a", "role": "clerk", "role_family": "43", "naics2": "52", "seniority": 2,
                 "salary": 50000, "startdate": "2020-01-01"},
                {"company": "b", "role": "analyst", "role_family": "13", "naics2": "54", "seniority": 3,
                 "salary": 60000, "startdate": "2022-01-01"},
                {"company": "c", "role": "manager", "role_family": "11", "naics2": "31", "seniority": 4,
                 "salary": 90000, "startdate": "2025-01-01"}]
        view = ac.seeker_view({"id": 1, "degree": "Master", "skills": ["Digital Marketing", "Excel"],
                               "work_history": hist}, "2024-06-01")
        self.sf = ac.seeker_features(view)
        self.jf = ac.posting_features(ac.posting_view({
            "id": "p", "company": "d", "role": "analyst", "role_family": "13", "naics2": "52", "seniority": 2,
            "company_scale": "Startup(<50)", "salary_low": 40000, "salary_high": 70000, "work_intensity": "High"}))

    def m(self, **scope):
        return ac.match(scope, self.sf, self.jf)

    def test_as_of_features(self):
        self.assertEqual((self.sf["n_jobs"], self.sf["current_salary"], self.sf["role_family"]), (2, 60000.0, "13"))
        self.assertEqual(self.sf["past_naics2"], {"52", "54"})

    def test_match(self):
        self.assertTrue(self.m(seeker_skills_any=["marketing"], jd_seniority_min=1))  # substring
        self.assertFalse(self.m(seeker_skills_any=["sales"]))
        self.assertTrue(self.m(jd_company_scale_in=["S"]))  # paper code vs the posting's class
        self.assertTrue(self.m(jd_company_scale_in=["startup(<50)"]))  # full class, case-insensitive
        self.assertFalse(self.m(jd_company_scale_in=["Small(50-200)"]))  # never folded into "S"
        self.assertFalse(self.m(jd_company_scale_in=["M"]))
        self.assertFalse(self.m(seeker_skills_none=["excel"]))  # negative keys
        self.assertTrue(self.m(seeker_skills_none=["python"], seeker_past_naics2_none=["31"]))
        self.assertFalse(self.m(jd_role_family_none=["13"]))
        self.assertTrue(self.m(jd_salary_min=65000, jd_salary_max=45000))  # band overlap
        self.assertFalse(self.m(jd_salary_min=75000))
        self.assertFalse(self.m(jd_salary_max=35000))
        self.assertTrue(self.m(jd_work_intensity_in=["high"], seeker_degree_in=["master", "mba"]))
        self.assertFalse(self.m(seeker_unknown_key=1))  # fails closed
        self.assertFalse(self.m(jd_salary_min="abc"))

    def test_skill_match(self):
        """Skill tokens match as substrings, or as whole skills in a library that declares "skill_match": "exact"."""
        sf, scope = {"skills": {"accounting"}}, {"seeker_skills_any": ["c"], "jd_seniority_min": 1}
        self.assertTrue(ac.match(scope, sf, self.jf))
        self.assertFalse(ac.match(scope, sf, self.jf, skill_match="exact"))
        self.assertTrue(ac.match({"seeker_skills_any": ["Accounting "]}, sf, {}, skill_match="exact"))
        self.assertTrue(ac.match({"seeker_skills_none": ["c"]}, sf, {}, skill_match="exact"))
        ins = ac.Insight("E1-52-0-x", "employer", "52", ac.AXES["employer"][0], applicability=scope, beta=1.0)
        trace = {"side": "employer", "industry": "52", "cands": ["u"], "scores": {"u": [5] * 6}}
        views = ac.posting_view({"id": "p", "seniority": 2}), {"u": {"id": "u", "skills": ["Accounting"]}}
        with tempfile.TemporaryDirectory() as d:
            for mode, ins_term in (("substring", 1.0), ("exact", 0.0)):
                ac.Library("employer", 1, insights=[ins], skill_match=mode).save(Path(d) / "lib.json")
                keys = list(json.loads((Path(d) / "lib.json").read_text()))
                self.assertEqual(keys[:3], ["side", "round", "skill_match"])
                self.assertEqual(ac.utility(trace, ac.Library.load(Path(d) / "lib.json"), *views)["u"]["ins"], ins_term)

    def test_validate(self):
        v = lambda app, **kw: ac.validate(app, "seeker", **kw)
        self.assertIsNone(v({"seeker_n_jobs_max": 2, "seeker_degree_in": ["master"]}))  # one-sided
        five = {"jd_seniority_min": 1, "jd_seniority_max": 5, "seeker_n_jobs_max": 2, "seeker_degree_in": ["master"],
                "jd_work_intensity_in": ["high"]}
        self.assertIsNone(v(five))
        self.assertIsNotNone(v(five, max_keys=None))
        self.assertIsNone(v({"jd_seniority_min": "senior", "seeker_n_jobs_max": 2}))
        self.assertIsNone(v({"jd_seniority_min": 1, "seeker_degree_in": ["phd"]}))
        self.assertIsNone(v({"jd_seniority_min": 5, "jd_seniority_max": 3, "seeker_n_jobs_max": 2}))
        raw = {"JD_company_scale_in": "small(50-200)", "seeker_role_family_in": ["Sales and Related"]}
        self.assertEqual(v(raw), {"jd_company_scale_in": ["Small(50-200)"], "seeker_role_family_in": ["41"]})
        widen = {"jd_naics2_in": ["31"], "seeker_n_jobs_max": 2}  # employer side: only widens the pin
        self.assertIsNotNone(v(widen))
        self.assertIsNone(ac.validate(widen, "employer"))

    def test_shared_and_implies(self):
        a = {"jd_seniority_min": 2, "seeker_skills_any": ["excel"], "seeker_skills_none": ["sql", "r"]}
        b = {"jd_seniority_min": 1, "seeker_skills_any": ["python"], "seeker_skills_none": ["sql"]}
        s = ac.shared([a, b], "seeker")
        self.assertEqual(s, {"jd_seniority_min": 1, "seeker_skills_any": ["excel", "python"],
                             "seeker_skills_none": ["sql"]})
        self.assertTrue(ac.implies(a, s, "seeker") and ac.implies(b, s, "seeker"))
        self.assertFalse(ac.implies(s, a, "seeker"))
        c = {**b, "jd_naics2_in": ["31", "33"]}  # employer side: jd_naics2_in widens
        self.assertEqual(ac.shared([a, c], "employer"), {**s, "jd_naics2_in": ["31", "33"]})
        self.assertFalse(ac.implies(c, s, "employer"))
        self.assertTrue(ac.implies(b, c, "employer") and ac.implies(c, {**s, "jd_naics2_in": ["31", "33"]}, "employer"))


class TestCalibration(unittest.TestCase):
    def test_weight_sign(self):
        rng = np.random.default_rng(0)
        D, w_true = rng.normal(size=(600, 7)), np.array([1.5, -1.0, 0, 0, 0, 0, 0.5])
        D[rng.random(600) > expit(D @ w_true)] *= -1  # orient each pair so the realized one wins as planted
        w = ac.fit_weights(D, 1.0)
        self.assertGreater(w[0], 0.5)
        self.assertLess(w[1], -0.3)

    def test_fista_matches_reference(self):
        rng = np.random.default_rng(1)
        P, K, lam = 300, 6, 5.0
        bias = np.array([0.75, 0.7, 0.35, 0.5, 0.5, 0.5])
        dphi = (rng.random((P, K)) < 0.3) * np.where(rng.random((P, K)) < bias, 1.0, -1.0)
        delta0 = rng.normal(size=P)
        beta = ac.fit_beta(delta0, dphi, lam)

        def objective(x):
            b = x[:K] - x[K:]
            m = delta0 + dphi @ b
            g = -dphi.T @ expit(-m)
            return np.sum(np.logaddexp(0, -m)) + lam * x.sum(), np.concatenate([g + lam, -g + lam])
        ref = minimize(objective, np.zeros(2 * K), jac=True, method="L-BFGS-B", bounds=[(0, None)] * (2 * K),
                       options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 20000, "maxcor": 30})
        self.assertTrue(np.any(beta != 0) and np.any(beta == 0))
        np.testing.assert_allclose(beta, ref.x[:K] - ref.x[K:], atol=1e-3)


if __name__ == "__main__":
    unittest.main()
