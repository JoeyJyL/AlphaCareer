# AlphaCareer

**Self-evolving Experience Library for Transparent LLM-based Career Recommendation**

AlphaCareer ranks both sides of a labor market with LLM agents: an employer agent ranks the seekers of a hiring
pool for its posting, and a seeker agent ranks the postings. Each agent scores its whole pool on six
theory-grounded dimensions in a single call. An experience library then turns the scores into a utility with
industry weights and learned *insights*. An insight is a rule in plain language, a scope over structured
fields and a fitted influence β. The library evolves from the agents' ranking mismatches against realized
hires, so every recommendation decomposes into named dimensions and applied insights.

The self-evolving cycle (Algorithm 2) has three phases per round:

- **Learning.** Every ranking that misses its realized counterpart in the top K = 3 becomes a record: the top
  three counterparts ranked above it, the realized one, the two just below it and the per-dimension score
  gaps. An extractor LLM turns the record into new insights. It is asked to file each insight under the
  dimension where the score gaps concentrate, and each insight carries an executable scope.
- **Refinement.** Consolidation merges redundant rules and aggregates scattered ones within each taxonomy
  cell (industry, dimension). Verification judges every rule on up to 30 applicable rankings and keeps it
  if the supporting outcomes outnumber the contradicting ones.
- **Calibration.** A RankNet loss fits the industry weights of the six dimensions and of the holistic rank.
  With the weights frozen, an L1-penalized residual pairwise loss fits each insight's influence β. Both
  penalties are selected on held-out scenarios. The β are solved by FISTA on the column-equilibrated
  problem, with backtracking and function-value adaptive restart. The step starts at 0.5; each iteration
  first tries the last step / 0.9 and halves it until sufficient decrease. The solver stops when the
  relative objective change stays below 1e-9 for 20 consecutive iterations, or after 2,500 iterations, and
  it warm-starts along the descending λ grid.

## Layout

```
AlphaCareer/
├── alphacareer/
│   ├── prompts.py       # the five Appendix prompts (verbatim), side words, dimensions
│   ├── llm.py           # client for a vLLM (OpenAI-compatible) endpoint, disk cache, JSON parsing
│   ├── data.py          # Market: postings, profiles, scenarios -> agent calls, as-of views, observations
│   ├── scope.py         # applicability vocabulary: validate, match (phi), shared, implies
│   ├── features.py      # scope features and the general pair features (affil, jaccard, j2j, role_ever)
│   ├── library.py       # Insight, Library, phi, utility (Eq. 2-3), L_0 aggregate, rank, metrics
│   ├── agents.py        # employer / seeker agents (Eq. 1): prompt -> decision trace
│   ├── learning.py      # Learning: mismatch record + insight extraction (Sec. 5.2)
│   ├── refinement.py    # Refinement: consolidation + verification (Sec. 5.3)
│   ├── calibration.py   # Calibration: Eq. 4 (Newton) and Eq. 5 (FISTA), μ / λ selection (Sec. 5.4)
│   └── cycle.py         # Algorithm 2 and its command line
├── library/
│   ├── employer.json    # the learned library L_4, employer side
│   ├── seeker.json      # the learned library L_4, seeker side
│   └── j2j_naics2.json  # NAICS-2 job-to-job transition matrix (aggregate)
├── examples/
│   └── case947.json     # pseudonymized replay of the paper's case study
└── tests/
    ├── test_case_study.py   # reproduces the case-study tables with the shipped library
    └── test_cycle.py        # Algorithm 2 end to end on a synthetic market with a scripted mock LLM
```

## Quick start

Python >= 3.10 with numpy >= 1.24 and scipy >= 1.10 (`pip install -r requirements.txt`); tested with
Python 3.11-3.12. Run all commands from the repository root. The tests need no GPU, LLM or network.

```bash
python -m unittest discover -s tests -v   # all tests
python tests/test_case_study.py           # print the two case-study tables and the example insights, then test
```

**Rank a pool with the shipped library.** This ranks the employer pool of the case study:

```python
import json
import alphacareer as ac

case = json.load(open("examples/case947.json"))["employer"]
cps = sorted(case["counterparts"], key=lambda c: c["h"])  # the LLM's own ranking: h = 1, 2, ...
trace = {"side": "employer", "industry": case["industry"], "cands": [c["id"] for c in cps],
         "scores": {c["id"]: c["scores"] for c in cps}}  # the six dimension scores of each counterpart
lib = ac.Library.load("library/employer.json")  # pass cross_industry=True for the headline tables' refit
res = ac.utility(trace, lib, case["agent"], {c["id"]: c["view"] for c in cps})
order = ac.rank(trace, res)  # pi(x); res[y] = {"base", "ins", "u", "fired"}
print(order[:3], order.index(case["gt"]) + 1)  # the realized hire B ranks first
```

`trace["cands"]` lists the evaluated counterparts in the LLM's own holistic order h. Ranking by it alone
gives the backbone row (Qwen3.5-9B) of the paper's tables. L_0 = `Library.uniform(side)`, the starting
library of the cycle, ranks by the uniform aggregate of the six scores and the holistic rank, the "Agg."
column of the case tables. With a `Market` and recorded traces, `market.case(trace).utility(lib)` builds
the views itself.

**Run the cycle on your data.** Serve the backbone as a vLLM (OpenAI-compatible) endpoint, for example
`vllm serve <model-dir> --served-model-name Qwen3.5-9B`. Then run each side:

```bash
python -m alphacareer.cycle --data path/to/market --side employer --out runs/employer \
    --llm-url http://127.0.0.1:8000/v1 --model Qwen3.5-9B --cache runs/llm_cache.jsonl
```

The cycle writes `library_round{t}.json`, `traces.jsonl` (the agents' decision traces) and `summary.json`
(per-round validation and test metrics) to `--out`. Options: `--rounds` (T, default 4) and `--general`
(the general-insight schedule; default `2:affil,3:jaccard,4:j2j` for employers and `2:affil,3:role_ever,4:jaccard`
for seekers). Further options are `--j2j` (your own NAICS-2 transition matrix) and `--workers`.

**Replay recorded traces.** The library never changes the agents' calls, so a recorded `traces.jsonl` can
replace them:

```bash
python -m alphacareer.cycle --data path/to/market --side employer --out runs/replay \
    --traces runs/employer/traces.jsonl --llm-url http://127.0.0.1:8000/v1 --model Qwen3.5-9B \
    --cache runs/llm_cache.jsonl
```

The extractor, consolidator and verifier still use the endpoint. With `--cache` holding their earlier
replies, a replay makes no LLM call. Any `prompt -> str` callable can replace the client in
`alphacareer.run(market, llm, side, out)`. The test suite uses a scripted mock.

## Data formats

`--data` is a folder with three JSON lists. Fields not listed here are kept and shown to the agents, except
demographic fields (sex, gender, ethnicity, race, age) and past salaries; a profile shows its current salary.

| file | one entry |
|---|---|
| `postings.json` | `id`, `company`, `role`, `role_family` (SOC major group "11".."55"), `naics2`, `seniority` (1-7), `company_scale` (`Startup(<50)`, `Small(50-200)`, `Medium(200-1k)`, `Large(1k-10k)`, `Enterprise(>10k)` or S/M/L/XL), `salary_low`, `salary_high`, `work_intensity` (low/moderate/high/extreme), `core_skill_requirements` (list), plus free text such as title, responsibilities and qualifications |
| `profiles.json` | `id`, `degree` (high school/associate/bachelor/master/mba/doctor), `skills` (list), `work_history`: list of `{company, role, role_family, naics2, seniority, salary, startdate "YYYY-MM-DD", enddate}`, plus free text such as education and location |
| `scenarios.json` | `id`, `industry` (anchor NAICS-2), `decision_date`, `split` (train/val/test), `postings` (ids), `seekers` (ids), `hires`: list of `{posting, seeker, startdate}` |

Each realized hire gives two agent calls: the employer of the posting ranks all seekers of the scenario,
and the hired seeker ranks all postings. Each posting and each seeker may appear in at most one hire of a
scenario. An agent's industry is the two-digit `naics2` of the posting or of the seeker's most recent job,
else the scenario's `industry`; an agent without either is an error, and so is a market without validation
scenarios. Profiles are read as of the hire's start date (else the decision date), and on the employer side
without the posting's own (company, role). Observations are drawn only from moves dated before the decision
date. A decision trace (one line of `traces.jsonl`) is `{call, side, sid, agent, industry, gt, cands,
scores, rationale}`, with `cands` in the agent's holistic order. The records that the extractor and the
verifier read show a seeker's salary rounded to the nearest 1,000.

## The shipped library

`library/employer.json` and `library/seeker.json` hold L_4, learned on 718 training scenarios: 379 employer
and 409 seeker insights, with the industry weights and the standardization of the features. L_4 was learned
by our experiment code, which used earlier wordings of the Learning and Refinement prompts and matched skill
tokens against whole skills; the files declare this as `"skill_match": "exact"`. The package applies L_4 as
fitted, while a new cycle run learns a new library with the paper's prompts and vocabulary (skill tokens
match as substrings). During Learning, Verification and Calibration the cycle applies an insight only
within its industry, which gives the influences `beta` (the default, used by the case study). After the
last round, β is refit with every insight applied wherever its scope matches (`beta_cross_industry`, loaded
with `Library.load(path, cross_industry=True)`), and the cycle writes both fits to `library_round{T}.json`
and the last round's metrics under both to `summary.json`. The paper's headline tables and its table of
example insights use this refit.

On the recorded agent rankings of the 200 test scenarios (2,354 employer and 2,394 seeker rankings; not
released), the shipped libraries reproduce the paper's headline rows: AlphaCareer (full) with
`Library.load(path, cross_industry=True)` and AlphaCareer (w^(I) only) with every β set to 0. Every cell of
these four rows equals the paper's to four decimals, except five cells of the employer full row:

| Employer, AlphaCareer (full) | R@7 | NDCG@3 | NDCG@5 | NDCG@7 | MRR |
|---|---|---|---|---|---|
| paper | 0.8904 | 0.6780 | 0.7095 | 0.7265 | 0.6816 |
| package | 0.8900 | 0.6779 | 0.7094 | 0.7264 | 0.6815 |

The general insight `E4-GEN-j2j` reads the industry of the candidate's most recent job. When several jobs
share the latest start date, the package takes the last of them in `work_history`, while our experiment
code took the first. This changes j2j in 1,641 of the 90,474 evaluated (posting, candidate) pairs and moves
the realized hire by one place in 14 rankings (7 up, 7 down). With the experiment's j2j values, the package
reproduces every utility and ranking of both sides exactly, under both fits of β. For the same reason,
refitting the shipped employer insights on the recorded decisions moves their β by up to 0.04 (two rows of
the table of example insights become +0.564 and +0.260); the seeker library has no j2j insight. With the
default industry-scoped β, the test rankings give R@1 0.5442 (employer) and 0.7423 (seeker).

Besides the code, the repository releases no raw data, only the two learned libraries, an aggregate
job-to-job transition matrix (`library/j2j_naics2.json`) and one pseudonymized replay of the case study
(`examples/case947.json`: the views and agent outputs of one test scenario). A learned library can contain
values from its input data, such as salaries, skills, employer names or places in its rules and scopes,
and the call ids in `evidence` (which carry your posting and seeker ids and from which the insight ids are
hashed). Review and relabel them before sharing a library, as was done for the shipped ones; `traces.jsonl`
holds the agents' rationales and ids too.

## Citation

If you find this work useful, please cite:

```bibtex
@article{alphacareer2026,
  title   = {Self-evolving Experience Library for Transparent LLM-based Career Recommendation},
  journal = {ACM Transactions on Information Systems},
  year    = {2026},
  note    = {Under review}
}
```
