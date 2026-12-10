# AlphaCareer

**Self-evolving Experience Library for Transparent LLM-based Career Recommendation**

AlphaCareer is a theory-guided framework that learns a library of career insights from the mismatches between
LLM recommendations and real hires. Given a decision trace reconstructed along empirically validated
person–organization fit dimensions, AlphaCareer runs a continual three-phase cycle: a Learning phase that
distills structured insights from ranking errors; a Refinement phase that consolidates insights and verifies
their validity against outcomes; and a Calibration phase that quantifies the influence of each insight and
ranking dimension. Insights therefore act as sparse, conditionally fired features rather than prompt text,
making their influence quantitative and auditable.

## Framework

**Two-sided agents.** LLM agents on both market sides rank their counterparts along theory-informed
person–organization fit dimensions. The employer judges a candidate on skill coverage, education, seniority,
role trajectory, industry affiliation, and compensation. The seeker judges a posting on career growth,
compensation, industry outlook, culture fit, commute and relocation, and a self-assessment of competitiveness.
The agent scores and ranks its whole pool in a single LLM call (Eq. 1), and sees up to five observations of
comparable workers, all drawn from records dated before the scenario.

**Experience library.** The experience library $\mathcal{L}=(\mathbf{w}^{(I)},\mathcal{E})$ holds the industry
weights $\mathbf{w}^{(I)}$ and a set of insights $\mathcal{E}$. An insight is a triple
$e_k=(r_k,\mathcal{A}_k,\beta_k)$: a rule $r_k$ in natural language stating what the market rewards or
penalizes, a scope $\mathcal{A}_k$ stating when it applies, and an influence $\beta_k$ on the utility of the
pair. The dimension scores, the holistic rank, and the insight term are combined into a utility by a linear
rule (Eq. 3):

$$u_m(y\mid x)=\sum_{d} w^{(I)}_{m,d}\,s_{m,d}(y\mid x)+w^{(I)}_{m,\mathrm{r}}\,h_m(y\mid x)^{-1}+b_m(y\mid x).$$

The agent ranks its pool by $u_m(\cdot\mid x)$; a ranking is a *hit* if the realized counterpart $y^\ast$
appears among the top $K=3$ positions and a *mismatch* otherwise.

**Self-evolving cycle** (Algorithm 2). In round $t$, the agents rank the incoming scenarios $\mathcal{S}^{(t)}$
with the library $\mathcal{L}_{t-1}$.

- **Learning.** For each mismatch, an extractor LLM receives the complete record of the failed ranking: the
  agent's own profile, the counterparts ranked above the realized one, the realized counterpart itself, the
  counterparts ranked just below it, and the per-dimension gap between the mean score of the counterparts
  above and the score of $y^\ast$. It also sees the current insights of the industry, and generates new
  insights absent from the library. Each insight is filed under the dimension where the score gaps
  concentrate, and carries an executable scope over the structured fields of both sides.
- **Refinement.** Within each taxonomy cell (industry, dimension), an LLM merges redundant rules that make
  similar claims and aggregates scattered rules that each capture part of one regularity. A verifier LLM then
  reads up to $M=30$ applicable rankings of each rule and decides for each whether the realized outcome
  supports the rule, contradicts it, or is inconclusive. A rule is retained if its supporting judgments
  outnumber the contradicting ones.
- **Calibration.** The weights $\mathbf{w}^{(I)}$ of each industry are fitted with the RankNet loss (Eq. 4).
  With the weights frozen, the influences $\beta_k$ are fitted on what the base leaves unexplained, by a
  residual pairwise problem with an $L_1$ penalty (Eq. 5). The penalties $\mu$ and $\lambda$ are selected on
  held-out scenarios.

From round 2 on, each round also seeds one *general insight*, which applies in all industries and fires on an
objective pair feature: prior affiliation with the hiring company (`affil`), skill overlap (`jaccard`), the
job-to-job transition probability between NAICS sectors (`j2j`), or a role held before (`role_ever`).

## Layout

```
AlphaCareer/
├── alphacareer/
│   ├── prompts.py       # the prompts of Appendix A, side words, dimensions
│   ├── llm.py           # client for a vLLM (OpenAI-compatible) endpoint, disk cache, JSON parsing
│   ├── data.py          # Market: postings, profiles, scenarios -> agent calls, as-of views, observations
│   ├── scope.py         # applicability vocabulary: validate, match (phi), shared, implies
│   ├── features.py      # scope features and the general pair features (affil, jaccard, j2j, role_ever)
│   ├── library.py       # Insight, Library, phi, utility (Eq. 2-3), L_0 aggregate, rank, metrics
│   ├── agents.py        # employer / seeker agents (Eq. 1): prompt -> decision trace
│   ├── learning.py      # Learning: insight extraction (Sec. 5.2)
│   ├── refinement.py    # Refinement: consolidation and verification (Sec. 5.3)
│   ├── calibration.py   # Calibration: Eq. 4 and Eq. 5, selection of mu and lambda (Sec. 5.4)
│   └── cycle.py         # Algorithm 2 and its command line
├── library/
│   ├── employer.json    # the final library L_4, employer side
│   ├── seeker.json      # the final library L_4, seeker side
│   └── j2j_naics2.json  # NAICS-2 job-to-job transition matrix (aggregate)
├── examples/
│   └── case947.json     # the anonymized case-study scenario (Sec. 6.6, Appendix C)
└── tests/
    ├── test_case_study.py   # the case-study tables with the shipped library
    └── test_cycle.py        # Algorithm 2 end to end on a synthetic market with a scripted mock LLM
```

## Quick start

Python >= 3.10 with numpy >= 1.24 and scipy >= 1.10 (`pip install -r requirements.txt`); tested with
Python 3.11-3.12. Run all commands from the repository root. The tests need no GPU, LLM or network.

```bash
python -m unittest discover -s tests -v   # all tests
python tests/test_case_study.py           # print the two case-study tables and the example insights, then test
```

**Rank a pool with the learned library.** This ranks the employer pool of the case study:

```python
import json
import alphacareer as ac

case = json.load(open("examples/case947.json"))["employer"]
cps = sorted(case["counterparts"], key=lambda c: c["h"])  # the LLM's own ranking: h = 1, 2, ...
trace = {"side": "employer", "industry": case["industry"], "cands": [c["id"] for c in cps],
         "scores": {c["id"]: c["scores"] for c in cps}}  # the six dimension scores of each counterpart
lib = ac.Library.load("library/employer.json")
res = ac.utility(trace, lib, case["agent"], {c["id"]: c["view"] for c in cps})
order = ac.rank(trace, res)  # pi(x); res[y] = {"base", "ins", "u", "fired"}
print(order[:3], order.index(case["gt"]) + 1)  # the realized hire B ranks first
```

`trace["cands"]` lists the evaluated counterparts in the LLM's own holistic order h. Ranking by it alone
gives the Qwen3.5-9B row of the performance tables. The initial library $\mathcal{L}_0$ =
`Library.uniform(side)`, with uniform weights and no insights, ranks by the uniform aggregate of the six scores
and the holistic rank, the "Agg." column of the case-study tables. With a `Market` and recorded traces,
`market.case(trace).utility(lib)` builds the views itself.

**Run the cycle on your data.** The agents run Qwen3.5-9B served by vLLM, with thinking disabled and a
temperature of 0.2; the extractor, the consolidator, and the verifier use the same model. Serve it as an
OpenAI-compatible endpoint, for example `vllm serve <model-dir> --served-model-name Qwen3.5-9B`, and run each
side:

```bash
python -m alphacareer.cycle --data path/to/market --side employer --out runs/employer \
    --llm-url http://127.0.0.1:8000/v1 --model Qwen3.5-9B --cache runs/llm_cache.jsonl
```

The cycle writes `library_round{t}.json`, `traces.jsonl` (the agents' decision traces) and `summary.json`
(per-round validation and test metrics: R@1, R@3, R@5, R@7, NDCG@3, NDCG@5, NDCG@7 and MRR) to `--out`.
Options: `--rounds` (T, default 4) and `--general` (the general-insight schedule; default
`2:affil,3:jaccard,4:j2j` for employers and `2:affil,3:role_ever,4:jaccard` for seekers). Further options are
`--j2j` (your own NAICS-2 transition matrix) and `--workers`.

**Replay recorded traces.** The library acts on the utility, not on the prompt, so a recorded `traces.jsonl`
can replace the agents' calls:

```bash
python -m alphacareer.cycle --data path/to/market --side employer --out runs/replay \
    --traces runs/employer/traces.jsonl --llm-url http://127.0.0.1:8000/v1 --model Qwen3.5-9B \
    --cache runs/llm_cache.jsonl
```

The extractor, consolidator and verifier still use the endpoint. With `--cache` holding their earlier
replies, a replay makes no LLM call. Any `prompt -> str` callable can replace the client in
`alphacareer.run(market, llm, side, out)`. The test suite uses a scripted mock.

## Settings

| | |
|---|---|
| Mismatch cutoff | $K=3$ |
| Learning record | the top 3 counterparts ranked above $y^\ast$, $y^\ast$, the 2 just below it; at most 3 new insights per mismatch |
| Verification | up to $M=30$ applicable rankings per rule; keep $n^{+}_k>n^{-}_k$ |
| Standardization | the dimension scores and $h^{-1}$, with their training mean and standard deviation |
| Weight penalty | $\mu\in\{10^{-2},10^{-1},1,10,10^{2},10^{3}\}$ |
| Influence penalty | $\lambda\in\{0.5,1,2,5,10,20,50,100,200\}$ |
| Selection | on the validation scenarios by the mean of R@1 and R@3 (then MRR) |
| Influence solver | accelerated proximal gradient descent (FISTA) with backtracking: initial step size 0.5, at most 2,500 iterations, warm-started along the descending $\lambda$ grid |

## Data formats

`--data` is a folder with three JSON lists. Fields not listed here are kept and shown to the agents, except
demographic fields (sex, gender, ethnicity, race, age) and past salaries; a profile shows its current salary.

| file | one entry |
|---|---|
| `postings.json` | `id`, `company`, `role`, `role_family` (SOC major group "11".."55"), `naics2`, `seniority` (1-7), `company_scale` (`Startup(<50)`, `Small(50-200)`, `Medium(200-1k)`, `Large(1k-10k)`, `Enterprise(>10k)` or S/M/L/XL), `salary_low`, `salary_high`, `work_intensity` (low/moderate/high/extreme), `core_skill_requirements` (list), plus free text such as title, responsibilities and qualifications |
| `profiles.json` | `id`, `degree` (high school/associate/bachelor/master/mba/doctor), `skills` (list), `work_history`: list of `{company, role, role_family, naics2, seniority, salary, startdate "YYYY-MM-DD", enddate}`, plus free text such as education and location |
| `scenarios.json` | `id`, `industry` (anchor NAICS-2), `decision_date`, `split` (train/val/test), `postings` (ids), `seekers` (ids), `hires`: list of `{posting, seeker, startdate}` |

A scenario $\mathcal{S}=(\mathcal{J},\mathcal{C},\mathcal{G})$ is one hiring episode: the open postings, the
pool of competing seekers, and the realized hires. Each realized hire gives two agent calls: the employer of
the posting ranks all seekers of the scenario, and the hired seeker ranks all postings. Each posting and each
seeker may appear in at most one hire of a scenario. An agent's industry is the two-digit `naics2` of the
posting or of the seeker's most recent job, else the scenario's `industry`; an agent without either is an
error, and so is a market without validation scenarios. To prevent leakage, profiles are read as of the
hire's start date (else the decision date), and on the employer side without the posting's own (company,
role); observations are drawn only from records dated before the decision date. A decision trace (one line of
`traces.jsonl`) is `{call, side, sid, agent, industry, gt, cands, scores, rationale}`, with `cands` in the
agent's holistic order. The records that the extractor and the verifier read show a seeker's salary rounded to
the nearest 1,000.

## The learned library

`library/employer.json` and `library/seeker.json` hold the final library $\mathcal{L}_4$, learned on the
training scenarios: of 800, 80 are held out for validation, two exceptional scenarios are dropped, and the
remaining 718 arrive in $T=4$ batches of about 180 each. $\mathcal{L}_4$ holds the weights of all industries
on each side, together with 379 employer and 409 seeker insights, and the standardization of the features.

Each insight keeps two influences. `beta` is fitted with every insight applied within its industry, as in the
cycle. `beta_cross_industry` is refitted after the last round with every insight applied wherever its scope
matches; `Library.load(path, cross_industry=True)` uses it, and so do the performance tables (Sec. 6.3) and
the table of example insights (Sec. 6.5). A library file also declares how its scopes match skill tokens:
`"skill_match": "exact"` (whole skills, the shipped libraries) or `"substring"` (the default of a new
library).

A learned library can contain values from its input data, such as salaries, skills, employer names or places
in its rules and scopes, and the call ids in `evidence` (which carry your posting and seeker ids and from
which the insight ids are hashed). Review and relabel them before sharing a library; `traces.jsonl` holds the
agents' rationales and ids too.

## Data availability

The employment records come from publicly visible LinkedIn profiles, and all records are anonymized before
analysis. This repository releases the code, the prompts, the learned experience libraries, an aggregate
job-to-job transition matrix, and the anonymized case-study scenario (`examples/case947.json`: the views and
agent outputs of one test scenario). It releases no raw records.

## Citation

If you find this work useful, please cite:

```bibtex
@article{alphacareer2026,
  title   = {Self-evolving Experience Library for Transparent LLM-based Career Recommendation},
  author  = {Li, Junyi and Zhu, Yuanshao and Rong, Can and Li, Donghang and Guo, Baoshen and
             Prakash, Alok and Wang, Shenhao and Zhao, Jinhua},
  journal = {ACM Transactions on Information Systems},
  year    = {2026},
  note    = {Under review}
}
```
