# AlphaCareer

**Self-evolving Experience Library for Transparent LLM-based Career Recommendation**

AlphaCareer is a theory-guided framework that learns a library of career insights from mismatches between LLM
recommendations and real hires. LLM agents on both market sides score their counterparts along
person–organization fit dimensions, so every ranking becomes a transparent decision trace. A continual
three-phase cycle then builds the library: Learning distills structured insights from ranking errors,
Refinement consolidates insights and verifies them against outcomes, and Calibration quantifies the influence
of each insight and dimension. Insights act as sparse, conditionally fired features rather than prompt text,
so their influence is quantitative and auditable.

## Layout

```
AlphaCareer/
├── alphacareer/
│   ├── prompts.py        agent and library prompts
│   ├── llm.py            LLM client
│   ├── data.py           market, scenarios and observations
│   ├── scope.py          insight scopes
│   ├── features.py       scope and pair features
│   ├── library.py        experience library and utility
│   ├── agents.py         employer and seeker agents
│   ├── learning.py       Learning
│   ├── refinement.py     Refinement
│   ├── calibration.py    Calibration
│   └── cycle.py          self-evolving cycle
├── library/              learned library L_4 and the NAICS-2 transition matrix
├── examples/case947.json case-study scenario
└── tests/                case study and cycle tests
```

## Citation

```bibtex
@article{alphacareer2026,
  title   = {Self-evolving Experience Library for Transparent LLM-based Career Recommendation},
  author  = {Li, Junyi and Li, Donghang and Rong, Can and Zhu, Yuanshao and Guo, Baoshen and
             Prakash, Alok and Wang, Shenhao and Zhao, Jinhua},
  journal = {ACM Transactions on Information Systems},
  year    = {2026},
  note    = {Under review}
}
```
