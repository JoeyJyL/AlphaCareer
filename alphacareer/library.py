"""The experience library L = (w^(I), E) (Sec. 4.2, Experience) and the ranking of one pool (Sec. 4.3,
Algorithm 1): insights e_k = (r_k, A_k, beta_k), phi_k, the insight term b (Eq. 2), the utility u (Eq. 3)
over the seven features z = (s_1..s_6, 1/h) z-scored with the library's training mean and sd, the
uniform aggregate of L_0 (Algorithm 2), the ranking pi(x) and its metrics (Sec. 6.2, Metrics).

An insight's industry pins its scope: phi_k(x, y) = 1 only if I(x) = I_k and (x, y) in A_k; on the
employer side jd_naics2_in widens the pin. General insights (industry "*") apply in every industry with
the graded phi_k = f_key(x, y). A library's skill_match says how its scopes match skill tokens: "substring"
(the paper's vocabulary, the default) or "exact" (whole skills), as its file declares. `Library.load(path,
cross_industry=True)` drops the pin and uses the influences refit that way (`beta_cross_industry`, the fit
behind the paper's headline tables).
"""
import functools
import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

from . import scope
from .features import GENERAL, load_j2j, pair_features, posting_features, seeker_features
from .prompts import LETTER

K_HIT = 3  # a ranking is a hit iff rank(y*) <= K


def insight_id(side, t, industry, axis_index, rule, applicability, evidence):
    key = json.dumps([rule, applicability, evidence], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()
    return f"{LETTER[side]}{t}-{industry}-{axis_index}-{digest[:10]}"


@dataclass
class Insight:
    """Rule (claim, mechanism, condition_text, inapplicability), scope (applicability), taxonomy cell
    (industry, taxonomy_l1 = the dimension d(k), taxonomy_l2), provenance and the influence beta
    (Appendix A.3, Table "Full schema of a library insight")."""
    id: str
    side: str
    industry: str
    taxonomy_l1: str
    taxonomy_l2: str | None = None
    claim: str = ""
    mechanism: str = ""
    condition_text: str = ""
    inapplicability: str = ""
    applicability: dict = field(default_factory=dict)
    evidence: list = field(default_factory=list)
    n_support_in_call: int = 1
    evidence_strength: str = "single"
    round_created: int = 0
    round_updated: int = 0
    op: str = "extract"
    merged_from: list = field(default_factory=list)
    validity: dict | None = None
    beta: float | None = None
    beta_cross_industry: float | None = None

    @property
    def general(self):
        return self.industry == "*"

    def to_dict(self):
        d = asdict(self)
        if d["beta_cross_industry"] is None:
            del d["beta_cross_industry"]
        return d

    @classmethod
    def from_dict(cls, d):
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def general_insight(side, key, t):
    """The general insight on pair feature `key`, seeded at the calibration stage of round t."""
    return Insight(f"{LETTER[side]}{t}-GEN-{key}", side, "*", applicability={"pair_feature": key},
                   n_support_in_call=0, round_created=t, round_updated=t, op="seed", **GENERAL[side][key])


@dataclass
class Library:
    side: str
    round: int = 0
    weights: dict = field(default_factory=dict)  # {industry: [w_1..w_6, w_r]} over z-scored features
    std: dict | None = None                     # {"mu": [7], "sd": [7]} of the training features
    insights: list = field(default_factory=list)
    hyper: dict = field(default_factory=lambda: {"mu": None, "lambda": None})
    skill_match: str = "substring"              # or "exact": how scopes match skill tokens (scope.match)
    cross_industry: bool = False
    meta: dict = field(default_factory=dict)    # other top-level fields of a loaded file, kept on save

    def __post_init__(self):
        if self.skill_match not in ("substring", "exact"):
            raise ValueError(f"skill_match must be 'substring' or 'exact', not {self.skill_match!r}")

    @classmethod
    def uniform(cls, side):
        """L_0: uniform weights and no insights; u = the aggregate Agg of `aggregate`."""
        return cls(side)

    @classmethod
    def load(cls, path, cross_industry=False):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        insights = [Insight.from_dict(x) for x in d.get("insights", [])]
        hyper = d.get("hyper") or {"mu": None, "lambda": None}
        if cross_industry:
            if any(i.beta_cross_industry is None for i in insights):
                raise ValueError(f"{path}: cross_industry=True needs beta_cross_industry on every insight")
            for ins in insights:
                ins.beta = ins.beta_cross_industry
            hyper = d.get("hyper_cross_industry") or hyper
        top = ("side", "round", "skill_match", "weights", "std", "hyper", "insights")
        return cls(d["side"], d.get("round", 0), d.get("weights") or {}, d.get("std"), insights, hyper,
                   d.get("skill_match", "substring"), cross_industry, {k: v for k, v in d.items() if k not in top})

    def save(self, path):
        if self.cross_industry:
            raise ValueError("a library loaded with cross_industry=True is not saved: its beta is beta_cross_industry")
        d = {"side": self.side, "round": self.round, "skill_match": self.skill_match, "weights": self.weights,
             "std": self.std, "hyper": self.hyper, **self.meta, "insights": [i.to_dict() for i in self.insights]}
        Path(path).write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def view_features(side, agent_view, cp_views):
    """Scope features of the agent and of every counterpart view (features.py)."""
    if side == "employer":
        return posting_features(agent_view), {c: seeker_features(v) for c, v in cp_views.items()}
    return seeker_features(agent_view), {c: posting_features(v) for c, v in cp_views.items()}


@dataclass
class Case:
    """One agent decision: its trace (Eq. 1), the as-of views its scopes read, the pair features of the
    evaluated counterparts, and the order pi(x) it received when ranked in its own round."""
    trace: dict
    agent: dict
    cps: dict
    pair: dict | None = None
    order: list | None = None

    @functools.cached_property
    def features(self):
        """(agent features, {counterpart id: features}) for the scopes."""
        return view_features(self.trace["side"], self.agent, self.cps)

    def utility(self, lib):
        return _utility(self.trace, lib, *self.features, self.pair)


def pinned(ins, industry, side):
    """The industry pin: I(x) = I_k (employer side: or I(x) in jd_naics2_in); general insights: any I(x)."""
    return ins.general or industry == ins.industry or (
        side == "employer" and industry in ins.applicability.get("jd_naics2_in", ()))


def phi(ins, side, industry, agent_f, cp_f, pair_row=None, cross_industry=False, skill_match="substring"):
    """phi_k(x, y): graded pair feature of a general insight, else 1[(x, y) in A_k] within the pin."""
    if ins.general:
        return float((pair_row or {}).get(ins.applicability.get("pair_feature"), 0.0))
    if not cross_industry and not pinned(ins, industry, side):
        return 0.0
    seeker_f, posting_f = (cp_f, agent_f) if side == "employer" else (agent_f, cp_f)
    skip = ("jd_naics2_in",) if side == "employer" else ()  # employer side: part of the pin, not of A_k
    return float(scope.match(ins.applicability, seeker_f, posting_f, skip, skill_match))


def phi_rows(case, insights, cross_industry=False, skill_match="substring"):
    """The non-zero phi_k(x, y) of every evaluated counterpart (Calibration; within the industry pin unless
    cross_industry): one {column k: value} per trace["cands"]."""
    tr, (agent_f, cp_f) = case.trace, case.features
    cols = [(k, i) for k, i in enumerate(insights) if cross_industry or pinned(i, tr["industry"], tr["side"])]
    rows = []
    for c in tr["cands"]:
        vals = ((k, phi(i, tr["side"], tr["industry"], agent_f, cp_f[c], (case.pair or {}).get(c), cross_industry,
                        skill_match)) for k, i in cols)
        rows.append({k: v for k, v in vals if v})
    return rows


def aggregate(trace):
    """Agg(y) = (sum_d s_d(y) + 10 (n - h(y)) / (n - 1)) / 7, n = number of evaluated counterparts
    (n = 1: rank score 10): the uniform weights of L_0 and the case tables' "Agg." (missing scores skipped)."""
    n, out = len(trace["cands"]), {}
    for i, c in enumerate(trace["cands"]):
        terms = [float(s) for s in trace["scores"][c] if s is not None]
        terms.append(10.0 * (n - 1 - i) / (n - 1) if n > 1 else 10.0)
        out[c] = math.fsum(terms) / len(terms)
    return out


def zrow(trace, i, std):
    """z of the i-th evaluated counterpart: (s_1..s_6, 1/h) standardized, a missing score -> 0."""
    x = list(trace["scores"][trace["cands"][i]]) + [1.0 / (i + 1)]
    return [0.0 if v is None else (float(v) - m) / s for v, m, s in zip(x, std["mu"], std["sd"])]


def base_utilities(trace, weights, std):
    """u^0 = w^(I) . z per evaluated counterpart (Eq. 3 without b); Agg when I(x) has no weights."""
    w = weights.get(trace["industry"]) if std else None
    if w is None:
        agg = aggregate(trace)
        return [agg[c] for c in trace["cands"]]
    return [math.fsum(wj * zj for wj, zj in zip(w, zrow(trace, i, std))) for i in range(len(trace["cands"]))]


def _utility(trace, lib, agent_f, cp_f, pair):
    active = [i for i in lib.insights if i.beta and (lib.cross_industry or pinned(i, trace["industry"], lib.side))]
    out = {}
    for c, b0 in zip(trace["cands"], base_utilities(trace, lib.weights, lib.std)):
        fired = []
        for ins in active:
            v = phi(ins, lib.side, trace["industry"], agent_f, cp_f[c], (pair or {}).get(c), lib.cross_industry,
                    lib.skill_match)
            if v:
                fired.append((ins.id, ins.beta * v))
        b = math.fsum(x for _, x in fired)
        out[c] = {"base": b0, "ins": b, "u": b0 + b, "fired": sorted(fired, key=lambda f: (-abs(f[1]), f[0]))}
    return out


def utility(trace, lib, agent_view, cp_views, pair=None):
    """Eq. 2-3 for every evaluated counterpart: {id: {"base", "ins" (= b), "u", "fired": [(insight id,
    beta_k phi_k)]}}. `pair` = precomputed pair features {id: {...}}, else computed from the views with the
    shipped j2j matrix."""
    if pair is None and any(i.general and i.beta for i in lib.insights):
        j2j = load_j2j()
        pair = {c: pair_features(v, agent_view, j2j) if trace["side"] == "employer"
                else pair_features(agent_view, v, j2j) for c, v in cp_views.items()}
    return _utility(trace, lib, *view_features(trace["side"], agent_view, cp_views), pair)


def rank(trace, u):
    """pi(x): evaluated counterparts by descending u (floats or `utility` rows), ties by h, then id."""
    h = {c: i for i, c in enumerate(trace["cands"])}
    val = {c: u[c]["u"] if isinstance(u[c], dict) else u[c] for c in trace["cands"]}
    return sorted(trace["cands"], key=lambda c: (-val[c], h[c], c))


def metrics(ranks, ks=(1, 3, 5, 7)):
    """R@k, NDCG@k (one relevant item: 1/log2(r + 1) if r <= k; k > 1) and MRR of the ranks of y*."""
    n = max(len(ranks), 1)
    out = {f"R@{k}": sum(r <= k for r in ranks) / n for k in ks}
    out.update({f"NDCG@{k}": math.fsum(1 / math.log2(r + 1) for r in ranks if r <= k) / n for k in ks if k > 1})
    out.update({"MRR": math.fsum(1 / r for r in ranks) / n, "n": len(ranks)})
    return out
