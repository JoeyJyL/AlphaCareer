"""The market of Sec. 3 and Sec. 6.1: postings, seeker profiles and hiring scenarios S = (J, C, G), the agent
calls they define (Definition 1), the as-of views the library reads, and the observations o_m (Sec. 4.2).
The input files of `Market.load(folder)` are described in README.md, "Data formats".

Each realized hire (j*, c*) gives two calls: the employer of j* ranks all scenario seekers and c* ranks
all scenario postings; a posting or a seeker in two hires of one scenario raises ValueError. The agent's
industry I(x) is the NAICS-2 of the posting (employer) or of the seeker's most recent job, else the
scenario's anchor industry; an agent with neither raises ValueError. as_of = the hire's start date if
given, else the scenario decision date. Profiles are read as of as_of: only positions started strictly
before it, and on the employer side without the posting's own (company, role); the agents see the same cut
profiles, without past salaries, demographics or end dates on/after as_of (current_salary is kept).
"""
import json
import re
from collections import defaultdict
from datetime import date
from pathlib import Path

from .features import code2, load_j2j, pair_features
from .library import Case
from .prompts import DEGREES

DEMOGRAPHICS = ("sex", "gender", "ethnicity", "race", "age")
HISTORY_KEYS = ("company", "role", "role_family", "naics2", "seniority")
POSTING_KEYS = ("company", "role", "role_family", "naics2", "seniority", "company_scale", "salary_low",
                "salary_high", "work_intensity")


def iso_day(s):
    """'YYYY-MM-DD' of a date string ('YYYY-M-D', 'YYYY-MM' = day 1, a time part is ignored), else None."""
    m = re.fullmatch(r"(\d{4})-(\d{1,2})(?:-(\d{1,2}))?(?:[T ].*)?", s.strip()) if isinstance(s, str) else None
    try:
        return date(int(m[1]), int(m[2]), int(m[3] or 1)).isoformat() if m else None
    except ValueError:
        return None


def _dated(profile, as_of=None, exclude=None):
    """[(start, entry)] of the positions started strictly before as_of, oldest first (stable), minus exclude."""
    out = [(iso_day(e.get("startdate")), e) for e in profile.get("work_history") or [] if isinstance(e, dict)]
    as_of = iso_day(as_of) or as_of
    return sorted(((d, e) for d, e in out if d and (as_of is None or d < as_of)
                   and not (exclude and (e.get("company"), e.get("role")) == exclude)), key=lambda t: t[0])


def seeker_view(profile, as_of, exclude=None):
    """What scopes and pair features read of a seeker as of a date: degree, skills, current salary and the
    work history (oldest first) started strictly before as_of, minus entries equal to exclude=(company, role)."""
    hist = [e for _, e in _dated(profile, as_of, exclude)]
    degree = profile.get("degree").strip().lower() if isinstance(profile.get("degree"), str) else None
    return {"id": str(profile["id"]), "degree": degree if degree in DEGREES else None,
            "skills": [s.strip().lower() for s in profile.get("skills") or [] if isinstance(s, str) and s.strip()],
            "salary": hist[-1].get("salary") if hist else None,
            "history": [{k: e.get(k) for k in HISTORY_KEYS} for e in hist]}


def posting_view(posting):
    return {"id": str(posting["id"]), **{k: posting.get(k) for k in POSTING_KEYS},
            "core_skill_requirements": list(posting.get("core_skill_requirements") or [])}


class Market:
    def __init__(self, postings, profiles, scenarios, j2j=None):
        self.postings = {str(p["id"]): p for p in postings}
        self.profiles = {str(p["id"]): p for p in profiles}
        self.scenarios = {s["id"]: s for s in scenarios}
        self._j2j = j2j
        self._calls = {}
        for c in (call for s in scenarios for call in self._scenario_calls(s)):
            if c["industry"] is None:
                raise ValueError(f"{c['call']}: no industry (no two-digit naics2 and no anchor industry)")
            if self._calls.setdefault(c["call"], c) is not c:
                raise ValueError(f"{c['call']}: {c['agent']} is in two hires of scenario {c['sid']}")
        index = defaultdict(list)  # (kind, key) -> [(worker, dated history, position index)]
        for wid, p in self.profiles.items():
            hist = _dated(p)
            for i, (_, e) in enumerate(hist):
                company, role = e.get("company"), e.get("role")
                for key in (("cr", company, role), ("c", company), ("r", role)):
                    if None not in key:
                        index[key].append((wid, hist, i))
        self._index = dict(index)

    @classmethod
    def load(cls, folder, j2j=None):
        read = lambda name: json.loads((Path(folder) / name).read_text(encoding="utf-8"))
        return cls(read("postings.json"), read("profiles.json"), read("scenarios.json"), j2j)

    @property
    def j2j(self):
        return self._j2j if self._j2j is not None else load_j2j()

    def split(self, name):
        return [sid for sid, s in self.scenarios.items() if s.get("split", "train") == name]

    def calls(self, side, sids):
        sids = set(sids)
        return [c for c in self._calls.values() if c["side"] == side and c["sid"] in sids]

    def _scenario_calls(self, s):
        anchor, decided = code2(s.get("industry")), iso_day(s.get("decision_date"))
        for h in s.get("hires") or []:
            j, c = str(h["posting"]), str(h["seeker"])
            if j not in self.postings or c not in self.profiles:
                continue
            as_of = iso_day(h.get("startdate")) or decided
            yield {"call": f"E|{s['id']}|{j}", "side": "employer", "sid": s["id"], "agent": j, "gt": c,
                   "industry": code2(self.postings[j].get("naics2")) or anchor, "as_of": as_of,
                   "pool": [x for x in map(str, s.get("seekers") or []) if x in self.profiles]}
            hist = seeker_view(self.profiles[c], as_of)["history"]
            yield {"call": f"S|{s['id']}|{c}", "side": "seeker", "sid": s["id"], "agent": c, "gt": j,
                   "industry": (code2(hist[-1].get("naics2")) if hist else None) or anchor, "as_of": as_of,
                   "pool": [x for x in map(str, s.get("postings") or []) if x in self.postings]}

    def _exclude(self, call):  # employer side: the posting's own (company, role)
        j = self.postings[call["agent"]]
        key = (j.get("company"), j.get("role"))
        return None if None in key else key

    def views(self, call, ids):
        """(agent view, {counterpart id: view}) of a call, as of call["as_of"]."""
        if call["side"] == "employer":
            ex = self._exclude(call)
            return (posting_view(self.postings[call["agent"]]),
                    {c: seeker_view(self.profiles[c], call["as_of"], ex) for c in ids})
        return (seeker_view(self.profiles[call["agent"]], call["as_of"]),
                {c: posting_view(self.postings[c]) for c in ids})

    def case(self, trace):
        """The trace with the views and pair features of its evaluated counterparts (library.Case)."""
        agent, cps = self.views(self._calls[trace["call"]], trace["cands"])
        j2j, emp = self.j2j, trace["side"] == "employer"
        pair = {c: pair_features(v, agent, j2j) if emp else pair_features(agent, v, j2j) for c, v in cps.items()}
        return Case(trace, agent, cps, pair)

    def _shown_profile(self, profile, as_of, exclude=None):
        hist = _dated(profile, as_of, exclude)
        out = {k: v for k, v in profile.items() if k not in DEMOGRAPHICS and k != "work_history"}
        out["work_history"] = [{k: (None if k == "enddate" and as_of and (iso_day(v) or "") >= as_of else v)
                                for k, v in e.items() if k != "salary"} for _, e in hist]
        out["current_salary"] = hist[-1][1].get("salary") if hist else None
        return out

    def shown(self, call):
        """What the agent LLM reads (Eq. 1): its own posting or profile, and its pool in scenario order."""
        if call["side"] == "employer":
            ex = self._exclude(call)
            return (dict(self.postings[call["agent"]]),
                    [self._shown_profile(self.profiles[c], call["as_of"], ex) for c in call["pool"]])
        return (self._shown_profile(self.profiles[call["agent"]], call["as_of"]),
                [dict(self.postings[c]) for c in call["pool"]])

    def observations(self, call, k=5):
        """o_m: up to k records of comparable workers, positions/moves started strictly before the scenario
        decision date, most recent first, tier by tier; scenario seekers are never observed (Sec. 4.2).
        Employer: past holders of the posting's (company, role), then of its role at other companies of its
        industry. Seeker: the next move of peers who held the seeker's last (company, role), then any role
        at that company, then that role elsewhere."""
        scen = self.scenarios[call["sid"]]
        decided, seen = iso_day(scen.get("decision_date")), set(map(str, scen.get("seekers") or []))
        brief = lambda e, *more: {"role": e.get("role"), "industry": e.get("naics2"), **{m: e.get(m) for m in more}}
        if call["side"] == "employer":
            j = self.postings[call["agent"]]
            company, role = j.get("company"), j.get("role")
            ind = code2(j.get("naics2"))
            other = [r for r in self._index.get(("r", role), ()) if r[1][r[2]][1].get("company") != company
                     and ind and code2(r[1][r[2]][1].get("naics2")) == ind]
            tiers, when = [self._index.get(("cr", company, role), ()), other], lambda h, i: h[i][0]
            make = lambda h, i: {"prior": brief(h[i - 1][1]) if i else None, "held": brief(h[i][1], "seniority")}
        else:
            hist = _dated(self.profiles[call["agent"]], call["as_of"])
            if not hist:
                return []
            company, role = hist[-1][1].get("company"), hist[-1][1].get("role")
            elsewhere = [r for r in self._index.get(("r", role), ()) if r[1][r[2]][1].get("company") != company]
            tiers = [[r for r in t if r[2] + 1 < len(r[1])] for t in
                     (self._index.get(("cr", company, role), ()), self._index.get(("c", company), ()), elsewhere)]
            when = lambda h, i: h[i + 1][0]
            make = lambda h, i: {"from": brief(h[i][1]), "to": brief(h[i + 1][1], "seniority")}
        out = []
        for tier in tiers:
            rows = sorted((r for r in tier if decided and when(r[1], r[2]) < decided), key=lambda r: r[0])
            for wid, h, i in sorted(rows, key=lambda r: when(r[1], r[2]), reverse=True):
                if wid not in seen:
                    seen.add(wid)
                    out.append(make(h, i))
                    if len(out) == k:
                        return out
        return out
