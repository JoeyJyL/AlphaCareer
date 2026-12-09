"""Scopes A_k over the applicability vocabulary of the extraction prompt (Sec. 5.2, Appendix A.4).

A scope is a conjunction of conditions on structured fields of the seeker (seeker_*) and of the posting
(jd_*): AND across keys, ANY within a list, inclusive bounds. Skill tokens match as case-insensitive
substrings of the seeker's skills, or as whole skills under skill_match="exact" (a mode a library may
declare); jd_salary_min / jd_salary_max test the salary band (top >= min, bottom <= max); a company-scale
value is a paper code S/M/L/XL or one of the five full size classes, compared exactly; the three *_none keys
hold when no listed value matches. On the employer side jd_naics2_in only widens the industry pin
(library.pinned): it is not a posting condition, and `shared` / `implies` treat it as widening. `match` gives
phi_k(x, y) = 1[(x, y) in A_k] on canonical scopes (an unknown key or a non-numeric bound fails closed);
`validate` accepts a new scope only if every condition is executable; `shared` and `implies` serve
Consolidation (Sec. 5.3).
"""
from .features import code2, num, scale_class
from .prompts import DEGREES, INTENSITIES, SOC_MAJOR

KEYS = {  # key -> (entity, kind, feature)
    "seeker_seniority_min": ("seeker", "min", "seniority"), "seeker_seniority_max": ("seeker", "max", "seniority"),
    "seeker_degree_in": ("seeker", "in", "degree"), "seeker_skills_any": ("seeker", "substr", "skills"),
    "seeker_n_jobs_min": ("seeker", "min", "n_jobs"), "seeker_n_jobs_max": ("seeker", "max", "n_jobs"),
    "seeker_current_salary_min": ("seeker", "min", "current_salary"),
    "seeker_current_salary_max": ("seeker", "max", "current_salary"),
    "seeker_role_family_in": ("seeker", "in", "role_family"),
    "seeker_past_naics2_any": ("seeker", "any", "past_naics2"),
    "jd_naics2_in": ("jd", "in", "naics2"), "jd_role_family_in": ("jd", "in", "role_family"),
    "jd_seniority_min": ("jd", "min", "seniority"), "jd_seniority_max": ("jd", "max", "seniority"),
    "jd_company_scale_in": ("jd", "scale", "company_scale"), "jd_work_intensity_in": ("jd", "in", "work_intensity"),
    "jd_salary_min": ("jd", "band_min", "salary"), "jd_salary_max": ("jd", "band_max", "salary"),
    "seeker_skills_none": ("seeker", "no_substr", "skills"),
    "seeker_past_naics2_none": ("seeker", "none", "past_naics2"),
    "jd_role_family_none": ("jd", "not_in", "role_family"),
}
BOUNDS = ("min", "max", "band_min", "band_max")
NEGATIVE = ("no_substr", "none", "not_in")
CODES = ("S", "M", "L", "XL")


def _values(v):
    return [v] if isinstance(v, str) else list(v) if isinstance(v, (list, tuple, set, frozenset)) else []


def _test(kind, feature, v, f, exact):
    if kind in BOUNDS:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return False
        x = f.get(feature)
        if kind == "band_min":
            x = f["salary_high"] if f.get("salary_high") is not None else f.get("salary_low")
        elif kind == "band_max":
            x = f["salary_low"] if f.get("salary_low") is not None else f.get("salary_high")
        return x is not None and (x >= v if kind.endswith("min") else x <= v)
    vals, x = _values(v), f.get(feature)
    if kind == "in":
        return x is not None and x in vals
    if kind == "not_in":
        return x is not None and x not in vals
    if kind in ("any", "none"):
        hit = bool(x) and any(t in x for t in vals)
        return hit if kind == "any" else x is not None and not hit
    if kind in ("substr", "no_substr"):
        toks = [t.strip().lower() for t in vals if isinstance(t, str) and t.strip()]
        hit = any(t in x if exact else any(t in s for s in x) for t in toks) if x else False
        return hit if kind == "substr" else x is not None and not hit
    if kind == "scale":
        return any(f.get("company_scale") is not None and t.strip().upper() == f["company_scale"]
                   if t.strip().upper() in CODES else
                   scale_class(t) is not None and scale_class(t) == f.get("company_scale_class")
                   for t in vals if isinstance(t, str))
    return False


def match(scope, seeker_f, posting_f, skip=(), skill_match="substring"):
    """True iff the (seeker, posting) features satisfy every condition of the scope (keys in `skip` ignored);
    skill tokens match as substrings of a skill, or with skill_match="exact" as a whole skill."""
    for key, v in scope.items():
        if key in skip:
            continue
        if key not in KEYS:
            return False
        entity, kind, feature = KEYS[key]
        if not _test(kind, feature, v, seeker_f if entity == "seeker" else posting_f, skill_match == "exact"):
            return False
    return True


def _item(feature, kind, t):
    """One list value in canonical form, or None if it does not parse."""
    s = t.strip() if isinstance(t, str) else None
    if feature == "degree":
        return s.lower() if s and s.lower() in DEGREES else None
    if feature == "skills":
        return s.lower() if s else None
    if feature == "role_family":
        c = code2(t)
        if c in SOC_MAJOR:
            return c
        title = s.lower().removesuffix(" occupations") if s else None
        return next((k for k, v in SOC_MAJOR.items() if v.lower() == title), None)
    if feature in ("naics2", "past_naics2"):
        return code2(t)
    if kind == "scale":
        return s.upper() if s and s.upper() in CODES else scale_class(s)
    if feature == "work_intensity":
        return s.lower() if s and s.lower() in INTENSITIES else None
    return None


def _norm(key, v):
    _, kind, feature = KEYS[key]
    if kind in BOUNDS:
        x = num(v[0] if isinstance(v, list) and len(v) == 1 else v)
        if x is None:
            return None
        if feature in ("seniority", "n_jobs"):
            ok = x == int(x) and (1 <= x <= 7 if feature == "seniority" else x >= 0)
            return int(x) if ok else None
        return (int(x) if x == int(x) else x) if x > 0 else None
    vals = [v] if isinstance(v, (str, int)) and not isinstance(v, bool) else v if isinstance(v, list) else []
    out = [_item(feature, kind, t) for t in vals]
    return sorted(set(out)) if out and None not in out else None


def validate(applicability, side, max_keys=4):
    """The canonical scope of a NEW insight of `side`, or None if it is not executable: only vocabulary keys,
    every value parses, >= 1 jd_* and >= 1 seeker_* key (one selects the agents, the other the counterparts,
    on either side; the employer side's jd_naics2_in does not count), at most `max_keys` keys (None = no
    limit), no *_min above its *_max."""
    if not isinstance(applicability, dict) or not applicability:
        return None
    out = {}
    for key, v in applicability.items():
        key = str(key).strip().lower()
        if key not in KEYS or (nv := _norm(key, v)) is None:
            return None
        out[key] = nv
    entities = {KEYS[k][0] for k in out if not (side == "employer" and k == "jd_naics2_in")}
    if entities != {"seeker", "jd"} or (max_keys and len(out) > max_keys):
        return None
    if any(KEYS[k][1] == "min" and k[:-4] + "_max" in out and out[k] > out[k[:-4] + "_max"] for k in out):
        return None
    return dict(sorted(out.items()))


def shared(scopes, side):
    """The conditions every scope has, widened to cover all of them: min of *_min, max of *_max, union of
    positive lists, intersection of *_none lists (MERGE, Sec. 5.3); on the employer side jd_naics2_in is the
    union over the scopes that have it."""
    out = {}
    for key in sorted(set(scopes[0]).intersection(*scopes[1:])):
        kind, vals = KEYS[key][1] if key in KEYS else None, [s[key] for s in scopes]
        if kind in ("min", "band_min"):
            out[key] = min(vals)
        elif kind in ("max", "band_max"):
            out[key] = max(vals)
        elif kind in NEGATIVE:
            out[key] = sorted(set(_values(vals[0])).intersection(*map(_values, vals[1:])))
        elif kind:
            out[key] = sorted(set().union(*map(_values, vals)))
    if side == "employer" and any("jd_naics2_in" in s for s in scopes):
        out["jd_naics2_in"] = sorted(set().union(*(_values(s.get("jd_naics2_in", ())) for s in scopes)))
    return {k: v for k, v in out.items() if v != []}


def implies(narrow, wide, side):
    """True if every pair in scope `narrow` is also in scope `wide` (checked key by key; conservative); on the
    employer side the industries jd_naics2_in adds to the pin must be covered by those of `wide`."""
    if side == "employer":
        if not set(_values(narrow.get("jd_naics2_in", ()))) <= set(_values(wide.get("jd_naics2_in", ()))):
            return False
        wide = {k: v for k, v in wide.items() if k != "jd_naics2_in"}
    for key, w in wide.items():
        if key not in narrow or key not in KEYS:
            return False
        kind, n = KEYS[key][1], narrow[key]
        if kind in ("min", "band_min"):
            ok = n >= w
        elif kind in ("max", "band_max"):
            ok = n <= w
        elif kind == "substr":
            ok = all(any(b in a for b in _values(w)) for a in _values(n))
        elif kind == "no_substr":
            ok = all(any(a in b for a in _values(n)) for b in _values(w))
        elif kind in NEGATIVE:
            ok = set(_values(w)) <= set(_values(n))
        else:
            ok = set(_values(n)) <= set(_values(w))
        if not ok:
            return False
    return True
