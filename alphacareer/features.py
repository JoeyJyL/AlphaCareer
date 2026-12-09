"""Structured features of seekers and postings that insight scopes test (Sec. 5.2, Insight schema), and the
four objective pair features behind the library's general insights (Sec. 6.5, Table "Example insights", and
Sec. 6.6, Case Study): affil (worked at the posting's company), jaccard (skill-word overlap), j2j
(NAICS-2 job-to-job transition probability) and role_ever (held the posting's role before).

Features read the as-of views of data.py: a seeker's "most recent job" is the last entry of its view
history (oldest first). A general insight has phi_k(x, y) = f_key(x, y) in [0, 1] and applies in every
industry; GENERAL holds its rule text per side and GENERAL_SCHEDULE the round of the cycle (Algorithm 2)
whose calibration seeds it.
"""
import functools
import json
import math
import re
from pathlib import Path

from .prompts import DEGREES, INTENSITIES, SCALES

J2J_FILE = Path(__file__).resolve().parent.parent / "library" / "j2j_naics2.json"
GENERAL_SCHEDULE = {"employer": {2: "affil", 3: "jaccard", 4: "j2j"},
                    "seeker": {2: "affil", 3: "role_ever", 4: "jaccard"}}


def num(v):
    """A finite float from a number or numeric string, else None."""
    if isinstance(v, str):
        try:
            v = float(v.strip().replace(",", "").replace("_", ""))
        except ValueError:
            return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    return float(v)


def as_int(v):
    x = num(v)
    return int(x) if x is not None and x == int(x) else None


def as_salary(v):
    x = num(v)
    return x if x is not None and x > 0 else None


def code2(v):
    """A two-digit code string (NAICS-2 or SOC major group), else None."""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    s = "" if v is None or isinstance(v, bool) else str(v).strip()
    return s if re.fullmatch(r"\d{2}", s) else None


def scale_class(v):
    """The company-size class string ("Startup(<50)" ... "Enterprise(>10k)") matching v, ignoring case/space."""
    key = "".join(v.lower().split()) if isinstance(v, str) else None
    return next((c for c in SCALES if "".join(c.lower().split()) == key), None)


def seeker_features(view):
    hist = view.get("history") or []
    last = hist[-1] if hist else {}
    degree = view.get("degree").strip().lower() if isinstance(view.get("degree"), str) else None
    return {"seniority": as_int(last.get("seniority")), "degree": degree if degree in DEGREES else None,
            "n_jobs": len(hist),
            "skills": {s.strip().lower() for s in view.get("skills") or [] if isinstance(s, str) and s.strip()},
            "current_salary": as_salary(view.get("salary")), "role_family": code2(last.get("role_family")),
            "past_naics2": {c for c in (code2(e.get("naics2")) for e in hist) if c}}


def posting_features(view):
    cls, raw = scale_class(view.get("company_scale")), str(view.get("company_scale") or "").strip().upper()
    wi = view.get("work_intensity").strip().lower() if isinstance(view.get("work_intensity"), str) else None
    return {"naics2": code2(view.get("naics2")), "seniority": as_int(view.get("seniority")),
            "role_family": code2(view.get("role_family")),
            "company_scale": SCALES[cls] if cls else (raw if raw in ("S", "M", "L", "XL") else None),
            "company_scale_class": cls,  # kept so that full-class scope values are compared exactly
            "salary_low": as_salary(view.get("salary_low")), "salary_high": as_salary(view.get("salary_high")),
            "work_intensity": wi if wi in INTENSITIES else None}


def tokens(items):
    """Words longer than two characters of a list of strings (lowercase, [^a-z0-9 ] -> space)."""
    if not isinstance(items, (list, tuple)):
        return set()
    return {w for s in items if s is not None
            for w in re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split() if len(w) > 2}


@functools.lru_cache(maxsize=4)
def load_j2j(path=None):
    """The NAICS-2 job-to-job transition matrix {from: {to: p}} (default: the shipped library file)."""
    return json.loads(Path(path or J2J_FILE).read_text(encoding="utf-8"))


def pair_features(seeker_view, posting_view, j2j):
    """affil, jaccard, j2j and role_ever of one (seeker, posting) pair; the history excludes the posting's
    own (company, role)."""
    company, role = posting_view.get("company"), posting_view.get("role")
    hist = [e for e in seeker_view.get("history") or []
            if not (company is not None and role and (e.get("company"), e.get("role")) == (company, role))]
    s, j = tokens(seeker_view.get("skills")), tokens(posting_view.get("core_skill_requirements"))
    to, frm = code2(posting_view.get("naics2")), code2(hist[-1].get("naics2")) if hist else None
    return {"affil": float(company is not None and any(e.get("company") == company for e in hist)),
            "jaccard": len(s & j) / len(s | j) if s | j else 0.0,
            "j2j": float(j2j.get(frm, {}).get(to, 0.0)) if frm and to else 0.0,
            "role_ever": float(isinstance(role, str) and bool(role) and any(e.get("role") == role for e in hist))}


_HISTORY = ("The {who}'s work history before the decision includes a job {what}; the adjustment is beta for such "
            "pairs and 0 otherwise.")
_GRADED = "Graded: the adjustment is beta times "
_CONDITION = {
    "affil": _HISTORY.replace("{what}", "at the posting's company"),
    "jaccard": _GRADED + "the Jaccard similarity of the two skill word sets (0 = no shared word, 1 = the same words).",
    "j2j": _GRADED + ("P(posting's industry | industry of the {who}'s most recent job), from the job-to-job "
                      "transition matrix of NAICS sectors."),
    "role_ever": _HISTORY.replace("{what}", "in the posting's role (at any other company)")}
_EXCEPTION = {
    "affil": "The only past job at the posting's company is exactly the posting's role, or it started on or after the "
             "decision (such jobs are not counted).",
    "jaccard": "Only synonyms or paraphrases are shared (skills are compared word by word; words of one or two "
               "characters are ignored).",
    "j2j": "The most recent job before the decision, or the posting, has no recorded industry.",
    "role_ever": "The only past job in the posting's role is at the posting's own company, or it started on or after "
                 "the decision (such jobs are not counted); postings without a recorded role."}
_TEXT = {  # (dimension, claim, mechanism) per side and feature
    "employer": {
        "affil": ("Industry & Organizational Affiliation Fit",
                  "Candidates who have already worked at the hiring company are hired far more often than their "
                  "ratings suggest.",
                  "A return or internal move (boomerang hire, internal mobility) carries proven performance, known "
                  "culture fit and a lower hiring risk, which ratings of the profile alone under-weight."),
        "jaccard": ("Skill & Requirement Coverage",
                    "Candidates whose listed skills share more words with the posting's core skill requirements are "
                    "hired more often than their ratings suggest.",
                    "Explicit overlap between stated skills and stated requirements is an objective signal of "
                    "requirement coverage that holistic ratings blur."),
        "j2j": ("Industry & Organizational Affiliation Fit",
                "Candidates whose most recent industry commonly feeds the posting's industry are hired more often "
                "than their ratings suggest.",
                "Observed job-to-job flows between sectors measure how transferable experience is and how often "
                "employers of the posting's industry hire from the candidate's industry."),
        "role_ever": ("Role-Trajectory Fit",
                      "Candidates who have already held the posting's role are hired more often than their ratings "
                      "suggest.",
                      "Having done the same job before is direct evidence that the candidate can perform it from day "
                      "one, which ratings of the profile as a whole under-weight.")},
    "seeker": {
        "affil": ("Team / Company Culture Fit",
                  "Job seekers take postings at companies they have worked for before far more often than their "
                  "ratings suggest.",
                  "Returning to a former employer (boomerang move, internal mobility) means known colleagues, culture "
                  "and expectations, so the move is more likely than the posting's ratings imply."),
        "jaccard": ("Competition-Aware Self-Assessment",
                    "Job seekers take postings whose core skill requirements share more words with their own skills "
                    "more often than their ratings suggest.",
                    "A seeker who covers the stated requirements is more likely to be hired, and so to take the job, "
                    "than a self-assessment that ignores the overlap implies."),
        "j2j": ("Industry Outlook & Risk",
                "Job seekers move to postings in industries that commonly follow their most recent industry more "
                "often than their ratings suggest.",
                "Sector moves are path-dependent: the observed job-to-job transition probability captures how common "
                "and how feasible the move is."),
        "role_ever": ("Career Growth & Progression",
                      "Job seekers take postings in a role they have held before more often than their ratings "
                      "suggest.",
                      "Careers are path-dependent: staying in a familiar role keeps the seeker's experience fully "
                      "valuable and the move low-risk, so it is more likely than the posting's ratings imply.")}}
GENERAL = {side: {key: {"taxonomy_l1": l1, "claim": claim, "mechanism": mechanism,
                        "condition_text": _CONDITION[key].replace("{who}", "candidate" if side == "employer" else side),
                        "inapplicability": _EXCEPTION[key]}
                  for key, (l1, claim, mechanism) in texts.items()}
           for side, texts in _TEXT.items()}  # general-insight rule texts (six verbatim from the shipped library)
