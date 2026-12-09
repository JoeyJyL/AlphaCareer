"""AlphaCareer: two-sided LLM career recommendation with a self-evolving experience library.

Recommendation (Sec. 4): agents f_m (agents.py) score and rank a pool in one call; the library
(library.py) turns the trace into the utility of Eq. 3. Self-evolving cycle (Sec. 5, cycle.py): Learning
(learning.py), Refinement (refinement.py) and Calibration (calibration.py).
"""
from .agents import parse as parse_reply, render as render_prompt
from .calibration import calibrate, fit_beta, fit_weights, standardizer
from .data import Market, posting_view, seeker_view
from .features import GENERAL, GENERAL_SCHEDULE, load_j2j, pair_features, posting_features, seeker_features
from .library import (Case, Insight, K_HIT, Library, aggregate, general_insight, metrics, phi, rank,
                      utility)
from .llm import LLM, parse_json
from .prompts import AXES, SIDE_WORDS, fill
from .scope import implies, match, shared, validate

__all__ = ["AXES", "Case", "GENERAL", "GENERAL_SCHEDULE", "Insight", "K_HIT", "LLM", "Library", "Market",
           "SIDE_WORDS", "aggregate", "assign_rounds", "calibrate", "fill", "fit_beta", "fit_weights",
           "general_insight", "implies", "load_j2j", "match", "metrics", "pair_features", "parse_json",
           "parse_reply", "phi", "posting_features", "posting_view", "rank", "render_prompt", "run",
           "seeker_features", "seeker_view", "shared", "standardizer", "utility", "validate"]


def __getattr__(name):  # the cycle is imported on first use, so `python -m alphacareer.cycle` runs cleanly
    if name in ("run", "assign_rounds"):
        from . import cycle
        return getattr(cycle, name)
    raise AttributeError(f"module 'alphacareer' has no attribute {name!r}")
