"""Calibration: influence quantification (Sec. 5.4) with the settings of Sec. 6.2 (Implementation).

Both stages learn from the pairs P(x) = {(y*, y-)}: y* against every other evaluated counterpart of each
agent of S^(1:t). Weights (Eq. 4): the RankNet loss on the base utility with a ridge mu/2 ||w||^2, solved
per industry by damped Newton from w = 0. Influences (Eq. 5): with the weights frozen, the residual
pairwise loss with lambda ||beta||_1 (pairs with Delta Phi = 0 dropped, phi_k under the library's
skill_match), solved by accelerated proximal gradient descent (FISTA, `fit_beta`) on the column-equilibrated
problem along a descending lambda path with warm starts. mu is selected first (beta = 0), then lambda, on
the validation scenarios by mean(R@1, R@3), then MRR; ties go to the larger penalty. All sums are in sum
units. After the last round, `refit_cross_industry` refits beta the same way with every insight applied
wherever its scope matches (beta_cross_industry, the fit behind the paper's headline tables).
"""
import math
from collections import defaultdict
from dataclasses import replace

import numpy as np
import scipy.sparse as sp
from scipy.special import expit

from .library import Library, base_utilities, phi_rows, rank, zrow

MU_GRID = (1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3)
LAMBDA_GRID = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0)
STEP, TOL, PATIENCE, MAX_ITER = 0.5, 1e-9, 20, 2500  # fit_beta (FISTA)
EPS = 16 * np.finfo(float).eps  # relative rounding floor of a sum of losses


def standardizer(traces):
    """Training mean and population sd of z's seven features over every evaluated counterpart (missing
    scores skipped; sd < 1e-9 -> 1)."""
    cols = [[] for _ in range(7)]
    for tr in traces:
        for i, c in enumerate(tr["cands"]):
            for j, v in enumerate(list(tr["scores"][c]) + [1.0 / (i + 1)]):
                if v is not None:
                    cols[j].append(float(v))
    mu = [math.fsum(v) / len(v) if v else 0.0 for v in cols]
    sd = [math.sqrt(math.fsum((x - m) ** 2 for x in v) / len(v)) if v else 1.0 for v, m in zip(cols, mu)]
    return {"mu": mu, "sd": [s if s >= 1e-9 else 1.0 for s in sd]}


def fit_weights(D, mu, tol=1e-9, max_iter=200):
    """Eq. 4 for one industry: argmin_w sum_p log(1 + exp(-D_p . w)) + mu/2 ||w||^2, D_p = z(y*) - z(y-)."""
    w = np.zeros(D.shape[1])
    m = D @ w
    loss = np.logaddexp(0.0, -m)
    for _ in range(max_iter):
        s = expit(-m)
        g = mu * w - D.T @ s
        step = np.linalg.solve((D.T * (s * (1.0 - s))) @ D + mu * np.eye(len(w)), -g)
        dec = -g @ step  # squared Newton decrement
        if dec / 2 < tol:
            break
        t = 1.0
        while t >= 1e-14:  # backtracking (Armijo) on the exact objective difference
            w2 = w + t * step
            m2 = D @ w2
            loss2 = np.logaddexp(0.0, -m2)
            if np.sum(loss2 - loss) + 0.5 * mu * (w2 - w) @ (w2 + w) <= -0.1 * t * dec:
                break
            t /= 2
        else:
            break
        w, m, loss = w2, m2, loss2
    return w


def fit_beta(delta0, dphi, lam, beta0=None):
    """Eq. 5: argmin_b sum_p log(1 + exp(-(Delta0_p + DeltaPhi_p . b))) + lam ||b||_1 by FISTA on theta_k =
    ||DeltaPhi_k|| b_k (penalty lam / ||DeltaPhi_k||, the same minimizer) with backtracking and function-value
    adaptive restart: the step starts at STEP = 0.5 (L = 2); each iteration first tries the last step / 0.9
    and halves it until sufficient decrease (up to a float-rounding slack, so it cannot loop near the
    optimum); an increase of the objective under momentum restarts it. It stops when the
    relative objective change stays below TOL = 1e-9 for PATIENCE = 20 consecutive iterations, or after
    MAX_ITER = 2,500 iterations. Columns without a non-zero entry keep beta_k = 0; beta0 = warm start."""
    dphi = sp.csr_matrix(dphi)
    norms = np.sqrt(np.asarray(dphi.multiply(dphi).sum(axis=0)).ravel())
    scale = np.where(norms > 0, norms, 1.0)
    A = (dphi @ sp.diags(1.0 / scale)).tocsr()
    At, pen = A.T.tocsr(), lam / scale
    x = np.zeros(A.shape[1]) if beta0 is None else np.where(norms > 0, np.asarray(beta0, float) * scale, 0.0)
    m_x = delta0 + A @ x
    l_x = np.logaddexp(0.0, -m_x)
    F_x = l_x.sum() + pen @ np.abs(x)
    y, m_y, l_y, t, step, stall, momentum = x, m_x, l_x, 1.0, STEP, 0, False
    for _ in range(MAX_ITER):
        g, floor = -(At @ expit(-m_y)), EPS * l_y.sum()
        step /= 0.9
        for _ in range(100):  # backtracking: halve the step until sufficient decrease, up to rounding
            v = y - step * g
            x_new = np.sign(v) * np.maximum(np.abs(v) - step * pen, 0.0)  # proximal step (soft-thresholding)
            m_new = delta0 + A @ x_new
            l_new = np.logaddexp(0.0, -m_new)
            d = x_new - y
            dl, gd, dd = l_new - l_y, g @ d, d @ d
            if dl.sum() <= gd + dd / (2 * step) + floor + 1e-12 * (np.abs(dl).sum() + abs(gd) + dd / step):
                break
            step /= 2
        F_new = l_new.sum() + pen @ np.abs(x_new)
        if momentum and F_new > F_x + EPS * max(abs(F_x), 1.0):  # adaptive restart
            y, m_y, l_y, t, momentum = x, m_x, l_x, 1.0, False
            continue
        rel = abs(F_x - F_new) / max(abs(F_x), abs(F_new), 1e-300)
        t_new = (1.0 + math.sqrt(1.0 + 4.0 * t * t)) / 2.0
        coef = (t - 1.0) / t_new
        y, m_y = x_new + coef * (x_new - x), m_new + coef * (m_new - m_x)  # margins are affine in theta
        l_y = np.logaddexp(0.0, -m_y) if coef > 0 else l_new
        x, m_x, l_x, F_x, t, momentum = x_new, m_new, l_new, F_new, t_new, coef > 0
        stall = stall + 1 if rel < TOL else 0
        if stall >= PATIENCE:
            break
    return x / scale


def _residual(train, rows, weights, std, k):
    """Delta^0 = u^0(y*) - u^0(y-) of every pair and its sparse Delta Phi row (rows equal to 0 dropped)."""
    d0, data, cols, ptr = [], [], [], [0]
    for case, R in zip(train, rows):
        tr = case.trace
        g, base = tr["cands"].index(tr["gt"]), base_utilities(tr, weights, std)
        for i in range(len(R)):
            diff = {c: R[g].get(c, 0.0) - R[i].get(c, 0.0) for c in sorted(set(R[g]) | set(R[i]))}
            diff = {c: v for c, v in diff.items() if v != 0.0}
            if i != g and diff:
                d0.append(base[g] - base[i])
                cols += diff
                data += diff.values()
                ptr.append(len(cols))
    return np.array(d0), sp.csr_matrix((data, cols, ptr), shape=(len(d0), k))


def _select_key(cases, weights, std, rows=None, beta=None):
    """(hits at 1 + hits at 3, sum of 1/rank) on validation: mean(R@1, R@3), then MRR."""
    hits, rr = 0, []
    for n, case in enumerate(cases):
        tr = case.trace
        u = base_utilities(tr, weights, std)
        if rows is not None:
            u = [b0 + math.fsum(beta[c] * v for c, v in row.items() if beta[c]) for b0, row in zip(u, rows[n])]
        r = rank(tr, dict(zip(tr["cands"], u))).index(tr["gt"]) + 1
        hits += (r <= 1) + (r <= 3)
        rr.append(1.0 / r)
    return hits, math.fsum(rr)


def _influences(train, val, insights, weights, std, cross_industry=False, skill_match="substring"):
    """Eq. 5 with the weights frozen along the descending lambda path (warm starts): (beta, lambda* on `val`)."""
    if not insights:
        return np.zeros(0), None
    rows = [[phi_rows(c, insights, cross_industry, skill_match) for c in cases] for cases in (train, val)]
    delta0, dphi = _residual(train, rows[0], weights, std, len(insights))
    path, b = {}, None
    for lam in sorted(LAMBDA_GRID, reverse=True):
        b = path[lam] = fit_beta(delta0, dphi, lam, b)
    lam = max(LAMBDA_GRID, key=lambda l: (*_select_key(val, weights, std, rows[1], path[l]), l))
    return path[lam], lam


def calibrate(train, val, insights, side, t, skill_match="substring"):
    """L_t with `skill_match`: weights for every industry of S^(1:t) (`train` cases) and the influences of
    `insights`, mu and lambda selected on the validation cases `val`."""
    if not val:
        raise ValueError("Calibration selects mu and lambda on validation cases, and there are none")
    std = standardizer([c.trace for c in train])
    pairs = defaultdict(list)
    for case in train:
        tr = case.trace
        z, g = [zrow(tr, i, std) for i in range(len(tr["cands"]))], tr["cands"].index(tr["gt"])
        pairs[tr["industry"]] += [np.subtract(z[g], z[i]) for i in range(len(z)) if i != g]
    fits = {mu: {ind: fit_weights(np.array(rows), mu).tolist() for ind, rows in sorted(pairs.items())}
            for mu in MU_GRID}
    mu = max(MU_GRID, key=lambda m: (*_select_key(val, fits[m], std), m))
    beta, lam = _influences(train, val, insights, fits[mu], std, skill_match=skill_match)
    return Library(side, t, fits[mu], std, [replace(i, beta=float(b)) for i, b in zip(insights, beta)],
                   {"mu": mu, "lambda": lam}, skill_match)


def refit_cross_industry(lib, train, val):
    """beta_cross_industry: Eq. 5 refit with lib's weights and std frozen and every insight applied wherever its
    scope matches (no industry pin, lib.skill_match), lambda selected on `val` as in `calibrate`. Returns lib with
    it set on every insight and hyper_cross_industry = {mu, lambda*} (a top-level field of the saved file)."""
    if not val:
        raise ValueError("Calibration selects lambda on validation cases, and there are none")
    beta, lam = _influences(train, val, lib.insights, lib.weights, lib.std, True, lib.skill_match)
    return replace(lib, insights=[replace(i, beta_cross_industry=float(b)) for i, b in zip(lib.insights, beta)],
                   meta={**lib.meta, "hyper_cross_industry": {"mu": lib.hyper["mu"], "lambda": lam}})
