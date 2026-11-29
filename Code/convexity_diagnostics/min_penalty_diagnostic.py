'''
Why can a null-free (convexifying) bet beat "Kelly at every null" in a UI-TS? (see README.md in this folder)

K = 2 Bernoulli strata, w = (1/2, 1/2), eta_0 = 1/2, round robin, sampling with replacement.
C is one-dimensional (eta_2 = 1 - eta_1), so every UI-TS is minimized over a fine grid of eta_1 (spacing 0.002, plus
the true least-favorable null eta*), with each method's exact bets at every grid point (no banding). For Bernoulli
data the Kelly fraction has a closed form, c(p, eta) = (p - eta) / (1 - eta), clipped to [0, c_max], so GRAPA is cheap.

For each method we record, at several times t (total draws),
    star = log M_t(eta*)                    the I-TSM at the TRUE least-favorable null (no minimum)
    min  = log min_eta M_t(eta)             the UI-TS (no running maximum)
    pen  = star - min >= 0                  the price of the minimum over C
and the stopping time tau, the first t with min >= log(1 / alpha) (censored at 2 N_PER).

Methods:
    oracle_kelly        Kelly bet for the true p_k at every eta ("Kelly everywhere"; not computable)
    oracle_nullfree     the Kelly fraction at the true eta*, applied as c*_k / eta at every eta (not computable)
    grapa               predictable Kelly at every eta (Kelly fraction of the past draws, computed at each eta)
    agrapa              AGRAPA at every eta (Bets.agrapa with c = c_max)
    s1_oracle_ref       predictable Kelly fraction at the TRUE eta*, applied as c / eta at every eta
    s1                  S1: predictable Kelly fraction at the lagged minimizer, as in waterfill_uits(strategy = "kelly_ref")
                        (for Bernoulli data the same for n_burn = 0, 1, 2: a Kelly fraction from one past 0/1 draw is
                        0 or c_max whatever the reference null)
    s1_eta0_while_flat  S1, but the reference null is (eta_0, eta_0) while any stratum is flat (its log I-TSM does not
                        depend on eta: all its fractions are 0, or every draw it bet on was 0)
At eta*, oracle_kelly and oracle_nullfree make identical bets, and so do grapa and s1_oracle_ref, so within each pair
star is identical and only pen differs.

Usage: python min_penalty_diagnostic.py [reps (default 300)] [workers (default 9)]; about 1 minute on 9 cores.
Writes min_penalty_diagnostic.csv (one row per design, replicate, and method) next to this script.
'''
import os, sys
for _v in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ.setdefault(_v, "1")
import warnings
from multiprocessing import Pool
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from utils import Bets
warnings.filterwarnings("ignore", category = RuntimeWarning)

C_MAX, ETA_0, THR = 0.9, 0.5, np.log(20)
N_PER = 2000                                   # draws per stratum
CHECK = [100, 400, 1000, 2000, 4000]           # total draws at which to report
METHODS = ["oracle_kelly", "oracle_nullfree", "grapa", "agrapa", "s1_oracle_ref", "s1", "s1_eta0_while_flat"]
DESIGNS = {"(0.45, 0.65)": (0.45, 0.65), "(0.55, 0.55)": (0.55, 0.55), "(0.50, 0.70)": (0.50, 0.70)}


def kelly_c(p, eta):
    '''Kelly fraction for Bernoulli(p) at null eta, clipped to [0, C_MAX]'''
    return np.clip((p - eta) / (1 - eta), 0.0, C_MAX)


def kappa(p, eta):
    '''Kelly growth rate E log(1 - c + c X / eta) at the Kelly fraction, for X ~ Bernoulli(p)'''
    c = kelly_c(p, eta)
    return p * np.log(1 - c + c / eta) + (1 - p) * np.log(1 - c)


def eta_star(p1, p2):
    '''least-favorable null on C (K = 2, w = 1/2, eta_0 = 1/2) and the rate gamma*'''
    fine = np.linspace(1e-4, 1 - 1e-4, 400001)
    obj = 0.5 * kappa(p1, fine) + 0.5 * kappa(p2, 1 - fine)
    i = int(np.argmin(obj))
    return float(fine[i]), float(obj[i])


def grid_for(e1_star):
    g = np.round(np.arange(1, 500) / 500, 6)   # spacing 0.002
    return np.unique(np.r_[g, e1_star])


def lag_mean(x):
    '''mean of x[:i] for the bet on x[i]; nan for i = 0'''
    S = np.r_[0.0, np.cumsum(x)[:-1]]
    j = np.arange(len(x))
    return np.where(j > 0, S / np.maximum(j, 1), np.nan)


def paths_from_terms(T1, T2, i_star):
    '''T_k: (G, n) log-terms for stratum k on its grid; round robin from stratum 0. Returns (min path, path at eta*)'''
    L1 = np.concatenate([np.zeros((T1.shape[0], 1)), np.cumsum(T1, 1)], 1)
    L2 = np.concatenate([np.zeros((T2.shape[0], 1)), np.cumsum(T2, 1)], 1)
    t = np.arange(2 * T1.shape[1] + 1)
    obj = L1[:, (t + 1) // 2] + L2[:, t // 2]
    return obj.min(0), obj[i_star]


def vector_method(method, x, p, e_star, E):
    '''log-terms (G, n) for each stratum, for the methods whose bets can be vectorized over the grid'''
    out = []
    for k in range(2):
        Ek = E[k][:, None]; xk = x[k][None, :]
        if method == "agrapa":
            mu, sd = Bets.lag_welford(x[k])
            mu, sd = mu[None, :], np.maximum(sd, 0.01)[None, :]
            lam = (mu - Ek) / (sd ** 2 + (mu - Ek) ** 2)
            lam = np.maximum(0, np.minimum(lam, C_MAX / (Ek + 1e-5)))
            out.append(np.log1p(lam * (xk - Ek)))
            continue
        if method == "oracle_kelly":
            c = kelly_c(p[k], Ek)
        elif method == "oracle_nullfree":
            c = np.full_like(Ek, kelly_c(p[k], e_star[k]))
        elif method in ["grapa", "s1_oracle_ref"]:
            m = lag_mean(x[k])[None, :]
            ref = Ek if method == "grapa" else e_star[k]
            c = np.where(np.isnan(m), 0.0, kelly_c(np.nan_to_num(m), ref))
        else:
            raise ValueError(method)
        out.append(np.log(1 - c + c * xk / Ek))
    return out


def s1_sequential(x, E, i_star, eta0_while_flat = False, n_burn = 0):
    '''
    S1 on the grid: the fraction for each draw is the Kelly fraction of the stratum's past draws at the reference null,
    which is the grid minimizer of the current log I-TSM, or (eta_0, eta_0) while both strata are flat (as in
    waterfill_uits), while either stratum is flat (eta0_while_flat), or during a burn-in of n_burn draws per stratum.
    As in waterfill_min, a stratum is flat when its log I-TSM does not depend on eta, i.e. c_i x_i = 0 for all its draws
    (all fractions 0, or every draw it bet on was 0); with one stratum flat, the grid minimizer pushes it to the edge of
    C, as water-filling does.
    Returns (min path, path at eta*, list of (stratum, draw number, fraction) for every draw)
    '''
    G = len(E[0]); L = [np.zeros(G), np.zeros(G)]; flat = [True, True]
    n = len(x[0]); cnt = [0, 0]; S = [0.0, 0.0]
    pmin = np.zeros(2 * n + 1); pstar = np.zeros(2 * n + 1); imin = None; fractions = []
    for t in range(1, 2 * n + 1):
        k = (t - 1) % 2; j = cnt[k]
        if (flat[0] and flat[1]) or (eta0_while_flat and (flat[0] or flat[1])) or min(cnt) < n_burn:
            ref = ETA_0
        else:
            ref = E[k][imin]
        c = 0.0 if j == 0 else float(kelly_c(S[k] / j, ref))
        fractions.append((k, j, c))
        xi = x[k][j]
        L[k] += np.log(1 - c + c * xi / E[k])
        flat[k] = flat[k] and c * xi == 0.0
        cnt[k] += 1; S[k] += xi
        obj = L[0] + L[1]
        imin = int(np.argmin(obj)); pmin[t] = obj[imin]; pstar[t] = obj[i_star]
    return pmin, pstar, fractions


def setup(p, rep, n = N_PER):
    '''the grid, eta*, and the data for one replicate (the same data for every method and every script)'''
    e1, _ = eta_star(*p); e_star = (e1, 1 - e1)
    g = grid_for(e1); E = (g, 1 - g); i_star = int(np.argmin(np.abs(g - e1)))
    rng = np.random.default_rng([31, int(round(1000 * p[0])), int(round(1000 * p[1])), rep])
    x = [(rng.random(n) < p[k]).astype(float) for k in range(2)]
    return x, E, i_star, e_star


def run_rep(task):
    design, p, rep = task
    x, E, i_star, e_star = setup(p, rep)
    rows = []
    for method in METHODS:
        if method == "s1":
            pmin, pstar, _ = s1_sequential(x, E, i_star)
        elif method == "s1_eta0_while_flat":
            pmin, pstar, _ = s1_sequential(x, E, i_star, eta0_while_flat = True)
        else:
            pmin, pstar = paths_from_terms(*vector_method(method, x, p, e_star, E), i_star)
        hit = np.flatnonzero(pmin >= THR)
        row = dict(design = design, rep = rep, method = method, tau = int(hit[0]) if hit.size else 2 * N_PER,
            censored = hit.size == 0)
        for t in CHECK:
            row[f"min_{t}"] = pmin[t]; row[f"star_{t}"] = pstar[t]
        rows.append(row)
    return rows


def predicted_penalty(p, e_star, method, h = 1e-5):
    '''
    asymptotic E[pen] = (V_1 + V_2) / (2 (Q_1 + Q_2)) for the oracle methods (quadratic approximation; see README.md),
    where V_k is the variance of the per-draw slope in eta of the log-term at eta*_k and Q_k its mean curvature
    '''
    V, Q = 0.0, 0.0
    for k in range(2):
        if method == "oracle_kelly":
            ell = lambda eta, xv: np.log(1 - kelly_c(p[k], eta) + kelly_c(p[k], eta) * xv / eta)
        else:
            c0 = kelly_c(p[k], e_star[k]); ell = lambda eta, xv: np.log(1 - c0 + c0 * xv / eta)
        e = e_star[k]
        s = np.array([(ell(e + h, xv) - ell(e - h, xv)) / (2 * h) for xv in (0.0, 1.0)])
        q = np.array([(ell(e + h, xv) - 2 * ell(e, xv) + ell(e - h, xv)) / h ** 2 for xv in (0.0, 1.0)])
        pr = np.array([1 - p[k], p[k]])
        V += pr @ s ** 2 - (pr @ s) ** 2; Q += pr @ q
    return V / (2 * Q)


if __name__ == "__main__":
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 9
    for name, p in DESIGNS.items():
        e1, gam = eta_star(*p)
        print(f"{name}: eta* = ({e1:.4f}, {1-e1:.4f}), gamma* = {gam:.5f} nats/draw;"
              f" predicted pen: oracle_kelly {predicted_penalty(p, (e1, 1-e1), 'oracle_kelly'):.3f},"
              f" oracle_nullfree {predicted_penalty(p, (e1, 1-e1), 'oracle_nullfree'):.3f}")
    tasks = [(name, p, r) for name, p in DESIGNS.items() for r in range(reps)]
    with Pool(workers) as pool:
        rows = [row for chunk in pool.imap_unordered(run_rep, tasks, chunksize = 4) for row in chunk]
    df = pd.DataFrame(rows).sort_values(["design", "method", "rep"])
    df.to_csv(os.path.join(HERE, "min_penalty_diagnostic.csv"), index = False)
    for t in CHECK:
        df[f"pen_{t}"] = df[f"star_{t}"] - df[f"min_{t}"]
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    for name in DESIGNS:
        d = df[df.design == name].groupby("method", sort = False)
        tab = pd.DataFrame({
            "mean_tau": d.tau.mean(), "se_tau": d.tau.std() / np.sqrt(reps), "cens": d.censored.mean(),
            **{f"star@{t}": d[f"star_{t}"].mean() for t in [400, 1000, 4000]},
            **{f"pen@{t}": d[f"pen_{t}"].mean() for t in [100, 400, 1000, 4000]},
            "UI@1000": d["min_1000"].mean()}).reindex(METHODS)
        print(f"\n{name}  ({reps} reps; star = log M_t(eta*), pen = star - log min M_t, UI = log min M_t)")
        print(tab.round(3))
