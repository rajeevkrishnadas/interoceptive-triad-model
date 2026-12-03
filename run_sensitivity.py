"""Global sensitivity analysis of the D-P-Delta model and its homeostatic layer
(Supplementary Note 4, Supplementary Fig. 3).

Usage: python run_sensitivity.py <output_dir>
Writes sensitivity_results.json and Supplementary_Fig3_sensitivity.png/.pdf.
Requires numpy, scipy, matplotlib and SALib. Run time: about 10-20 minutes.

Design
------
* Parametric robustness: 1,000 Latin-hypercube samples; each of the 18 triad
  parameters (all except the Hill coefficient n) multiplied by a factor drawn
  log-uniformly from 0.5 to 2. For every sample we test the qualitative
  behaviours claimed in Supplementary Note 1.
* Drivers: Sobol indices (Saltelli sampling, N = 256 base samples) for two
  continuous outputs: the load at which health tips into illness (fold u*) and
  the phenotype index P/(P + Delta) of the illness state reached.
* Structural sensitivity: the robustness analysis repeated for Hill
  coefficients n = 2, 3, 4 and 6 (500 samples each).
* Homeostatic layer: 300 samples of the 15 layer parameters (phi excluded),
  each x0.5-2, testing whether each dimension keeps its distinct signature.
All integration is vectorised across samples (Euler, fixed step).
"""
import sys, os, json
import numpy as np
from scipy.stats import qmc, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import dpd_model as m
import homeostatic_layer as hl

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)
NAMES = [k for k in m.DEFAULT if k != "n"]
R = {}


def sample_params(N, seed, names=NAMES, base=m.DEFAULT):
    lhs = qmc.LatinHypercube(d=len(names), seed=seed).random(N)
    mult = 2.0 ** (2 * lhs - 1)            # log-uniform on [0.5, 2]
    p = {k: np.full(N, float(v)) for k, v in base.items()}
    for j, k in enumerate(names):
        p[k] = base[k] * mult[:, j]
    return p, mult


def integrate(x, u, p, T, dt=0.05):
    x = [np.array(v, dtype=float).copy() for v in x]
    for _ in range(int(T / dt)):
        d = m.rhs(x, u, p)
        x = [np.clip(x[i] + dt * d[i], 0, 1) for i in range(3)]
    return x


def classify(D, P, X):
    c = np.full(D.shape, "other", dtype=object)
    healthy = np.maximum(np.maximum(D, P), X) < 0.25
    mixed = (P > 0.4) & (X > 0.4)
    c[healthy] = "healthy"
    c[~healthy & mixed] = "mixed"
    c[~healthy & ~mixed & (P >= X)] = "P-dominant"
    c[~healthy & ~mixed & (X > P) & (D >= 0.2)] = "Delta-dominant"
    c[~healthy & ~mixed & (X > P) & (D < 0.2)] = "encapsulated Delta"
    return c


def properties(p, N):
    z = np.zeros(N)
    out = {}
    # 1. health resists a small perturbation at u = 0 (returns from rest and from +0.1 in each
    #    variable). This measures the size of the healthy basin, not local stability, which
    #    holds analytically for every parameter set (Supplementary Note 1).
    h0 = integrate([z, z, z], 0.0, p, 300)
    h1 = integrate([z + 0.1, z + 0.1, z + 0.1], 0.0, p, 300)
    out["health_stable"] = (np.maximum.reduce(h0) < 0.25) & (np.maximum.reduce(h1) < 0.25)
    # 2. quasi-static load ramp: fold location; 4. Delta before the fold
    x = h0; fold = np.full(N, np.nan); maxX_pre = np.zeros(N); state_at_fold = [z.copy(), z.copy(), z.copy()]
    for u in np.arange(0.0, 1.5001, 0.02):
        x = integrate(x, u, p, 100)
        newly = np.isnan(fold) & (x[0] > 0.3)
        fold[newly] = u
        for i in range(3):
            state_at_fold[i][newly] = x[i][newly]
        pre = np.isnan(fold)
        maxX_pre[pre] = np.maximum(maxX_pre[pre], x[2][pre])
    out["tipping_point"] = ~np.isnan(fold)
    out["fold_u"] = fold
    out["Delta_needs_high_D"] = out["tipping_point"] & (maxX_pre < 0.05)
    # 3. hysteresis: ill state persists when load is removed
    back = integrate(state_at_fold, 0.0, p, 400)
    out["hysteresis"] = out["tipping_point"] & (np.maximum.reduce(back) >= 0.25)
    # 5. encapsulated Delta exists at u = 0.1
    enc = integrate([z, z, z + 0.9], 0.1, p, 300)
    out["encapsulated_Delta"] = (enc[2] > 0.4) & (enc[0] < 0.2)
    # 6. phenotype reached after a load episode (u = fold + 0.1), then u = 0.1
    u_ep = np.where(np.isnan(fold), 1.5, fold + 0.1)
    ep = integrate(h0, u_ep, p, 60)
    ill = integrate(ep, 0.1, p, 400)
    out["phenotype"] = classify(*ill)
    out["final_P"], out["final_X"] = ill[1], ill[2]
    out["P_share"] = np.where(ill[1] + ill[2] > 0.1, ill[1] / (ill[1] + ill[2] + 1e-12), np.nan)
    # 7. a mixed state exists at u = 0.1 (from several starts)
    mixed_any = out["phenotype"] == "mixed"
    for s in [(0.8, 0.8, 0.8), (0.6, 0.5, 0.6), (0.7, 0.6, 0.4), (0.5, 0.4, 0.7)]:
        e = integrate([z + s[0], z + s[1], z + s[2]], 0.1, p, 300)
        mixed_any |= (e[1] > 0.4) & (e[2] > 0.4)
    out["mixed_state_exists"] = mixed_any
    # 8. treatment from the illness state reached (load removed)
    pt = {**p, "k_D": p["k_D"] * 2, "c_X": p["c_X"] * (0.8 / 1.3)}
    tx = integrate(ill, 0.0, pt, 500)
    out["residual_P_after_D_Delta_treatment"] = (np.maximum.reduce(ill) >= 0.25) & (tx[1] > 0.3)
    pt2 = {**pt, "c_P": p["c_P"] * (0.6 / 1.3)}
    tx2 = integrate(ill, 0.0, pt2, 500)
    out["full_treatment_restores_health"] = (np.maximum.reduce(ill) >= 0.25) & (np.maximum.reduce(tx2) < 0.25)
    out["was_ill"] = np.maximum.reduce(ill) >= 0.25
    return out


BOOL = ["health_stable", "tipping_point", "hysteresis", "Delta_needs_high_D", "encapsulated_Delta",
        "mixed_state_exists", "residual_P_after_D_Delta_treatment", "full_treatment_restores_health"]


def summarise(props, N):
    s = {k: round(float(np.mean(props[k])), 3) for k in BOOL}
    ill = props["was_ill"]
    s["residual_P_given_ill"] = round(float(np.mean(props["residual_P_after_D_Delta_treatment"][ill])), 3) if ill.any() else None
    s["full_treatment_given_ill"] = round(float(np.mean(props["full_treatment_restores_health"][ill])), 3) if ill.any() else None
    ph, cnt = np.unique(props["phenotype"], return_counts=True)
    s["phenotype_after_load_episode"] = {str(a): round(int(c) / N, 3) for a, c in zip(ph, cnt)}
    f = props["fold_u"][~np.isnan(props["fold_u"])]
    s["fold_u_median_IQR"] = [round(float(np.median(f)), 3), round(float(np.percentile(f, 25)), 3), round(float(np.percentile(f, 75)), 3)] if len(f) else None
    s["N"] = N
    return s


# ---------------- 1. parametric robustness ----------------
N = 1000
p, mult = sample_params(N, seed=1)
props = properties(p, N)
R["parametric_n4"] = summarise(props, N)
# default parameter check (all multipliers = 1)
pd1 = {k: np.array([float(v)]) for k, v in m.DEFAULT.items()}
R["default_parameters"] = {k: (bool(v[0]) if k in BOOL else (str(v[0]) if k == "phenotype" else float(v[0])))
                           for k, v in properties(pd1, 1).items() if k not in ("fold_u", "P_share", "was_ill", "final_P", "final_X")}

# rank correlations of log-multipliers with key outcomes (drivers)
logm = np.log2(mult)
def drivers(y, mask=None):
    mask = np.ones(len(y), bool) if mask is None else mask
    rows = []
    for j, k in enumerate(NAMES):
        r, pv = spearmanr(logm[mask, j], y[mask].astype(float))
        rows.append((k, round(float(r), 3)))
    return sorted(rows, key=lambda t: -abs(t[1]))[:5]
ill = props["was_ill"]
R["drivers_spearman"] = {
    "mixed_state_exists": drivers(props["mixed_state_exists"]),
    "residual_P_given_ill": drivers(props["residual_P_after_D_Delta_treatment"], ill),
    "final_P": drivers(props["final_P"]),
    "final_Delta": drivers(props["final_X"]),
}

# ---------------- 2. Sobol indices for three continuous outputs ----------------
# Outputs: (i) load at the tipping point (fold_u); sets with no tipping point within the
# ramp (u <= 1.5) are right-censored and assigned 1.6, just beyond the ramp; the share of
# censored sets is reported. (ii) final P and (iii) final Delta at u = 0.1 after a load
# episode; both are defined for every set, including sets that recover (no imputation).
# Bootstrap 95% confidence intervals (SALib, 1,000 resamples) are reported, and indices at
# N = 1024 are compared with N = 256 as a convergence check.
from SALib.sample import saltelli
from SALib.analyze import sobol
problem = {"num_vars": len(NAMES), "names": NAMES, "bounds": [[-1, 1]] * len(NAMES)}
def run_sobol(Nb):
    X = saltelli.sample(problem, Nb, calc_second_order=False)
    NS = X.shape[0]
    ps = {k: np.full(NS, float(v)) for k, v in m.DEFAULT.items()}
    for j, k in enumerate(NAMES):
        ps[k] = m.DEFAULT[k] * 2.0 ** X[:, j]
    pr = properties(ps, NS)
    outs = {"fold_u": np.where(np.isnan(pr["fold_u"]), 1.6, pr["fold_u"]),
            "final_P": pr["final_P"], "final_Delta": pr["final_X"]}
    res = {"N_base": Nb, "N_evaluations": int(NS),
           "fold_censored_fraction": round(float(np.mean(np.isnan(pr["fold_u"]))), 3)}
    for key, y in outs.items():
        Si = sobol.analyze(problem, y, calc_second_order=False, num_resamples=1000, conf_level=0.95, seed=1)
        res[key] = {NAMES[i]: {"S1": round(float(Si["S1"][i]), 3), "S1_conf": round(float(Si["S1_conf"][i]), 3),
                               "ST": round(float(Si["ST"][i]), 3), "ST_conf": round(float(Si["ST_conf"][i]), 3)}
                    for i in range(len(NAMES))}
    return res
R["sobol_N256"] = run_sobol(256)
R["sobol_N1024"] = run_sobol(1024)
conv = {}
for key in ["fold_u", "final_P", "final_Delta"]:
    a, b = R["sobol_N256"][key], R["sobol_N1024"][key]
    conv[key] = {"max_abs_diff_ST": round(max(abs(a[k]["ST"] - b[k]["ST"]) for k in NAMES), 3),
                 "top3_N256": sorted(NAMES, key=lambda k: -a[k]["ST"])[:3],
                 "top3_N1024": sorted(NAMES, key=lambda k: -b[k]["ST"])[:3]}
R["sobol_convergence"] = conv
# cross-check of the censoring choice: rank correlations with fold_u among sets that tip
tp = props["tipping_point"]
R["drivers_spearman"]["fold_u_uncensored"] = drivers(props["fold_u"], tp)

# ---------------- 3. structural sensitivity: Hill coefficient ----------------
R["structural_hill_n"] = {}
for n in [2, 3, 4, 6]:
    base = {**m.DEFAULT, "n": n}
    pn, _ = sample_params(500, seed=10 + n, base=base)
    pn["n"] = np.full(500, float(n))
    R["structural_hill_n"][str(n)] = summarise(properties(pn, 500), 500)

# ---------------- 4. homeostatic layer: signature robustness ----------------
HN = [k for k in hl.HP if k != "phi"]
NH = 300
lh = qmc.LatinHypercube(d=len(HN), seed=7).random(NH)
hm = 2.0 ** (2 * lh - 1)
def layer(states, hp, T=12.0, dt=0.0005, seed=0):
    """Vectorised homeostatic layer with clamped triad; returns baseline SD, stress, bias, chronic drift."""
    rng = np.random.default_rng(seed)
    D, P, Xd = states
    n = D.shape[0]
    x = np.zeros(n); y = np.zeros(n); eta = np.zeros(n)
    pi_pr = hp["pi0"] * (1 - D) + hp["pi_X"] * Xd; pi_er = hp["pi0"] * (1 - P)
    muX = hp["b"] * Xd
    gate = pi_er ** 4 / (pi_er ** 4 + hp["th_A"] ** 4)
    sq = np.sqrt(dt); xs = []; xis = []; ts = []
    for i in range(int(T / dt)):
        t = i * dt
        eta += -eta / hp["tau"] * dt + hp["sig_mu"] * D * np.sqrt(2 / hp["tau"]) * sq * rng.standard_normal(n)
        mu = muX + eta
        drift = hp["d0"] * 0.1 + (1.0 if t >= 6 else 0.0)
        dx = (drift - hp["k_R"] * pi_pr * (x - mu) - y) / hp["tau"]
        dy = (hp["k_A"] * gate * (x - muX) - hp["lam_y"] * y) / hp["tau"]
        xi = pi_er / (pi_er + pi_pr + 1e-12) * (x - mu) ** 2
        x = x + dt * dx + 0.5 * hp["sig_x"] * np.sqrt(2 / hp["tau"]) * sq * rng.standard_normal(n)
        y = y + dt * dy
        if i % 8 == 0:
            xs.append(x.copy()); xis.append(xi.copy()); ts.append(t)
    xs = np.array(xs); xis = np.array(xis); ts = np.array(ts)
    b = (ts > 1) & (ts < 5.9); c = ts > 10
    return dict(sd=xs[b].std(0), stress=xis[b].mean(0), bias=xs[b].mean(0), drift=xs[c].mean(0) - xs[b].mean(0))
hpv = {k: np.tile(hl.HP[k] * hm[:, j], 4) for j, k in enumerate(HN)}
hpv["phi"] = 0.0
o = np.ones(NH); zz = np.zeros(NH)
states = (np.concatenate([o * 0.05, o * 0.8, o * 0.05, o * 0.05]),
          np.concatenate([zz, zz, o * 0.8, zz]),
          np.concatenate([zz, zz, zz, o * 0.8]))
L = layer(states, hpv)
base, Dc, Pc, Xc = [{k: v[i * NH:(i + 1) * NH] for k, v in L.items()} for i in range(4)]
eps = 1e-3
crit = {
    "D: variability up >=1.5x and stress up >=2x, bias < 0.1":
        (Dc["sd"] >= 1.5 * base["sd"]) & (Dc["stress"] + eps >= 2 * (base["stress"] + eps)) & (np.abs(Dc["bias"] - base["bias"]) < 0.1),
    "P: uncorrected drift up >=2x and stress not raised":
        (Pc["drift"] >= 2 * base["drift"]) & (Pc["stress"] <= base["stress"] * 1.05 + eps),
    "Delta: bias >= 0.3 with stress not raised and variability not raised >1.2x":
        (Xc["bias"] - base["bias"] >= 0.3) & (Xc["stress"] <= base["stress"] * 1.05 + eps) & (Xc["sd"] <= 1.2 * base["sd"]),
}
R["homeostatic_signatures_N"] = NH
R["homeostatic_signatures_hold"] = {k: round(float(v.mean()), 3) for k, v in crit.items()}
R["homeostatic_all_three_hold"] = round(float(np.mean(np.logical_and.reduce(list(crit.values())))), 3)

with open(os.path.join(OUT, "sensitivity_results.json"), "w") as f:
    json.dump(R, f, indent=2, ensure_ascii=False, default=str)
np.savez(os.path.join(OUT, "sensitivity_samples.npz"), mult=mult, fold=props["fold_u"],
         phenotype=props["phenotype"].astype(str), P_share=props["P_share"])
print(json.dumps(R, indent=1, ensure_ascii=False, default=str))
