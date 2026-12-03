"""Generate Supplementary Fig. 1 (model behaviour) for the D-P-Delta Perspective.

Usage: python run_simulations.py <output_dir>
"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import dpd_model as m

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)
C = dict(D="#6A3D9A", P="#1F6FB2", X="#C0392B", H="#2E8B57", grey="#555555")
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6})
results = {}

# ---------- (a) hysteresis: quasi-static sweep of load u ----------
us = np.linspace(0, 0.6, 61)
x = np.zeros(3); up = []
for u in us:
    x = m.equilibrium(x, u, T=150); up.append(x.copy())
dn = []
for u in us[::-1]:
    x = m.equilibrium(x, u, T=150); dn.append(x.copy())
up, dn = np.array(up), np.array(dn[::-1])
fold_u = float(us[np.argmax(up[:, 0] > 0.4)])
results["fold_load_u"] = fold_u
results["healthy_eigenvalues_u0"] = [round(float(v.real), 3) for v in np.linalg.eigvals(m.jacobian([0, 0, 0], 0.0))]

# ---------- (f) interventions from the established mixed state, load removed (u = 0) ----------
ill_P = m.equilibrium([0.8, 0.8, 0.8], 0.1)
interventions = {
    "none": {},
    "reduce D": dict(k_D=1.2, c_X=0.8),                         # faster recovery of D, weaker entrenchment of erroneous priors
    "+ reduce attenuation": dict(k_D=1.2, c_X=0.8, c_P=0.6),    # ... plus weaker entrenchment of sensory attenuation (P)
}
tx_end = {k: np.round(m.equilibrium(ill_P, 0.0, p=v, T=800), 3).tolist() for k, v in interventions.items()}
results["intervention_end_states_from_mixed_u0"] = tx_end
results["mixed_start_state"] = np.round(ill_P, 3).tolist()
# P-dominant state in a person with weaker D->Delta drive (beta = 0.2)
results["P_dominant_state_beta0.2_u0.1"] = np.round(m.equilibrium([0.8, 0.8, 0.05], 0.1, p=dict(beta=0.2)), 3).tolist()

# ---------- (b) attractors: trajectories in P-Delta plane ----------
rng = np.random.default_rng(1)
u_b = 0.1
ends = []; trajs = []
for i in range(300):
    x0 = rng.uniform(0, 1, 3)
    _, tr = m.simulate(x0, lambda t: u_b, T=150, dt=0.05)
    trajs.append(tr); ends.append(tr[-1])
ends = np.array(ends)

def label(e):
    if max(e) < 0.25:
        return "healthy"
    if e[1] > 0.4 and e[2] > 0.4:
        return "mixed"
    if e[1] > e[2]:
        return "P-dominant"
    return "encapsulated Delta" if e[0] < 0.25 else "Delta-dominant"

labs = [label(e) for e in ends]
att = {}
for l in set(labs):
    att[l] = np.round(ends[[k for k, z in enumerate(labs) if z == l]].mean(0), 2).tolist()
results["n_random_starts"] = len(ends)
results["attractors_at_u0.1"] = att

# can Delta arise from health without high D? Max Delta reached from health when D is held low by load below the fold
_, tr_low = m.simulate([0, 0, 0], lambda t: 0.3, T=400, dt=0.05)
results["max_Delta_from_health_at_u0.3_below_fold"] = round(float(tr_low[:, 2].max()), 3)

# ---------- (c) phenotype map: beta (D->Delta drive) vs theta_X ----------
betas = np.linspace(0.1, 0.9, 17); ths = np.linspace(0.3, 0.8, 11)
pheno = np.zeros((len(ths), len(betas)))
for i, th in enumerate(ths):
    for j, b in enumerate(betas):
        e = m.equilibrium([0, 0, 0], 0.45, p=dict(beta=b, th_X=th), T=250)
        pheno[i, j] = 0 if max(e) < 0.25 else (3 if (e[1] > 0.4 and e[2] > 0.4) else (1 if e[1] > e[2] else 2))

# ---------- (d) early-warning signals under slowly rising load ----------
T = 600; dt = 0.05
ramp = lambda t: 0.36 * t / T
t, tr = m.simulate([0, 0, 0], ramp, T=T, dt=dt, sigma=0.06, seed=4)
Dser = tr[:, 0]
t_tr = t[np.argmax(Dser > 0.4)]
results["transition_time_example_run"] = float(t_tr)
from scipy.stats import kendalltau
step = int(1 / dt); win = 80
def ews(series, tt):
    ts = tt[::step]; ds = series[::step]
    var = np.full(len(ds), np.nan); ac = np.full(len(ds), np.nan)
    for k in range(win, len(ds)):
        w = ds[k - win:k]
        w = w - np.polyval(np.polyfit(np.arange(win), w, 1), np.arange(win))
        var[k] = np.var(w); ac[k] = np.corrcoef(w[:-1], w[1:])[0, 1]
    return ts, var, ac
# ensemble: align each run on its own transition time, analyse the pre-transition segment
taus_v, taus_a, segs_v, segs_a = [], [], [], []
lag = np.arange(-300, 0)
for sd in range(30):
    tt, trr = m.simulate([0, 0, 0], ramp, T=T, dt=dt, sigma=0.06, seed=100 + sd)
    hit = np.where(trr[:, 0] > 0.4)[0]
    if not len(hit):
        continue
    ttr = tt[hit[0]]
    ts_, v_, a_ = ews(trr[:, 0], tt)
    ok = (ts_ < ttr - 5) & ~np.isnan(a_)
    if ok.sum() < 50:
        continue
    taus_v.append(kendalltau(ts_[ok], v_[ok])[0]); taus_a.append(kendalltau(ts_[ok], a_[ok])[0])
    rel = ts_ - ttr
    segs_v.append(np.interp(lag, rel[ok], v_[ok], left=np.nan)); segs_a.append(np.interp(lag, rel[ok], a_[ok], left=np.nan))
results["ews_runs_with_transition"] = len(taus_v)
results["kendall_tau_variance_median"] = round(float(np.median(taus_v)), 2)
results["kendall_tau_AC1_median"] = round(float(np.median(taus_a)), 2)
results["fraction_runs_positive_tau_variance"] = round(float(np.mean(np.array(taus_v) > 0)), 2)
results["fraction_runs_positive_tau_AC1"] = round(float(np.mean(np.array(taus_a) > 0)), 2)
mv = np.nanmean(np.array(segs_v), 0); ma = np.nanmean(np.array(segs_a), 0)

# order of onset (D before P/Delta) in the same run
onset = {}
for idx, name in enumerate(["D", "P", "Delta"]):
    hit = np.where(tr[:, idx] > 0.3)[0]
    onset[name] = float(t[hit[0]]) if len(hit) else None
results["onset_times_threshold0.3"] = onset

# ---------- figure ----------
fig = plt.figure(figsize=(7.6, 6.8))
gs = fig.add_gridspec(2, 3, hspace=0.6, wspace=0.85)

ax = fig.add_subplot(gs[0, 0])
ax.plot(us, up[:, 0], color=C["D"], lw=1.6, label="load rising")
ax.plot(us, dn[:, 0], color=C["D"], lw=1.6, ls="--", label="load falling")
ax.set_xlabel("Exogenous load, u"); ax.set_ylabel("Disorganisation, D")
ax.set_title("a  Hysteresis", loc="left", fontweight="bold")
ax.legend(frameon=False, fontsize=6.5, loc="center right")

ax = fig.add_subplot(gs[0, 1])
col = {"healthy": C["H"], "P-dominant": C["P"], "Delta-dominant": C["X"], "encapsulated Delta": "#E08E3C", "mixed": "#17A2A2"}
for trj, l in list(zip(trajs, labs))[:120]:
    ax.plot(trj[:, 1], trj[:, 2], color=col[l], lw=0.45, alpha=0.55)
for l, v in att.items():
    ax.plot(v[1], v[2], "o", ms=7, mec="k", mfc=col[l], zorder=5)
ax.set_xlabel("Poverty, P"); ax.set_ylabel("Distortion, Δ")
ax.set_xlim(-0.02, 1); ax.set_ylim(-0.02, 1)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=col[k], mec="k", ms=5, label=lab) for k, lab in
                   [(k, lab) for k, lab in [("healthy", "healthy"), ("P-dominant", "P-dominant"), ("mixed", "mixed"), ("Delta-dominant", "Δ-dominant"), ("encapsulated Delta", "encapsulated Δ")] if k in att]],
          frameon=False, fontsize=6, loc="upper right", handletextpad=0.2)
ax.set_title("b  Attractors (u = 0.1)", loc="left", fontweight="bold")

ax = fig.add_subplot(gs[0, 2])
from matplotlib.colors import ListedColormap
ax.imshow(pheno, origin="lower", aspect="auto", cmap=ListedColormap([C["H"], C["P"], C["X"], "#17A2A2"]),
          extent=[betas[0], betas[-1], ths[0], ths[-1]], vmin=0, vmax=3)
ax.set_xlabel("D→Δ drive, β"); ax.set_ylabel("Δ threshold, θ")
ax.set_title("c  Phenotype (u = 0.45)", loc="left", fontweight="bold")
results["phenotype_map_class_fractions"] = {nm: round(float((pheno == k).mean()), 2) for k, nm in enumerate(["healthy", "P-dominant", "Delta-dominant", "mixed"])}
for k, nm in [(1, "P"), (3, "mixed"), (2, "Δ")]:
    ii, jj = np.where(pheno == k)
    if len(ii):
        ax.text(betas[int(np.median(jj))], ths[int(np.median(ii))], nm, color="white", fontsize=7, ha="center", va="center")

ax = fig.add_subplot(gs[1, 0])
ax.plot(t, tr[:, 0], color=C["D"], lw=0.7, label="D")
ax.plot(t, tr[:, 1], color=C["P"], lw=0.7, label="P")
ax.plot(t, tr[:, 2], color=C["X"], lw=0.7, label="Δ")
ax.axvline(t_tr, color=C["grey"], lw=0.6, ls="--")
ax.set_xlabel("Time (load rising)")
ax.set_ylabel("State")
ax.set_title("d  D rises first", loc="left", fontweight="bold")
ax.legend(frameon=False, ncol=3, fontsize=6.5, loc="upper left")

ax = fig.add_subplot(gs[1, 1])
nz = lambda v: (v - np.nanmin(v)) / (np.nanmax(v) - np.nanmin(v))
ax.plot(lag, nz(ma), color=C["D"], lw=1.2, label="autocorrelation")
ax.plot(lag, nz(mv), color=C["grey"], lw=1.2, label="variance")
ax.set_xlabel("Time before transition"); ax.set_ylabel("Indicator of D (rescaled 0–1)")
ax.set_title("e  Early warning", loc="left", fontweight="bold")
ax.legend(frameon=False, fontsize=6.5, loc="upper left")

ax = fig.add_subplot(gs[1, 2])
names = list(tx_end.keys()); xpos = np.arange(len(names)); w = 0.25
for k, (nm, c) in enumerate([("D", C["D"]), ("P", C["P"]), ("Δ", C["X"])]):
    ax.bar(xpos + (k - 1) * w, [tx_end[n][k] for n in names], w, color=c, label=nm)
ax.set_xticks(xpos); ax.set_xticklabels(["none", "reduce\nD", "+ reduce\nattenuation"], fontsize=6.5)
ax.set_ylim(0, 1.15); ax.set_ylabel("End state (load removed)")
ax.text(2, 0.06, "all ≈ 0", ha="center", fontsize=6.5, color=C["H"])
ax.set_title("f  Interventions\n    (from mixed state)", loc="left", fontweight="bold")
ax.legend(frameon=False, ncol=3, fontsize=6.5, loc="upper center")

fig.savefig(os.path.join(OUT, "Supplementary_Fig1_model_behaviour.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(OUT, "Supplementary_Fig1_model_behaviour.pdf"), bbox_inches="tight")
results["parameters"] = m.DEFAULT
with open(os.path.join(OUT, "simulation_results.json"), "w") as f:
    json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))
