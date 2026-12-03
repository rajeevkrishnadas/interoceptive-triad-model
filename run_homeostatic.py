"""Reproduce Supplementary Note 3 and Supplementary Fig. 2 (homeostatic layer).

Usage: python run_homeostatic.py <output_dir>
Writes homeostatic_results.json and Supplementary_Fig2_homeostatic_layer.png/.pdf.
Run time: a few minutes on a laptop.
"""
import sys, os, json
from functools import lru_cache
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
import dpd_model as m
import homeostatic_layer as hl

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)
DT = 0.0005
R = {}

# ---------------- 1. signature of each dimension raised alone ----------------
levels = [0.0, 0.2, 0.4, 0.6, 0.8]
chronic = lambda t: 1.0 if t >= 6 else 0.0
sweep = {}
for dim in ["D", "P", "X"]:
    rows = []
    for L in levels:
        s = {"D": (L, 0, 0), "P": (0.05, L, 0), "X": (0.05, 0, L)}[dim]
        acc = {k: [] for k in ["sd", "stress", "bias", "chronic_drift"]}
        for seed in range(4):
            r = hl.simulate(12, DT, lambda t: 0.1, clamp=s, challenge_fn=chronic, seed=seed, record_every=4)
            b = (r["t"] > 1) & (r["t"] < 5.9); c = r["t"] > 10
            acc["sd"].append(r["x"][b].std()); acc["stress"].append(r["xi"][b].mean())
            acc["bias"].append(r["x"][b].mean()); acc["chronic_drift"].append(r["x"][c].mean() - r["x"][b].mean())
        rows.append(dict(level=L, **{k: round(float(np.mean(v)), 4) for k, v in acc.items()}))
    sweep[dim] = rows
R["signature_sweep_u0.1"] = sweep

# ---------------- 2. attractor states held fixed ----------------
att = {
    "Healthy": m.equilibrium([0, 0, 0], 0.1),
    "D-dominant (prodrome, illustrative)": np.array([0.60, 0.05, 0.02]),
    "P-dominant (beta = 0.2)": m.equilibrium([0.8, 0.8, 0.05], 0.1, p=dict(beta=0.2)),
    "Mixed": m.equilibrium([0.8, 0.8, 0.8], 0.1),
    "Delta-dominant": m.equilibrium([0.6, 0.1, 0.8], 0.1),
    "Encapsulated Delta": m.equilibrium([0.0, 0.0, 0.9], 0.1),
}
states = {}
for name, s in att.items():
    s = tuple(float(v) for v in s)
    acc = {k: [] for k in ["bias", "sd", "stress", "burden_drive", "burden_drive_chronic", "var", "bias2"]}
    for seed in range(8):
        r = hl.simulate(20, DT, lambda t: 0.1, clamp=s, pulses=[(6.0, 1.5)],
                        challenge_fn=lambda t: 1.0 if t >= 10 else 0.0, seed=seed, record_every=4)
        b = (r["t"] > 1) & (r["t"] < 5.9); c = r["t"] > 17
        xb = r["x"][b]
        acc["bias"].append(xb.mean()); acc["sd"].append(xb.std()); acc["stress"].append(r["xi"][b].mean())
        acc["burden_drive"].append((xb ** 2 + r["xi"][b]).mean())
        acc["burden_drive_chronic"].append((r["x"][c] ** 2 + r["xi"][c]).mean())
        acc["var"].append(xb.var()); acc["bias2"].append(xb.mean() ** 2)
    states[name] = dict(state=[round(v, 3) for v in s], **{k: round(float(np.mean(v)), 4) for k, v in acc.items()})
R["attractor_states_u0.1"] = states

# ---------------- 3. loop: transient load episode ----------------
u_ep = lambda t: 0.5 if 10 <= t < 25 else 0.1
loop = {}
for phi in [0.0, 0.3]:
    r = hl.simulate(300, DT, u_ep, hp=dict(phi=phi), seed=1, record_every=200)
    loop[phi] = r
    idx = {tt: int(np.searchsorted(r["t"], tt)) for tt in [9, 30, 100, 299]}
    R[f"loop_phi{phi}"] = {f"t={tt}": dict(D=round(r["D"][i], 3), P=round(r["P"][i], 3), X=round(r["X"][i], 3),
                                          H=round(r["H"][i], 3)) for tt, i in idx.items()}
H_ill = float(loop[0.0]["H"][-1])

# ---------------- 4. treatment strength needed vs physical burden ----------------
# Slow-timescale reduction: the burden drive at each triad state is the mean of
# (x - x*)^2 + xi from the fast layer (cached on a 0.05 grid), so H and the triad
# can be integrated over hundreds of time units.
@lru_cache(maxsize=None)
def _drive(Dq, Pq, Xq):
    r = hl.simulate(4, DT, lambda t: 0.1, clamp=(Dq, Pq, Xq), seed=0, record_every=4)
    s = r["t"] > 0.5
    return float((r["x"][s] ** 2 + r["xi"][s]).mean())

def drive(D, P, X):
    q = lambda v: round(min(max(v, 0), 1) * 20) / 20
    return _drive(q(D), q(P), q(X))

ill_P = m.equilibrium([0.8, 0.8, 0.8], 0.1)  # established mixed state

def treat(aD, H0, phi, u=0.1, T=300, dt=0.01, T_tx=100, record=False):
    """a_D lowered to aD for T_tx units (D-targeted treatment); c_P lowered to 0.6 and c_Delta to 0.8 throughout
    (recalibration of attenuation and of erroneous priors, as in Supplementary Fig. 1f)."""
    x, H, tr = ill_P.copy(), H0, []
    for i in range(int(T / dt)):
        t = i * dt
        p = {**m.DEFAULT, "c_P": 0.6, "c_X": 0.8}
        if t < T_tx:
            p["a_D"] = aD
        x = np.clip(x + dt * m.rhs(x, u + phi * H, p), 0, 1)
        H += dt * hl.HP["eps_H"] * (drive(*x) * (1 - H) - hl.HP["rho"] * H)
        if record and i % 50 == 0:
            tr.append((t, *x, H))
    return x, H, np.array(tr)

def weakest(H0, phi):
    for aD in np.arange(1.2, 0.29, -0.025):
        x = treat(aD, H0, phi)[0]
        if x[1] < 0.05 and x[2] < 0.05 and x[0] < 0.3:
            return round(float(aD), 3)
    return None

H_grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
thr = {phi: [weakest(h, phi) for h in H_grid] for phi in [0.0, 0.15, 0.3]}
R["weakest_effective_aD_during_treatment"] = {"H0": H_grid, **{f"phi={k}": v for k, v in thr.items()}}
R["published_intervention_check"] = {
    "note": "Supplementary Fig. 1f intervention (k_D 1.2, c_Delta 0.8, c_P 0.6, u = 0) with phi = 0.3 and H fixed at 1 (load 0.3)",
    "end_state": np.round(m.equilibrium(ill_P, 0.3, p=dict(k_D=1.2, c_X=0.8, c_P=0.6), T=800), 3).tolist()}
R["H_after_300_units_mixed"] = round(H_ill, 3)
R["treatment_start_state_mixed"] = np.round(ill_P, 3).tolist()

with open(os.path.join(OUT, "homeostatic_results.json"), "w") as f:
    json.dump(R, f, indent=2, ensure_ascii=False)

# ---------------- figure ----------------
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "axes.edgecolor": "#555",
                     "xtick.color": "#555", "ytick.color": "#555"})
BLUE, ORANGE, AQUA, YELLOW, GRAY, INK = "#257de0", "#f47230", "#00b894", "#f2a600", "#8c8c8c", "#222"
fig = plt.figure(figsize=(7.2, 7.6))
gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.2, 1.0], hspace=0.55, wspace=0.32)

ax = fig.add_subplot(gs[0, :]); ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(-0.4, 3.2)
def box(x, y, w, h, t, c="#f3f3f3", ec="#999"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=c, ec=ec, lw=0.7))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=6.4, color=INK)
box(0.1, 2.25, 2.0, 0.75, "Set-point prior  μ\n(descending prediction)", "#e8f1fc", BLUE)
box(0.1, 0.25, 2.0, 0.75, "Physiology  x\n(e.g. glucose,\nautonomic tone)")
box(2.9, 1.25, 2.3, 0.75, "Autonomic reflex (fast)\ngain ∝ precision of μ")
box(2.9, 2.3, 2.3, 0.7, "Allostasis, behaviour (slow)\nneeds errors to ascend")
box(2.9, 0.2, 2.3, 0.7, "Stress signal ξ\n(unresolved, weighted error)")
box(6.0, 1.15, 1.7, 0.95, "Physical burden  H\n(allostatic load,\norgan damage)", "#fdeee6", ORANGE)
box(8.2, 1.15, 1.7, 0.95, "Load u\n(drives D)")
arr = dict(arrowstyle="-|>", lw=0.7, color="#666", mutation_scale=7)
for a, b in [((2.1, 2.6), (2.9, 2.6)), ((2.1, 2.45), (2.9, 1.75)), ((5.2, 1.62), (6.0, 1.62)),
             ((5.2, 0.55), (6.0, 1.3)), ((7.7, 1.62), (8.2, 1.62)), ((2.1, 0.6), (2.9, 0.55)),
             ((2.9, 1.45), (2.1, 0.75)), ((2.9, 2.45), (2.1, 0.85))]:
    ax.annotate("", b, a, arrowprops=arr)
ax.annotate("", (9.05, 0.35), (9.05, 1.15), arrowprops=arr)
ax.text(9.05, 0.2, "feeds back into\nD–P–Δ (strength φ)", ha="center", va="top", fontsize=6.3, color="#555")
ax.text(5.6, 3.2, "D  μ imprecise and jittery → noisy reflexes, high ξ\nP  error gain attenuated → allostasis not engaged, ξ blunted\n"
        "Δ  μ displaced, held precisely → regulation towards wrong target", fontsize=6.6, va="top", ha="left",
        color=INK, bbox=dict(fc="white", ec="#ccc", lw=0.5, boxstyle="round,pad=0.3"))
ax.set_title("a  Homeostatic layer added to the D–P–Δ model", loc="left", fontsize=8.5, fontweight="bold")

metrics = [("sd", "Variability\n(SD of x)"), ("stress", "Stress\nsignal ξ"), ("bias", "Set-point\nbias"),
           ("chronic_drift", "Uncorrected\nchronic drift")]
M = np.zeros((3, 4)); txt = []
for i, dim in enumerate(["D", "P", "X"]):
    lo, hi = sweep[dim][0], sweep[dim][-1]; row = []
    for j, (k, _) in enumerate(metrics):
        if k == "bias":
            M[i, j] = np.clip((hi[k] - lo[k]) / 0.8 * 3, -3, 3)
        else:
            M[i, j] = np.clip(np.log2((hi[k] + 1e-3) / (lo[k] + 1e-3)), -3, 3)
        d = 3 if k == "stress" else 2
        row.append(f"{lo[k]:.{d}f}→{hi[k]:.{d}f}")
    txt.append(row)
axb = fig.add_subplot(gs[1, 0])
axb.imshow(M, cmap=LinearSegmentedColormap.from_list("div", [BLUE, "#eeeeee", ORANGE]), vmin=-3, vmax=3, aspect="auto")
for i in range(3):
    for j in range(4):
        axb.text(j, i, txt[i][j], ha="center", va="center", fontsize=6, color=INK)
axb.set_xticks(range(4)); axb.set_xticklabels([mm[1] for mm in metrics], fontsize=6.5)
axb.set_yticks(range(3)); axb.set_yticklabels(["D alone", "P alone", "Δ alone"])
axb.tick_params(length=0); [s.set_visible(False) for s in axb.spines.values()]
axb.set_xticks(np.arange(-.5, 4), minor=True); axb.set_yticks(np.arange(-.5, 3), minor=True)
axb.grid(which="minor", color="white", lw=2); axb.tick_params(which="minor", length=0)
axb.set_title("b  Physiological signature of each dimension\n(one dimension raised 0→0.8)", loc="left", fontsize=8, fontweight="bold")

sub = gs[1, 1].subgridspec(6, 1, hspace=0.15)
show = [("Healthy", GRAY), ("D-dominant (prodrome, illustrative)", BLUE), ("P-dominant (beta = 0.2)", ORANGE),
        ("Mixed", "#7a5bd6"), ("Delta-dominant", AQUA), ("Encapsulated Delta", YELLOW)]
for k, (name, col) in enumerate(show):
    a = fig.add_subplot(sub[k])
    s = tuple(states[name]["state"])
    r = hl.simulate(14, DT, lambda t: 0.1, clamp=s, pulses=[(4.0, 1.5)],
                    challenge_fn=lambda t: 1.0 if t >= 8 else 0.0, seed=2, record_every=20)
    a.axhline(0, color="#bbb", lw=0.5, ls="--"); a.plot(r["t"], r["x"], color=col, lw=0.9)
    a.set_ylim(-1.2, 2.2); a.set_xlim(0, 14); a.set_yticks([0, 1])
    a.text(0.2, 1.55, name.replace("Delta", "Δ").replace(", illustrative", "").replace("beta", "β"), fontsize=6.3, color=INK, zorder=6, bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))
    if k < 5: a.set_xticklabels([])
    if k == 0:
        a.set_title("c  Regulated variable x under an acute pulse\n(t = 4) and a chronic challenge (t ≥ 8)",
                    loc="left", fontsize=8, fontweight="bold")
    if k == 3: a.set_ylabel("x (deviation from optimum)", fontsize=6.5)
a.set_xlabel("time (model units)")

axd = fig.add_subplot(gs[2, 0]); L = loop[0.0]
axd.axvspan(10, 25, color="#f0f0f0", lw=0); axd.text(17.5, 0.97, "load\nepisode", ha="center", va="top", fontsize=6, color="#666")
axd.plot(L["t"], L["P"], color=ORANGE, lw=1.0); axd.plot(L["t"], L["D"], color=BLUE, lw=1.0)
axd.plot(L["t"], L["X"], color=AQUA, lw=1.0); axd.plot(L["t"], L["H"], color=INK, lw=1.4)
for nm, key in [("D", "D"), ("P", "P"), ("Δ", "X")]:
    axd.text(303, L[key][-1], nm, color=INK, fontsize=7, va="center")
axd.text(185, 0.76, "H (physical burden)", color=INK, fontsize=7)
axd.set_ylim(0, 1); axd.set_xlim(0, 300); axd.set_xlabel("time (model units)"); axd.set_ylabel("level")
axd.set_title("d  After a transient load, the mixed state\nkeeps accruing physical burden H (φ = 0)", loc="left", fontsize=8, fontweight="bold")

axe = fig.add_subplot(gs[2, 1])
for phi, col, ls in [(0.0, GRAY, "-"), (0.15, BLUE, "--"), (0.3, ORANGE, "-")]:
    axe.plot(H_grid, thr[phi], color=col, ls=ls, lw=1.3, marker="o", ms=3, drawstyle="steps-mid")
    axe.text(H_grid[-1] + 0.02, thr[phi][-1], f"φ = {phi}", va="center", fontsize=6.5, color=INK)
axe.set_xlim(-0.02, 0.98); axe.set_xlabel("physical burden H at start of treatment")
axe.set_ylabel("a_D needed during treatment\n(lower = stronger treatment)", fontsize=6.8)
axe.invert_yaxis()
axe.set_title("e  With feedback, a heavier physical burden\nneeds stronger D-targeted treatment", loc="left", fontsize=8, fontweight="bold")
fig.savefig(os.path.join(OUT, "Supplementary_Fig2_homeostatic_layer.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(OUT, "Supplementary_Fig2_homeostatic_layer.pdf"), bbox_inches="tight")
print(json.dumps(R, indent=1, ensure_ascii=False))
