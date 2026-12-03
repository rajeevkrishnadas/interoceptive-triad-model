"""Supplementary Fig. 3 from sensitivity_results.json.
Usage: python make_sensitivity_figure.py <results_dir>"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1] if len(sys.argv) > 1 else "."
R = json.load(open(os.path.join(D, "sensitivity_results.json")))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "axes.edgecolor": "#555",
                     "xtick.color": "#555", "ytick.color": "#555"})
INK, GRID = "#222", "#e6e6e6"
NCOL = {"2": "#f2a600", "3": "#00b894", "4": "#257de0", "6": "#d1497c"}
LAB = {"2": "n = 2", "3": "n = 3", "4": "n = 4 (default)", "6": "n = 6"}
fig = plt.figure(figsize=(7.2, 6.4))
gs = fig.add_gridspec(2, 2, hspace=0.7, wspace=0.75, width_ratios=[1.25, 1])

props = [("health_stable", "Health resists a\nsmall perturbation"), ("tipping_point", "Tipping point exists"),
         ("hysteresis", "Hysteresis"), ("Delta_needs_high_D", "Δ needs high D"),
         ("encapsulated_Delta", "Encapsulated Δ exists"), ("mixed_state_exists", "Mixed state exists"),
         ("residual_P_given_ill", "Poverty persists after\nD- and Δ-targeted treatment*"),
         ("full_treatment_given_ill", "Fixed full treatment\nrestores health*")]
ax = fig.add_subplot(gs[0, 0])
ys = np.arange(len(props))[::-1]
ax.axvline(50, color=GRID, lw=0.8, zorder=0)
for n in ["2", "3", "4", "6"]:
    S = R["structural_hill_n"][n] if n != "4" else R["parametric_n4"]
    vals = [100 * S[k] for k, _ in props]
    ax.plot(vals, ys, "o", ms=6 if n == "4" else 4.5, color=NCOL[n], mec="white", mew=0.6,
            label=LAB[n], zorder=3 if n == "4" else 2)
ax.set_yticks(ys); ax.set_yticklabels([l for _, l in props], fontsize=6.8)
ax.set_xlim(0, 102); ax.set_xlabel("% of parameter sets in which the behaviour holds")
ax.legend(frameon=False, fontsize=6.3, loc="lower left", bbox_to_anchor=(-0.02, -0.50), ncol=2,
          title="Hill coefficient", title_fontsize=6.5)
ax.set_title("a  Robustness of model behaviours", loc="left", fontsize=8, fontweight="bold")
ax.text(0.62, -0.44, "* among parameter sets\n   that became ill", transform=ax.transAxes, fontsize=6, color="#666", va="top")

ax = fig.add_subplot(gs[0, 1])
ph = R["parametric_n4"]["phenotype_after_load_episode"]
order = [("P-dominant", "P-dominant"), ("mixed", "Mixed"), ("Delta-dominant", "Δ-dominant"),
         ("encapsulated Delta", "Encapsulated Δ"), ("healthy", "Recovered (no\npersistent illness)")]
vals = [100 * ph.get(k, 0) for k, _ in order]
y = np.arange(len(order))[::-1]
ax.barh(y, vals, color="#257de0", height=0.6)
for yi, v in zip(y, vals):
    ax.text(v + 1, yi, f"{v:.0f}%", va="center", fontsize=6.5, color=INK)
ax.set_yticks(y); ax.set_yticklabels([l for _, l in order], fontsize=6.8)
ax.set_xlim(0, 55); ax.set_xlabel("% of parameter sets")
ax.set_title("b  State reached after a load episode", loc="left", fontsize=8, fontweight="bold")

PRETTY = {"k_D": "k_D (recovery of D)", "th_D": "θ_D (D self-excitation)", "r_D": "r (sensitivity to load)",
          "th_P": "θ_P (D→P threshold)", "th_X": "θ (D→Δ threshold)", "a_D": "a_D (D self-excitation)",
          "th_XX": "θ_ΔΔ (Δ entrenchment)", "th_PP": "θ_PP (P entrenchment)", "k_X": "k_Δ (recovery of Δ)",
          "k_P": "k_P (recovery of P)", "c_P": "c_P (P entrenchment)", "c_X": "c_Δ (Δ entrenchment)",
          "beta": "β (D→Δ drive)", "alpha": "α (D→P drive)", "e_XP": "ε_ΔP (Δ inhibits P)",
          "e_PX": "ε_PΔ (P inhibits Δ)", "g": "γ (P→D)", "d": "δ (Δ→D)"}
S = R["sobol_N1024"]

def sobol_panel(axx, key, title, k=6):
    d = S[key]
    names = sorted(d, key=lambda n: -d[n]["ST"])[:k][::-1]
    yy = np.arange(len(names))
    st = [d[n]["ST"] for n in names]; stc = [d[n]["ST_conf"] for n in names]
    s1 = [max(d[n]["S1"], 0) for n in names]; s1c = [d[n]["S1_conf"] for n in names]
    axx.barh(yy, st, xerr=stc, color="#bcd5f5", height=0.6, label="total (ST)",
             error_kw=dict(lw=0.6, capsize=1.5, ecolor="#555"))
    axx.barh(yy, s1, color="#257de0", height=0.32, label="first-order (S1)")
    axx.set_yticks(yy); axx.set_yticklabels([PRETTY.get(n, n) for n in names], fontsize=6.5)
    axx.set_xlim(0, max(a + b for a, b in zip(st, stc)) * 1.1); axx.set_xlabel("Sobol index (95% CI)")
    axx.set_title(title, loc="left", fontsize=8, fontweight="bold")

ax = fig.add_subplot(gs[1, 0])
sobol_panel(ax, "fold_u", "c  What sets the tipping point")
ax.legend(frameon=False, fontsize=6.3, loc="lower right")

ax = fig.add_subplot(gs[1, 1])
dP, dX = S["final_P"], S["final_Delta"]
names = sorted(dP, key=lambda n: -max(dP[n]["ST"], dX[n]["ST"]))[:6][::-1]
yy = np.arange(len(names)); h = 0.36
ax.barh(yy + h / 2, [dP[n]["ST"] for n in names], xerr=[dP[n]["ST_conf"] for n in names], height=h,
        color="#257de0", label="final P", error_kw=dict(lw=0.6, capsize=1.5, ecolor="#555"))
ax.barh(yy - h / 2, [dX[n]["ST"] for n in names], xerr=[dX[n]["ST_conf"] for n in names], height=h,
        color="#d1497c", label="final Δ", error_kw=dict(lw=0.6, capsize=1.5, ecolor="#555"))
ax.set_yticks(yy); ax.set_yticklabels([PRETTY.get(n, n) for n in names], fontsize=6.5)
ax.set_xlabel("Total Sobol index (95% CI)"); ax.set_xlim(0, None)
ax.legend(frameon=False, fontsize=6.3, loc="lower right")
ax.set_title("d  What sets the phenotype", loc="left", fontsize=8, fontweight="bold")
fig.savefig(os.path.join(D, "Supplementary_Fig3_sensitivity.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(D, "Supplementary_Fig3_sensitivity.pdf"), bbox_inches="tight")
print("done")
