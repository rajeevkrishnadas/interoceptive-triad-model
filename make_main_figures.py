"""Draw the schematic main-text figures (Figs 1-3) for the D-P-Delta Perspective.
Usage: python make_main_figures.py <output_dir>
"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Ellipse

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
C = dict(D="#6A3D9A", P="#1F6FB2", X="#C0392B", H="#2E8B57", grey="#555555",
         lgrey="#EDEDED", orange="#D98324", lpurple="#EFE7F6", lblue="#E4EEF8", lred="#F8E5E3",
         lgreen="#E3F1E8", brain="#8E6BB8")


def box(ax, x, y, w, h, text, fc, ec, fs=8, bold=False, tc="black", r=0.02):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0.005,rounding_size={r}",
                                fc=fc, ec=ec, lw=1.0))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=tc,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x1, y1, x2, y2, color="black", lw=1.2, style="-|>", ls="-", rad=0.0, ms=10):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=ms, color=color,
                                 lw=lw, linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


# ======================= Figure 1 =======================
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9), gridspec_kw=dict(width_ratios=[1.05, 1]))
ax = axes[0]; ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.0, 0.99, "a", fontsize=11, fontweight="bold", va="top")
# traditional (top)
ax.text(0.5, 0.97, "Secondary-consequence view", ha="center", va="top", fontsize=8.5, fontweight="bold", color=C["grey"])
box(ax, 0.5, 0.86, 0.36, 0.07, "Schizophrenia", C["lgrey"], C["grey"], bold=True)
for xx, t in zip([0.2, 0.5, 0.8], ["Lifestyle and\nsmoking", "Antipsychotic\nadverse effects", "Unequal access\nto care"]):
    box(ax, xx, 0.71, 0.25, 0.09, t, "white", C["grey"], fs=7)
    arrow(ax, 0.5, 0.825, xx, 0.755, C["grey"])
    arrow(ax, xx, 0.665, 0.5, 0.605, C["grey"])
box(ax, 0.5, 0.57, 0.36, 0.07, "Physical illness", C["lgrey"], C["grey"], bold=True)
ax.plot([0.03, 0.97], [0.49, 0.49], color="#BBBBBB", lw=0.8, ls=":")
# proposed (bottom)
ax.text(0.5, 0.47, "Proposed: shared, partly intrinsic process", ha="center", va="top", fontsize=8.5, fontweight="bold", color=C["D"])
box(ax, 0.5, 0.36, 0.86, 0.085, "Altered interoceptive inference\n(precision of bodily predictions and errors)", C["lpurple"], C["D"], fs=7.0, bold=True)
box(ax, 0.2, 0.17, 0.38, 0.1, "Psychiatric symptoms\n(disorganisation,\nnegative, positive)", C["lblue"], C["P"], fs=6.6)
box(ax, 0.8, 0.17, 0.38, 0.1, "Dysallostasis and\nphysical morbidity", C["lred"], C["X"], fs=6.6)
arrow(ax, 0.4, 0.32, 0.27, 0.215, C["D"])
arrow(ax, 0.6, 0.32, 0.73, 0.215, C["D"])
arrow(ax, 0.395, 0.17, 0.605, 0.17, C["grey"], style="<|-|>", ls="--")
ax.text(0.5, 0.125, "mutual\nreinforcement", ha="center", va="top", fontsize=6.3, color=C["grey"])
ax.text(0.5, 0.035, "Lifestyle, medication and access still act on both pathways", ha="center", fontsize=6.6, style="italic", color=C["grey"])

# panel b: hierarchy
ax = axes[1]; ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
ax.text(0.0, 0.99, "b", fontsize=11, fontweight="bold", va="top")
levels = [(0.80, "Cortical", ["Anterior\ninsula", "Anterior\ncingulate", "Medial\nprefrontal"], C["lpurple"], C["D"]),
          (0.53, "Subcortical", ["Hypothalamus", "Amygdala", "Striatum"], C["lblue"], C["P"]),
          (0.26, "Brainstem", ["NTS", "Parabrachial\nnucleus", "PAG"], C["lgreen"], C["H"])]
for y, name, items, fc, ec in levels:
    ax.add_patch(FancyBboxPatch((0.13, y - 0.1), 0.85, 0.2, boxstyle="round,pad=0.005,rounding_size=0.02",
                                fc="white", ec=ec, lw=0.9, ls="--"))
    ax.text(0.06, y, name, rotation=90, ha="center", va="center", fontsize=7.5, color=ec, fontweight="bold")
    for k, it in enumerate(items):
        box(ax, 0.27 + k * 0.285, y, 0.24, 0.12, it, fc, ec, fs=6.8)
for xx in [0.27, 0.555, 0.84]:
    for y1, y2 in [(0.32, 0.47), (0.59, 0.74)]:
        arrow(ax, xx - 0.03, y1, xx - 0.03, y2, C["P"], lw=1.0, ms=8)
        arrow(ax, xx + 0.03, y2, xx + 0.03, y1, C["X"], lw=1.0, ms=8)
ax.add_patch(Ellipse((0.555, 0.06), 0.86, 0.09, fc=C["lgrey"], ec=C["grey"], lw=0.8))
ax.text(0.555, 0.06, "Body: cardiac, respiratory, gastric, metabolic signals", ha="center", va="center", fontsize=6.0)
arrow(ax, 0.42, 0.1, 0.42, 0.16, C["P"], lw=1.0, ms=8)
arrow(ax, 0.69, 0.16, 0.69, 0.1, C["X"], lw=1.0, ms=8)
ax.text(0.2, 0.955, "↑ prediction errors", color=C["P"], fontsize=7)
ax.text(0.58, 0.955, "↓ predictions / autonomic control", color=C["X"], fontsize=7)
fig.tight_layout()
for ext in ["png", "pdf"]:
    fig.savefig(os.path.join(OUT, f"Fig1.{ext}"), dpi=300, bbox_inches="tight")
plt.close(fig)

# ======================= Figure 2 =======================
fig, ax = plt.subplots(figsize=(7.2, 4.2)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
box(ax, 0.12, 0.78, 0.17, 0.12, "Load u(t)\nstress, sleep loss,\ncannabis, illness", C["lgrey"], C["grey"], fs=6.8)
box(ax, 0.42, 0.78, 0.24, 0.17, "D  Disorganisation\nimprecise interoceptive\npriors; unresolved\nprediction error", C["lpurple"], C["D"], fs=7)
box(ax, 0.22, 0.33, 0.24, 0.17, "P  Poverty\nsensory attenuation:\nmuted prediction-error\nsignals", C["lblue"], C["P"], fs=7)
box(ax, 0.62, 0.33, 0.24, 0.17, "Δ  Distortion\nimpervious priors:\noverprecise, erroneous\nhigh-level priors", C["lred"], C["X"], fs=7)
box(ax, 0.89, 0.55, 0.19, 0.2, "Physical\nmorbidity\ncardiometabolic,\nrespiratory,\ndelayed help-seeking", "white", C["grey"], fs=6.8)
arrow(ax, 0.205, 0.78, 0.30, 0.78, C["grey"], lw=1.4)
ax.text(0.25, 0.80, "+r", fontsize=7, color=C["grey"], ha="center")
# D -> P, D -> Delta
arrow(ax, 0.36, 0.69, 0.25, 0.42, C["D"], lw=1.6)
ax.text(0.255, 0.58, "+α S(D)", color=C["D"], fontsize=7.5)
arrow(ax, 0.48, 0.69, 0.59, 0.42, C["D"], lw=1.6)
ax.text(0.545, 0.53, "+β S(D; θ)\n(higher threshold)", color=C["D"], fontsize=7.5)
# P -> D feedback
arrow(ax, 0.15, 0.42, 0.31, 0.74, C["P"], lw=1.1, ls="--", rad=-0.25)
ax.text(0.08, 0.56, "+γP\nfeedback", color=C["P"], fontsize=7)
# Delta -| D
arrow(ax, 0.70, 0.42, 0.545, 0.74, C["X"], lw=1.1, ls="--", rad=0.3, style="-[", ms=6)
ax.text(0.64, 0.665, "−δΔD\n'explaining away'", color=C["X"], fontsize=7)
# mutual inhibition
arrow(ax, 0.48, 0.385, 0.36, 0.385, C["X"], style="-[", ms=5, lw=2.4)
arrow(ax, 0.36, 0.335, 0.48, 0.335, C["P"], style="-[", ms=5, lw=1.0)
ax.text(0.42, 0.415, "partial competition", ha="center", va="bottom", fontsize=6.4, color=C["grey"])
ax.text(0.42, 0.265, "Δ⊣P strong\nP⊣Δ weak", ha="center", va="center", fontsize=6.0, color=C["grey"])
# self loops
for (x, y, c) in [(0.42, 0.87, C["D"]), (0.22, 0.245, C["P"]), (0.62, 0.245, C["X"])]:
    sgn = 1 if y > 0.5 else -1
    arrow(ax, x - 0.05, y + sgn * 0.005, x + 0.05, y + sgn * 0.005, c, rad=-0.9 * sgn, lw=1.0, ms=8)
ax.text(0.42, 0.955, "self-reinforcement (Hill term)", ha="center", fontsize=6.8, color=C["D"])
ax.text(0.22, 0.12, "entrenched attenuation", ha="center", fontsize=6.8, color=C["P"])
ax.text(0.62, 0.12, "prior entrenchment", ha="center", fontsize=6.8, color=C["X"])
# outputs
arrow(ax, 0.54, 0.83, 0.85, 0.655, C["grey"], lw=1.0, rad=-0.15)
arrow(ax, 0.745, 0.33, 0.80, 0.48, C["grey"], lw=1.0)
arrow(ax, 0.30, 0.25, 0.85, 0.44, C["grey"], lw=1.0, rad=0.35)
arrow(ax, 0.92, 0.66, 0.55, 0.86, C["grey"], lw=0.9, ls=":", rad=0.3)
ax.text(0.82, 0.93, "physical illness\nadds load", fontsize=6.8, color=C["grey"], ha="center")
ax.text(0.02, 0.03, "Each variable also decays at its own rate (k_D, k_P, k_Δ), so health is a stable state. "
        "Solid arrows, drive; dashed, feedback; bars, inhibition.", fontsize=6.8, color=C["grey"])
for ext in ["png", "pdf"]:
    fig.savefig(os.path.join(OUT, f"Fig2.{ext}"), dpi=300, bbox_inches="tight")
plt.close(fig)

# ======================= Figure 3 =======================
fig = plt.figure(figsize=(7.2, 3.7))
ax = fig.add_axes([0.04, 0.12, 0.6, 0.8])
x = np.linspace(0, 10, 800)
def well(c, d, w):
    return -d * np.exp(-((x - c) / w) ** 2)
V = 0.012 * (x - 5) ** 4 / 6 + well(1.2, 1.1, 0.75) + well(3.9, 0.35, 0.5) + well(5.8, 1.5, 0.45) + well(7.4, 1.6, 0.45) + well(8.9, 2.1, 0.45)
V = V - V.min()
ax.plot(x, V, color="black", lw=1.4)
top = V.max()
def ball(xc, color, label, sub, lx, ly):
    yc = np.interp(xc, x, V)
    ax.plot(xc, yc + 0.17, "o", ms=11, color=color, mec="black", mew=0.6, zorder=5)
    ax.text(lx, ly, label, ha="center", fontsize=7.6, fontweight="bold", color=color)
    ax.text(lx, ly - 0.25, sub, ha="center", va="top", fontsize=6.6, color=C["grey"])
ball(1.2, C["H"], "Healthy", "low D, P, Δ;\nstable", 1.2, top + 0.2)
ball(3.9, C["D"], "At risk", "D rising;\nshallow", 3.6, top + 0.2)
ball(5.8, C["P"], "P-dominant", "high D and P", 5.6, top + 0.2)
ball(7.4, "#17A2A2", "Mixed", "D, P and Δ", 7.15, top + 0.2)
ball(8.9, C["X"], "Δ-dominant", "Δ high; can\noutlast D", 8.95, top + 0.2)
arrow(ax, 1.6, np.interp(1.6, x, V) + 0.4, 3.6, np.interp(3.6, x, V) + 0.45, C["D"], rad=-0.35, lw=1.0)
ax.text(2.4, np.interp(2.4, x, V) + 0.75, "load u ↑", color=C["D"], fontsize=7, ha="center")
arrow(ax, 4.2, np.interp(4.2, x, V) + 0.3, 5.6, np.interp(5.6, x, V) + 0.75, C["P"], rad=-0.3, lw=1.0)
arrow(ax, 4.3, np.interp(4.3, x, V) + 0.5, 7.2, np.interp(7.2, x, V) + 0.75, "#17A2A2", rad=-0.3, lw=1.0)
arrow(ax, 4.4, np.interp(4.4, x, V) + 0.7, 8.7, np.interp(8.7, x, V) + 0.75, C["X"], rad=-0.3, lw=1.0, ls="--")
ax.set_ylim(V.min() - 0.1, top + 0.45)
ax.set_xticks([]); ax.set_yticks([])
for s in ["top", "right"]: ax.spines[s].set_visible(False)
ax.set_ylabel("Potential (resistance to change)")
ax.set_xlabel("Illness state (schematic projection of D, P, Δ)")
ax.text(0.0, 1.03, "Basin depth = stability; deeper basins predict slower recovery and treatment resistance",
        transform=ax.transAxes, fontsize=7, color=C["grey"])
# intervention panel
ax2 = fig.add_axes([0.67, 0.08, 0.32, 0.86]); ax2.set_xlim(0, 1); ax2.set_ylim(0, 1); ax2.axis("off")
ax2.text(0.5, 0.98, "Hypothesised intervention targets", ha="center", va="top", fontsize=8, fontweight="bold")
items = [("Prevent", "Reduce load and D before the fold\n(sleep, stress, cannabis; HRV\nbiofeedback, interoceptive training)", C["H"], C["lgreen"]),
         ("Recalibrate", "Correct P or Δ: restore weight given\nto bodily signals, revise erroneous priors\n(interoceptive exposure, CBTp)", C["D"], C["lpurple"]),
         ("Destabilise", "Flatten deep basins to allow\ntransition (no specific approach\nyet identified)", C["X"], C["lred"]),
         ("Maintain", "Monitor early-warning signals\nand physical health to prevent\nrelapse", C["P"], C["lblue"])]
for k, (t, d, ec, fc) in enumerate(items):
    y = 0.8 - k * 0.215
    ax2.add_patch(FancyBboxPatch((0.02, y - 0.09), 0.96, 0.18, boxstyle="round,pad=0.005,rounding_size=0.02", fc=fc, ec=ec, lw=0.9))
    ax2.text(0.06, y + 0.055, t, fontsize=7.5, fontweight="bold", color=ec, va="center")
    ax2.text(0.06, y - 0.02, d, fontsize=6.2, va="center")
for ext in ["png", "pdf"]:
    fig.savefig(os.path.join(OUT, f"Fig3.{ext}"), dpi=300, bbox_inches="tight")
plt.close(fig)
print("done")
