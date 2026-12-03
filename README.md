# Interoceptive triad model (D–P–Δ)

Code for the illustrative dynamical model in:

> Krishnadas R., Constant A. & Palaniyappan L. *Rethinking physical illness in schizophrenia: an interoceptive inference perspective.* (submitted to Nature Mental Health).

The model is phenomenological and hypothesis-generating. Parameters are illustrative, not fitted to data.

- **D, disorganisation:** imprecise interoceptive priors.
- **P, poverty:** sensory attenuation (reduced gain on prediction errors).
- **Δ, distortion:** impervious, overprecise, erroneous high-level priors.

## Files

| File | What it does |
|---|---|
| `dpd_model.py` | Triad equations, default parameters, equilibria and Jacobian (Supplementary Note 1) |
| `run_simulations.py` | Bifurcation, hysteresis, phenotype map, critical slowing down and interventions (Supplementary Fig. 1) |
| `homeostatic_layer.py` | Homeostatic layer linking the triad to physiology and physical burden (Supplementary Note 3) |
| `run_homeostatic.py` | Homeostatic-layer simulations (Supplementary Fig. 2) |
| `run_sensitivity.py` | Global sensitivity analysis: Latin-hypercube robustness, Sobol indices with bootstrap CIs, Hill-coefficient check (Supplementary Note 4) |
| `make_main_figures.py` | Main-text Figs 1–3 |
| `make_sensitivity_figure.py` | Supplementary Fig. 3 |
| `results/` | Outputs used in the paper (JSON and NPZ) |

## How to run

Python 3.10 or later.

```bash
pip install -r requirements.txt
python run_simulations.py out
python run_homeostatic.py out
python run_sensitivity.py out        # about 10 minutes
python make_main_figures.py out
python make_sensitivity_figure.py out
```

Each script writes its figures and results into the folder given (here `out`). Random seeds are fixed, so results should match those in `results/`. The paper's results were produced with numpy 2.5, scipy 1.18, matplotlib 3.11 and SALib 1.6.

## Licence

MIT (see `LICENSE`).
