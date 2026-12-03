"""Homeostatic layer for the D-P-Delta model (Supplementary Note 3).

Krishnadas R, Constant A, Palaniyappan L. Supplementary Software.

Links the interoceptive triad (dpd_model.py, unchanged) to a regulated
physiological variable and to a slow physical-burden variable H, following the
control architecture of interoceptive active inference (Pezzulo et al. 2015;
Owens et al. 2018; Allen et al. 2022):

  * a descending set-point prediction mu is the reference ("equilibrium
    point") of fast autonomic reflexes, with gain set by its precision;
  * ascending interoceptive prediction errors that reach higher levels engage
    slow, anticipatory allostatic / behavioural regulation;
  * precision decides which route operates.

The triad sets the precisions and the set point (definitions unchanged):

  pi_prior = pi0*(1 - D) + pi_X*X     D lowers, Delta (X) adds (over)precision
  pi_err   = pi0*(1 - P)              P attenuates ascending error gain
  mu       = x* + b*X + eta_D(t)      Delta displaces the set point; D jitters it

  tau dx/dt = d(t) - k_R*pi_prior*(x - mu) - y + noise          physiology (fast)
  tau dy/dt = k_A*g(pi_err)*(x - mu_X) - lam_y*y                allostasis (slow)
      g(pi) = pi^4 / (pi^4 + th_A^4),  mu_X = x* + b*X
  xi        = pi_err/(pi_err + pi_prior) * (x - mu)^2           unresolved weighted error (stress signal)
  dH/dt     = eps_H*{[kap_x*(x - x*)^2 + kap_xi*xi](1 - H) - rho*H}   physical burden (slowest)
  u_eff     = u + phi*H                                          burden feeds back as load on D

d(t) = d0*u_eff + acute pulses + chronic challenges. x* = 0. All of this is
phenomenological and illustrative: NOT derived from, or fitted to, data.
"""
import numpy as np
import dpd_model as m

HP = dict(
    pi0=1.0,     # baseline precision of set-point prior and of ascending error
    pi_X=2.0,    # extra (over)precision conferred by Delta
    b=1.0,       # set-point displacement per unit Delta
    k_R=2.0,     # autonomic reflex gain (scaled by set-point precision)
    k_A=1.5,     # allostatic gain
    th_A=0.5,    # error precision at which ascending errors half-engage allostasis
    lam_y=0.05,  # leak of allostatic action
    sig_x=0.25,  # physiological noise
    sig_mu=0.8,  # set-point jitter at D = 1
    d0=0.6,      # drift of x per unit effective load
    tau=0.05,    # fast timescale (relative to D-P-Delta time units)
    eps_H=0.02,  # slow timescale of physical burden
    kap_x=1.0,   # burden from deviation (x - x*)^2
    kap_xi=1.0,  # burden from the stress signal xi
    rho=0.2,     # repair
    phi=0.0,     # feedback of H to load
)


def precisions(D, P, X, hp):
    return hp["pi0"] * (1 - D) + hp["pi_X"] * X, hp["pi0"] * (1 - P)


def simulate(T, dt, u_fn, x0=(0.05, 0.0, 0.0), hp=None, p=None, clamp=None, pulses=(),
             challenge_fn=None, seed=0, H0=0.0, record_every=10):
    """Euler-Maruyama integration of the triad plus homeostatic layer.

    clamp=(D, P, X) holds the triad fixed (signature runs); otherwise the triad
    evolves with dpd_model.rhs under u_eff = u + phi*H.
    pulses: list of (t_on, amplitude) acute perturbations of x.
    challenge_fn(t): additional sustained drift on x (chronic challenge)."""
    hp = {**HP, **(hp or {})}
    p = {**m.DEFAULT, **(p or {})}
    rng = np.random.default_rng(seed)
    D, P, X = clamp if clamp is not None else x0
    x = y = eta = 0.0
    H = H0
    sq = np.sqrt(dt)
    kick = {int(round(t / dt)): a for t, a in pulses}
    keys = "t D P X x y H xi".split()
    out = {k: [] for k in keys}
    for i in range(int(T / dt)):
        t = i * dt
        ueff = u_fn(t) + hp["phi"] * H
        pi_pr, pi_er = precisions(D, P, X, hp)
        mu_X = hp["b"] * X
        eta += -eta / hp["tau"] * dt + hp["sig_mu"] * D * np.sqrt(2 / hp["tau"]) * sq * rng.standard_normal()
        mu = mu_X + eta
        drift = hp["d0"] * ueff + (challenge_fn(t) if challenge_fn else 0.0)
        gate = pi_er ** 4 / (pi_er ** 4 + hp["th_A"] ** 4)
        dx = (drift - hp["k_R"] * pi_pr * (x - mu) - y) / hp["tau"]
        dy = (hp["k_A"] * gate * (x - mu_X) - hp["lam_y"] * y) / hp["tau"]
        xi = pi_er / (pi_er + pi_pr + 1e-12) * (x - mu) ** 2
        dH = hp["eps_H"] * ((hp["kap_x"] * x ** 2 + hp["kap_xi"] * xi) * (1 - H) - hp["rho"] * H)
        x += dt * dx + 0.5 * hp["sig_x"] * np.sqrt(2 / hp["tau"]) * sq * rng.standard_normal()
        x += kick.get(i, 0.0)
        y += dt * dy
        H = min(max(H + dt * dH, 0.0), 1.0)
        if clamp is None:
            D, P, X = np.clip(np.array([D, P, X]) + dt * m.rhs((D, P, X), ueff, p), 0, 1)
        if i % record_every == 0:
            for k, v in zip(keys, (t, D, P, X, x, y, H, xi)):
                out[k].append(float(v))
    return {k: np.array(v) for k, v in out.items()}
