"""
D-P-Delta interoceptive triad model (revised, bounded, bistable version).

Krishnadas R, Constant A, Palaniyappan L. Supplementary Note 1 code.

State variables D (interoceptive disorganisation), P (interoceptive poverty)
and X (= Delta, interoceptive distortion), each on [0, 1].

    dD/dt = [r_D*u + a_D*S(D;th_D) + g*P]*(1-D) - k_D*D - d*X*D
    dP/dt = alpha*S(D;th_P)*(1-P)               - k_P*P - e_XP*X*P
    dX/dt = [beta*S(D;th_X) + c_X*S(X;th_XX)]*(1-X) - k_X*X - e_PX*P*X

S(x; th) = x^n / (th^n + x^n) is a Hill function (n >= 2).
u >= 0 is an exogenous load (stress, sleep loss, cannabis, illness).
Noise is state-dependent (Jacobi type): sigma*sqrt(x(1-x)) dW, which keeps
trajectories inside [0, 1].

The model is phenomenological: it illustrates the qualitative claims of the
Perspective (stable health, threshold-dependent transitions, hysteresis,
competition between P and Delta, early-warning signals). It is NOT derived
from, or fitted to, data.
"""
import numpy as np

DEFAULT = dict(
    r_D=0.3,    # sensitivity of D to exogenous load u
    a_D=1.2,    # self-excitation of D (unresolved prediction error begets more)
    th_D=0.45,  # half-activation of D self-excitation
    g=0.30,     # feedback from P to D (poverty starves model of corrective input)
    k_D=0.60,   # recovery (decay) rate of D
    d=0.30,     # 'explaining away' of D by distorted priors
    alpha=0.3,  # drive from D to P
    th_P=0.40,  # half-activation for P
    c_P=1.3,    # self-excitation of P (entrenched attenuation / reduced self-efficacy)
    th_PP=0.5,  # half-activation for P self-excitation
    k_P=0.40,   # recovery rate of P
    e_XP=0.8,   # inhibition of P by Delta (partial; stronger direction)
    beta=0.3,   # drive from D to Delta
    th_X=0.55,  # threshold of D for Delta (smooth version of theta)
    c_X=1.3,    # self-excitation of Delta (entrenchment of erroneous priors)
    th_XX=0.5,  # half-activation for Delta self-excitation
    k_X=0.40,   # recovery rate of Delta
    e_PX=0.5,   # inhibition of Delta by P (partial; weaker direction)
    n=4,        # Hill coefficient
)


def S(x, th, n):
    x = np.clip(x, 0, 1)
    return x ** n / (th ** n + x ** n)


def rhs(state, u, p):
    D, P, X = state
    n = p["n"]
    dD = (p["r_D"] * u + p["a_D"] * S(D, p["th_D"], n) + p["g"] * P) * (1 - D) \
        - p["k_D"] * D - p["d"] * X * D
    dP = (p["alpha"] * S(D, p["th_P"], n) + p["c_P"] * S(P, p["th_PP"], n)) * (1 - P) - p["k_P"] * P - p["e_XP"] * X * P
    dX = (p["beta"] * S(D, p["th_X"], n) + p["c_X"] * S(X, p["th_XX"], n)) * (1 - X) \
        - p["k_X"] * X - p["e_PX"] * P * X
    return np.array([dD, dP, dX])


def simulate(x0, u_fn, T=200.0, dt=0.01, sigma=0.0, p=None, seed=0):
    """Euler-Maruyama integration. u_fn(t) gives the load at time t."""
    p = {**DEFAULT, **(p or {})}
    rng = np.random.default_rng(seed)
    nsteps = int(T / dt)
    out = np.empty((nsteps + 1, 3))
    x = np.array(x0, dtype=float)
    out[0] = x
    for i in range(nsteps):
        t = i * dt
        drift = rhs(x, u_fn(t), p)
        noise = sigma * np.sqrt(np.clip(x * (1 - x), 0, None)) * rng.normal(size=3) * np.sqrt(dt)
        x = np.clip(x + drift * dt + noise, 0.0, 1.0)
        out[i + 1] = x
    return np.arange(nsteps + 1) * dt, out


def equilibrium(x0, u, p=None, T=400.0, dt=0.02):
    _, tr = simulate(x0, lambda t: u, T=T, dt=dt, p=p)
    return tr[-1]


def jacobian(x, u, p=None, h=1e-6):
    p = {**DEFAULT, **(p or {})}
    J = np.zeros((3, 3))
    f0 = rhs(x, u, p)
    for j in range(3):
        xp = np.array(x, float)
        xp[j] += h
        J[:, j] = (rhs(xp, u, p) - f0) / h
    return J


if __name__ == "__main__":
    p = DEFAULT
    J0 = jacobian([0, 0, 0], 0.0)
    print("Eigenvalues at healthy state (u=0):", np.round(np.linalg.eigvals(J0), 3))
    for u in [0.0, 0.1, 0.2, 0.3, 0.4]:
        print(u, "from healthy:", np.round(equilibrium([0, 0, 0], u), 3),
              "| from ill:", np.round(equilibrium([0.9, 0.1, 0.9], u), 3))
