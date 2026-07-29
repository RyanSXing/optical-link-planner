"""Per-channel launch-power optimization with SciPy.

THE DISCONTINUITY PROBLEM
-------------------------
The thing we actually want to maximise -- total delivered Tb/s -- is a step
function of launch power. A channel sitting at 13.9 dB GSNR carries DP-8QAM;
nudge it to 14.0 dB and it jumps to DP-16QAM, two more bits per symbol. The
objective is piecewise constant, so its gradient is zero almost everywhere and
undefined at the jumps. Handing that directly to L-BFGS-B gets you back
whatever you started with.

Two surrogates are implemented, and which one you pick is a real engineering
choice rather than an implementation detail:

  "shannon"     Maximise sum of 2*R_s*log2(1+GSNR). Smooth, strictly
                increasing in every channel's GSNR, and cheap -- an analytic
                gradient is available (see `_shannon_objective`). It optimises
                the *information* the link could carry, then formats are
                assigned afterwards. Its blind spot is exactly the cliff
                above: it will happily spend GSNR on a channel that is already
                mid-plateau instead of pushing a neighbour over a threshold.

  "soft_ladder" Replace each hard threshold with a logistic of width
                `temperature` dB, so the ladder becomes a smooth staircase
                that the optimizer can see the risers of. As temperature -> 0
                this converges to the true objective, but the surface gets
                stiffer and L-BFGS-B needs more iterations. Uses numerical
                gradients.

  "best"        Run both surrogates, score both on the TRUE discrete ladder,
                and keep the winner. This is the default, and it is not
                hedging: the two surrogates fail in different places, and
                which one wins is link-dependent. On a link whose channels sit
                mid-plateau, "shannon" gains nothing at all -- capacity is
                flat over a several-dB band of launch power, so there is
                genuinely nothing to win, and the honest answer is 0%. On a
                link whose channels sit just under a threshold, "soft_ladder"
                finds real Tb/s by pushing the ones within reach over the
                edge. Picking per link, and scoring on truth, is what an
                engineer would actually do.

Either way the *reported* capacity is always the true discrete ladder value.
The surrogate steers the search; it never scores the answer.

CONDITIONING
------------
The decision variable is launch power in dBm, not watts. Bounds are natural in
dBm, the variable is O(1) rather than O(1e-4), and the log scaling matches the
curvature of the problem.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from optical.constants import dbm_to_w
from optical.link import ChannelResult, Link, evaluate, total_capacity_tbps
from optical.modulation import FORMATS
from optical.snr import optimum_launch_power_dbm

DEFAULT_BOUNDS_DBM = (-10.0, 6.0)
DEFAULT_TEMPERATURE_DB = 0.35
LN10_OVER_10 = np.log(10.0) / 10.0


@dataclass(frozen=True)
class OptimizeResult:
    launch_powers_dbm: np.ndarray
    total_capacity_tbps: float
    channels: list[ChannelResult]
    n_iterations: int
    n_function_evals: int
    converged: bool
    objective: str


def _gsnr_and_denominator(
    link: Link, eta_matrix: np.ndarray, p_w: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (GSNR, D, s) where D = P_ASE + P_NLI and s = eta @ p^2."""
    p_ase = link.ase_power_w()
    s = eta_matrix @ (p_w**2)
    d = p_ase + link.n_spans * p_w * s
    return p_w / d, d, s


def _shannon_objective(
    u_dbm: np.ndarray, link: Link, eta_matrix: np.ndarray
) -> tuple[float, np.ndarray]:
    """-sum(Shannon capacity) and its exact gradient w.r.t. launch power in dBm.

    With D_i = A + n*p_i*s_i, s_i = sum_j M_ij p_j^2 and c_i = (2R/ln2)/(1+GSNR_i):

        dJ/dp_k = c_k * A / D_k^2  -  2*n*p_k * sum_i (c_i p_i^2 / D_i^2) M_ik

    The first term is the channel's own gain from more power; the second is the
    nonlinear damage it does to every channel including itself. The analytic
    form matters: with 96-120 channels a numerical gradient costs ~100 extra
    objective evaluations per iteration, and the sweep runs ~1350 of these.
    """
    p_w = dbm_to_w(u_dbm)
    p_ase = link.ase_power_w()
    n = link.n_spans
    s = eta_matrix @ (p_w**2)
    d = p_ase + n * p_w * s
    gsnr = p_w / d

    two_r = 2.0 * link.grid.symbol_rate_gbd
    value = -float(np.sum(two_r * np.log2(1.0 + gsnr)))

    c = (two_r / np.log(2.0)) / (1.0 + gsnr)
    dj_dp = c * p_ase / d**2 - 2.0 * n * p_w * (eta_matrix.T @ (c * p_w**2 / d**2))
    grad_dbm = -dj_dp * p_w * LN10_OVER_10  # chain rule dp/du, and J -> -J
    return value, grad_dbm


def _soft_ladder_objective(
    u_dbm: np.ndarray, link: Link, eta_matrix: np.ndarray, temperature_db: float
) -> tuple[float, np.ndarray]:
    """-sum(smoothed ladder capacity) and its exact gradient w.r.t. dBm.

    Each rung contributes its bit increment times a logistic centred on its
    threshold, so the staircase becomes differentiable and the optimizer can see
    the risers:

        bits_i = sum_r inc_r * sigmoid((gsnr_db_i - t_r) / T)

    Differentiating, with sigma_r = sigmoid((g_i - t_r)/T):

        dbits_i/dg_i = sum_r inc_r * sigma_r * (1 - sigma_r) / T

    and the GSNR sensitivity reuses the algebra from `_shannon_objective`. With
    D_i = A_i + n*p_i*s_i,

        d(ln gsnr_i)/dp_k = delta_ik * A_k / (p_k * D_k)
                            - 2*n*p_i*M_ik*p_k / D_i

    Converting to the dBm variable cancels the log factors exactly:

        dJ/du_k = -R_s * [ b'_k * A_k/D_k
                           - 2*n*p_k^2 * sum_i (b'_i * p_i / D_i) * M_ik ]

    Without this the surrogate needed a numerical Jacobian -- 121 extra
    objective evaluations per iteration on the 120-channel grid -- and the full
    sweep of ~1050 optimizations took over an hour. `make run` is supposed to be
    one command, not one command and a coffee break.
    """
    p_w = dbm_to_w(u_dbm)
    p_ase = link.ase_power_w()
    n = link.n_spans
    r_s = link.grid.symbol_rate_gbd

    s = eta_matrix @ (p_w**2)
    d = p_ase + n * p_w * s
    gsnr_db = 10.0 * np.log10(p_w / d)

    bits = np.zeros_like(gsnr_db)
    dbits_dg = np.zeros_like(gsnr_db)
    previous_bits = 0
    for fmt in FORMATS:
        increment = fmt.bits_per_symbol - previous_bits
        sigma = 1.0 / (
            1.0 + np.exp(-(gsnr_db - (fmt.required_snr_db + link.margin_db)) / temperature_db)
        )
        bits += increment * sigma
        dbits_dg += increment * sigma * (1.0 - sigma) / temperature_db
        previous_bits = fmt.bits_per_symbol

    value = -float(np.sum(bits * r_s))
    grad = -r_s * (dbits_dg * p_ase / d - 2.0 * n * p_w**2 * (eta_matrix.T @ (dbits_dg * p_w / d)))
    return value, grad


def _seed_vector(
    link: Link, bounds_dbm: tuple[float, float], x0_dbm: np.ndarray | float | None
) -> np.ndarray:
    """Starting point: the closed-form optimum, applied uniformly.

    Using the analytic answer as the seed is both a good start and a check --
    on a link where every channel is equivalent the optimizer should barely
    move off it (asserted in test_optimize.py).
    """
    n = link.grid.n_channels
    if x0_dbm is not None:
        return np.broadcast_to(np.asarray(x0_dbm, dtype=float), (n,)).astype(float)
    eta_centre = float(link.eta_total_per_channel()[n // 2])
    p_ase_centre = float(np.atleast_1d(link.ase_power_w())[n // 2])
    seed = float(optimum_launch_power_dbm(p_ase_centre, eta_centre))
    return np.full(n, float(np.clip(seed, bounds_dbm[0], bounds_dbm[1])))


def optimize_launch_powers(
    link: Link,
    objective: str = "best",
    bounds_dbm: tuple[float, float] = DEFAULT_BOUNDS_DBM,
    x0_dbm: np.ndarray | float | None = None,
    temperature_db: float = DEFAULT_TEMPERATURE_DB,
    max_iter: int = 500,
) -> OptimizeResult:
    """Maximise route capacity over the per-channel launch-power vector.

    Seeded from the closed-form optimum, which is both a good starting point
    and a useful check: on a link where every channel is equivalent, the
    optimizer should barely move off the seed (asserted in test_optimize.py).
    """
    if objective == "best":
        candidates = [
            optimize_launch_powers(link, o, bounds_dbm, x0_dbm, temperature_db, max_iter)
            for o in ("shannon", "soft_ladder")
        ]
        # The flat starting vector is itself a feasible point, so a correct
        # optimizer can never do worse than it. Including it explicitly makes
        # the implementation match that fact: a surrogate that steers a channel
        # off a threshold can otherwise return LESS true capacity than it
        # started with, which was observed on one route before this guard.
        seed = _seed_vector(link, bounds_dbm, x0_dbm)
        seed_channels = evaluate(link, seed)
        candidates.append(
            OptimizeResult(
                launch_powers_dbm=seed,
                total_capacity_tbps=total_capacity_tbps(seed_channels),
                channels=seed_channels,
                n_iterations=0,
                n_function_evals=1,
                converged=True,
                objective="seed",
            )
        )
        return max(candidates, key=lambda r: r.total_capacity_tbps)

    grid = link.grid
    eta_matrix = link.eta_matrix()  # computed once; the objective is called thousands of times

    x0 = _seed_vector(link, bounds_dbm, x0_dbm)
    bounds = [bounds_dbm] * grid.n_channels

    if objective == "shannon":
        result = minimize(
            _shannon_objective,
            x0,
            args=(link, eta_matrix),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": max_iter},
        )
    elif objective == "soft_ladder":
        result = minimize(
            _soft_ladder_objective,
            x0,
            args=(link, eta_matrix, temperature_db),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": max_iter},
        )
    else:
        raise ValueError(f"unknown objective {objective!r}; use 'shannon' or 'soft_ladder'")

    powers = np.asarray(result.x, dtype=float)
    channels = evaluate(link, powers)  # scored on the TRUE discrete ladder
    return OptimizeResult(
        launch_powers_dbm=powers,
        total_capacity_tbps=total_capacity_tbps(channels),
        channels=channels,
        n_iterations=int(result.nit),
        n_function_evals=int(result.nfev),
        converged=bool(result.success),
        objective=objective,
    )
