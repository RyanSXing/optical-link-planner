#!/usr/bin/env python
"""Generate the README figures. Offline -- needs no database.

Figure (a) is the one that makes an optical engineer stop scrolling: GSNR
against launch power, showing the linear-noise-limited rise, the
nonlinear-limited rollover, and the closed-form optimum marked where calculus
says it should be.

Figure (b) is total Tb/s against reach for both fiber types, which is the
engineering answer to "how far can I go and at what capacity".
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from optical.constants import dbm_to_w, lin_to_db  # noqa: E402
from optical.fiber import G652D, G654E  # noqa: E402
from optical.link import Amplifier, GridConfig, Link, Route, evaluate  # noqa: E402
from optical.nli import nli_power_w  # noqa: E402
from optical.snr import optimum_launch_power_dbm  # noqa: E402
from planner.baseline import best_uniform_power  # noqa: E402
from planner.optimize import optimize_launch_powers  # noqa: E402
from planner.routes import load_routes  # noqa: E402

FIGURES = Path(__file__).resolve().parent.parent / "docs" / "figures"
GRID = GridConfig(96, 50.0, 32.0)
AMP = Amplifier("EDFA", 5.0, 25.0)


def figure_gsnr_vs_launch_power() -> Path:
    """GSNR vs launch power with the closed-form optimum marked."""
    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=150)
    powers = np.linspace(-10.0, 6.0, 400)

    for route, style in (
        (Route("800 km (10 x 80 km)", 800.0, 80.0), "-"),
        (Route("2000 km (25 x 80 km)", 2000.0, 80.0), "--"),
        (Route("5600 km (86 x 65 km)", 5600.0, 65.0), ":"),
    ):
        link = Link(route, G652D, AMP, GRID)
        centre = GRID.n_channels // 2
        p_ase = float(link.ase_power_w()[centre])
        eta_matrix = link.eta_matrix()

        gsnr_db = []
        for p in powers:
            p_w = dbm_to_w(np.full(GRID.n_channels, p))
            p_nli = float(nli_power_w(eta_matrix, p_w, link.n_spans)[centre])
            gsnr_db.append(float(lin_to_db(dbm_to_w(p) / (p_ase + p_nli))))
        gsnr_db = np.array(gsnr_db)

        (line,) = ax.plot(powers, gsnr_db, style, linewidth=2, label=route.name)

        eta_total = float(link.eta_total_per_channel()[centre])
        p_opt = float(optimum_launch_power_dbm(p_ase, eta_total))
        idx = int(np.argmin(np.abs(powers - p_opt)))
        ax.plot(
            p_opt,
            gsnr_db[idx],
            "o",
            color=line.get_color(),
            markersize=9,
            markeredgecolor="black",
            markeredgewidth=0.8,
            zorder=5,
        )
        ax.annotate(
            f"$P_{{opt}}$ = {p_opt:+.2f} dBm\nGSNR = {gsnr_db[idx]:.2f} dB",
            xy=(p_opt, gsnr_db[idx]),
            xytext=(p_opt + 0.6, gsnr_db[idx] - 3.2),
            fontsize=8,
            arrowprops={"arrowstyle": "-", "lw": 0.7, "color": "grey"},
        )

    # Format thresholds, so the reader can see which rung each curve reaches.
    from optical.modulation import FORMATS

    for fmt in FORMATS:
        ax.axhline(fmt.required_snr_db, color="grey", linewidth=0.5, alpha=0.5)
        ax.text(5.9, fmt.required_snr_db + 0.15, fmt.name, fontsize=6.5, color="grey", ha="right")

    ax.set_xlabel("Launch power per channel (dBm)")
    ax.set_ylabel("GSNR, centre channel (dB)")
    ax.set_title(
        "GSNR vs launch power, G.652.D, 96 x 32 GBd on a 50 GHz grid\n"
        "closed-form optimum $P_{opt} = (P_{ASE}/2\\eta)^{1/3}$ marked",
        fontsize=10,
    )
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left", fontsize=8)
    ax.set_xlim(-10, 6)
    fig.tight_layout()

    out = FIGURES / "gsnr_vs_launch_power.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def figure_capacity_vs_reach() -> Path:
    """Total Tb/s vs reach for both fiber types, optimized and uniform."""
    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=150)
    distances = np.array(
        [80, 200, 400, 800, 1200, 2000, 3000, 4000, 5600, 7000, 8500, 10000, 11800], dtype=float
    )

    for fiber, colour in ((G652D, "tab:blue"), (G654E, "tab:red")):
        span = 80.0 if fiber is G652D else 65.0
        opt_tbps, uni_tbps = [], []
        for d in distances:
            link = Link(Route(f"{d:.0f} km", float(d), span), fiber, AMP, GRID)
            opt_tbps.append(optimize_launch_powers(link).total_capacity_tbps)
            uni_tbps.append(best_uniform_power(link).total_capacity_tbps)
        ax.plot(
            distances,
            opt_tbps,
            "-o",
            color=colour,
            markersize=4,
            linewidth=2,
            label=f"{fiber.itu_grade}, per-channel optimized ({span:.0f} km spans)",
        )
        ax.plot(
            distances,
            uni_tbps,
            "--",
            color=colour,
            linewidth=1.2,
            alpha=0.7,
            label=f"{fiber.itu_grade}, best uniform + single format",
        )

    for route in load_routes():
        if "London" in route.name or "Tokyo" in route.name:
            ax.axvline(route.distance_km, color="grey", linestyle="-.", linewidth=0.8)
            ax.text(
                route.distance_km,
                ax.get_ylim()[1] * 0.97,
                f" {route.name.split(' (')[0]}",
                rotation=90,
                fontsize=7,
                va="top",
                color="dimgrey",
            )

    ax.set_xlabel("Reach (km)")
    ax.set_ylabel("Total route capacity (Tb/s)")
    ax.set_title(
        "Capacity vs reach, 96 x 32 GBd on a 50 GHz grid, EDFA NF 5 dB\n"
        "solid: per-channel launch power and format; dashed: best uniform both",
        fontsize=10,
    )
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_xlim(0, 12200)
    fig.tight_layout()

    out = FIGURES / "capacity_vs_reach.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def figure_per_channel_profile() -> Path:
    """Why per-channel optimization has anything to do: the GSNR tilt across the
    band, and the launch-power shape the optimizer chooses in response."""
    route = next(r for r in load_routes() if "London" in r.name)
    link = Link(route, G652D, AMP, GRID)
    uniform = best_uniform_power(link)
    optimized = optimize_launch_powers(link)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 6.0), dpi=150, sharex=True)
    idx = np.arange(GRID.n_channels)

    ax1.plot(
        idx,
        [c.launch_power_dbm for c in uniform.channels],
        "--",
        label=f"uniform ({uniform.launch_power_dbm:+.2f} dBm)",
    )
    ax1.plot(idx, optimized.launch_powers_dbm, "-", linewidth=2, label="per-channel optimized")
    ax1.set_ylabel("Launch power (dBm)")
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.25)
    ax1.set_title(
        f"{route.name}, {route.distance_km:.0f} km, {route.span_count} spans, G.652.D\n"
        "per-channel launch power and the GSNR tilt that motivates it",
        fontsize=10,
    )

    ax2.plot(
        idx,
        [c.gsnr_db for c in evaluate(link, uniform.launch_power_dbm)],
        "--",
        label="GSNR, uniform",
    )
    ax2.plot(
        idx, [c.gsnr_db for c in optimized.channels], "-", linewidth=2, label="GSNR, optimized"
    )
    from optical.modulation import FORMATS

    for fmt in FORMATS:
        y = fmt.required_snr_db + link.margin_db
        if ax2.get_ylim()[0] < y < ax2.get_ylim()[1]:
            ax2.axhline(y, color="grey", linewidth=0.5, alpha=0.6)
            ax2.text(
                GRID.n_channels - 1,
                y + 0.05,
                f"{fmt.name} + margin",
                fontsize=6.5,
                color="grey",
                ha="right",
            )
    ax2.set_xlabel("Channel index (low frequency -> high frequency)")
    ax2.set_ylabel("GSNR (dB)")
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    out = FIGURES / "per_channel_profile.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    for fn in (figure_gsnr_vs_launch_power, figure_capacity_vs_reach, figure_per_channel_profile):
        print(f"-> {fn()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
