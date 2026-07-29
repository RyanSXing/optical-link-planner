# Optical Link Capacity Planning Toolkit

[![CI](https://github.com/RyanSXing/optical-link-planner/actions/workflows/ci.yml/badge.svg)](https://github.com/RyanSXing/optical-link-planner/actions/workflows/ci.yml)

Predicts end-to-end optical system performance across transoceanic and long-haul routes, and finds
the equipment configuration that maximises terabits per second at a given reach. It models
amplifier noise (ASE) and fiber nonlinearity (the Gaussian Noise model) to estimate generalised
signal-to-noise ratio per WDM channel, optimizes per-channel launch power and modulation format
with SciPy, and stores every result in a PostgreSQL star schema so the best configuration for any
route is one indexed query away. The two routes it was built around are **New York → London at
5,600 km** and **Los Angeles → Tokyo at 9,620 km**.

Every number below came out of a real run. Regenerate them with `make metrics`; they land in
[RESUME_METRICS.md](RESUME_METRICS.md), which is generated output and never hand-edited.

---

## Headline results

Best configuration found for the two named routes, out of 210 simulated scenarios each:

| Route | Distance | Spans | Fiber | EDFA NF | Grid | Mean launch | Mean GSNR | Total capacity |
|---|---|---|---|---|---|---|---|---|
| New York → London | 5,600 km | 86 × 65 km | G.654.E | 4.0 dB | 64 ch × 64 GBd @ 75 GHz | −0.23 dBm | 15.40 dB | **32.77 Tb/s** |
| Los Angeles → Tokyo (Unity) | 9,620 km | 148 × 65 km | G.654.E | 4.0 dB | 64 ch × 64 GBd @ 75 GHz | −0.80 dBm | 12.86 dB | **24.70 Tb/s** |

Optimizer gain over a fair uniform baseline, across 1,008 matched comparisons:

| | Value |
|---|---|
| Mean gain | **+4.9%** |
| Median gain | **0.0%** |
| Best single configuration | **+50.0%** — Pacific Light Cable Network, G.654.E, 12.29 → 18.43 Tb/s |
| Configurations improved | 499 of 1,008 |

**The median is zero, and that is the honest headline.** Capacity is a staircase: the modulation
ladder steps every 3 dB, while the channel-to-channel GSNR spread across a loaded C band is about
1.3 dB. When a whole band sits inside one rung there is genuinely nothing to win, and roughly half
the configurations are in that position. When the band straddles a threshold, per-channel
provisioning recovers a real slice. [Limitations](#limitations) explains what would widen that
spread — and it is the most interesting thing this project measured.

---

## Figures

### GSNR vs launch power — the nonlinear rollover

![GSNR vs launch power](docs/figures/gsnr_vs_launch_power.png)

Low launch power is amplifier-noise limited; high launch power is nonlinear-limited. The marked
optimum is not fitted — it is the closed form `P_opt = (P_ASE / 2η)^(1/3)` derived below, landing on
the peak of the numerically swept curve.

The two 80 km-span curves peak at the **same** launch power, −2.08 dBm, despite differing by 2.5× in
reach: both `P_ASE` and `η` scale with span count, so the count cancels inside the cube root. Reach
costs GSNR, not launch power. The 5,600 km curve peaks lower, at −3.05 dBm, because it uses 65 km
subsea spans rather than 80 km — a different span loss changes `P_ASE` per span and `L_eff`, which
does move the optimum. Span *length* matters; span *count* does not.

### Capacity vs reach, both fiber types

![Capacity vs reach](docs/figures/capacity_vs_reach.png)

G.654.E's advantage grows with distance — 0% at metro reach, **65%** at 7,191 km — because its lower
loss and larger effective area attack ASE and nonlinearity at the same time.

### Why per-channel optimization has anything to do

![Per-channel profile](docs/figures/per_channel_profile.png)

The GSNR tilt across the band comes from wavelength-dependent fiber loss plus the comb edges seeing
fewer cross-phase-modulation contributors than the centre. The optimizer answers it by pushing power
into the channels that can use it.

---

## The model

### ASE (amplifier noise)

A transparent line of `N` identical spans, each amplifier's gain matching span loss. Powers add
because the noise is incoherent:

```
P_ASE = N · NF_lin · (G − 1) · h · ν · B          G = 10^(α_dB · L_span / 10)
```

The whiteboard form follows by dividing through and taking logs:

```
OSNR_dB ≈ 58 + P_ch_dBm − NF_dB − α_dB·L_span − 10·log10(N)
```

where 58 is `−10·log10(h·ν·B_ref / 1 mW)` = 57.95 dB, computed from the constants rather than
hardcoded. That form approximates `(G − 1)` as `G`, which over-counts ASE and therefore
**understates** OSNR by exactly `10·log10(G/(G−1))` — 0.46 dB at 10 dB span loss, 0.11 dB at 16 dB,
shrinking as spans lengthen. The test suite asserts the two forms differ by precisely that amount,
rather than within a fudged tolerance. Erring conservative is the right direction for a link budget,
but it is a real bias, not rounding.

### Nonlinear interference (the GN model)

The incoherent Gaussian Noise model. NLI is additive noise, cubic in launch power, accumulating
power-wise across spans: `P_NLI = η_total · P_ch³` with `η_total = N · η_span`.

Two forms are implemented, and they must agree:

1. **Pairwise SPM + XPM sum** — equations (120) and (123) of Poggiolini 2012, transcribed from
   [oopt-gnpy](https://github.com/Telecominfraproject/oopt-gnpy)'s `science_utils.py`, which cites
   the paper equation by equation. This gives a *different* η per channel, which is what makes
   per-channel optimization meaningful rather than a no-op.
2. **Single-asinh closed form** for the centre channel:

```
η_span = (8/27) · γ² · L_eff² / (π · |β₂| · L_a · R_s²)
         · asinh( (π²/2) · |β₂| · L_a · R_s² · N_ch^(2R_s/Δf) )
```

Three things in that expression are worth being explicit about, because each is a place
implementations go wrong:

- **`L_eff` and `L_a` are different lengths.** `L_eff = (1 − e^(−α·L))/α` depends on the span;
  `L_a = 1/α` does not. Dropping `L_a` from the denominator leaves η with units of km/W² instead of
  1/W², and everything downstream is wrong by a length. There is a dimensional test for exactly this.
- **The `8/27` is `SPM_WEIGHT/2`.** GNPy's constants are `SPM_WEIGHT = 16/27` and
  `XPM_WEIGHT = 32/27`. The SPM term of ψ is `[asinh(x) − asinh(−x)]/2 = asinh(x)`; folding that ½
  into 16/27 gives 8/27. Not a fudge factor.
- **α is the *power* attenuation coefficient**, `α_np = α_dB / 4.3429`. Poggiolini writes fiber loss
  as `exp(−2αz)` with a *field* coefficient, so his `2α` is this project's `α_np`. Confusing the two
  is the single most common bug in GN-model implementations, so the constant is named
  (`DB_PER_NEPER`), documented, and checked against GNPy.

`N_ch^(2R_s/Δf)` extends the single-channel asinh argument to the full comb. It is exact in the
Nyquist limit (`Δf = R_s`, where it becomes `N_ch²` and the argument is
`(π²/2)|β₂|·L_a·B_WDM²`) and interpolates for wider grids.

### GSNR and the closed-form optimum

```
GSNR = P / (P_ASE + η·P³)
```

with both noise terms in the **symbol-rate** bandwidth, since that is what the receiver integrates.
0.1 nm OSNR is reported separately for human reading. Mixing the two bandwidths is the second most
common bug in this kind of model, so bandwidth is always an explicit argument, never a default.

Setting `d(GSNR)/dP = 0`:

```
(P_ASE + η·P³) − P·(3η·P²) = 0   →   P_ASE − 2η·P³ = 0   →   P_opt = (P_ASE / 2η)^(1/3)
```

Three consequences, all unit-tested against the implementation:

1. At the optimum, `P_NLI = P_ASE / 2` **exactly** — nonlinear noise is *half* the linear noise, not
   equal to it, which is the common wrong answer.
2. `GSNR_max = (2/3) · P_opt / P_ASE`.
3. `P_opt` is **independent of span count**, since `N` cancels inside the cube root.

### Modulation and capacity

A five-rung dual-polarisation ladder, held as data rather than branches because it becomes
`dim_modulation` verbatim:

| Format | bits/symbol | Required SNR | FEC |
|---|---|---|---|
| DP-QPSK | 4 | 6.5 dB | SD-FEC 20% |
| DP-8QAM | 6 | 10.0 dB | SD-FEC 20% |
| DP-16QAM | 8 | 13.0 dB | SD-FEC 20% |
| DP-32QAM | 10 | 16.0 dB | SD-FEC 20% |
| DP-64QAM | 12 | 19.0 dB | SD-FEC 20% |

These required-SNR values are **approximate published figures** representative of the open
literature — not measurements, and not any vendor's datasheet. Real thresholds move 1–2 dB with FEC
and DSP choices, and every capacity number here inherits that uncertainty.

The Shannon bound `C = 2·R_s·log2(1 + GSNR)` (the 2 is dual polarisation) is carried alongside every
channel so the gap between the practical ladder and theory stays visible. A test asserts each rung
sits strictly below the bound at its own threshold GSNR.

### The optimizer, and the discontinuity

Total delivered Tb/s is a **step function** of launch power: a channel at 13.9 dB GSNR carries
DP-8QAM; nudge it to 14.0 dB and it gains two bits per symbol. The gradient is zero almost
everywhere and undefined at the jumps, so handing it straight to L-BFGS-B returns the starting point.

Two smooth surrogates are implemented, both with **exact analytic Jacobians** (verified against
central differences to 1e-5 and 1.7e-7):

- **`shannon`** maximises `Σ 2·R_s·log2(1 + GSNR)`. Smooth, strictly increasing in every channel's
  GSNR, well-conditioned — but blind to the cliff: it will spend GSNR on a channel already
  mid-plateau instead of pushing a neighbour over a threshold.
- **`soft_ladder`** replaces each hard threshold with a logistic of width 0.35 dB, so the optimizer
  can see the risers. Converges to the true objective as the width → 0, at the cost of a stiffer
  surface.

Both run; both are scored on the **true discrete ladder**; the better result wins per link. The flat
seed vector is a third candidate, because a uniform vector is inside the feasible set and a correct
optimizer can never do worse than it. Before that guard existed, a surrogate pushed channels off a
threshold and returned 9% *less* capacity than it started with on one route — the guard makes the
implementation match the mathematics.

The decision variable is launch power in **dBm**, not watts: bounds are natural, the variable is
O(1) rather than O(1e-4), and the log scaling matches the problem's curvature.

The analytic Jacobians are not a micro-optimization. With numerical gradients the 120-channel grid
needed 121 extra objective evaluations per iteration and the full sweep took over an hour; the
containerized run now completes in **58 seconds**. `make run` is meant to be one command, not one
command and a coffee break.

### The baseline, and why it is fair

The comparison point is the **best** uniform configuration, found by exhaustive grid search — not an
arbitrarily bad fixed power. "Uniform" means two things, matching how a system without per-channel
provisioning actually runs:

1. One launch power for every channel, chosen as the best such value.
2. One line format for every channel — the highest that *every* usable channel can close, i.e. sized
   by the worst channel.

Point 2 carries most of the weight, and it is what the optimized case recovers. Ties on capacity are
broken on total GSNR margin: among powers delivering the most Tb/s, take the one with the most
headroom. Without that, the search returns whichever end of the plateau it scanned first — an honest
capacity attached to a misleading launch power.

---

## Validation

Three gates, all enforced as tests. Nothing downstream is trusted until they pass.

**1. Closed-form optimum.** The three identities above are asserted symbolically against the
implementation, plus numerical checks that the analytic optimum beats a 20,001-point grid search
around it and that the derivative vanishes there.

**2. Unit sanity.** `α_np = 0.04605 /km` for 0.2 dB/km; `L_eff = 21.17 km` for an 80 km span, tending
to `L_a = 21.71 km` as span length → ∞; `D = 16.5 ps/(nm·km) → |β₂| = 21.04 ps²/km`. On the reference
link — 10 × 80 km G.652.D, NF 5 dB, 96 × 32 GBd on a 50 GHz grid — the model gives
**P_opt = −2.17 dBm** and **GSNR = 19.05 dB**.

> The build spec proposed a −2…+2 dBm window for `P_opt`. The measured value is −2.17 dBm, marginally
> outside it. That is not a units error — gate 3 rules that out — it is where γ = 1.3 /W/km and a
> 4.8 THz comb actually land. The test gates at −3…+2 with the reason written beside it, rather than
> quietly adjusting a constant to hit a target window.

**3. Independent cross-check against oopt-gnpy**, the Telecom Infra Project's reference
implementation — a separate codebase with its own parameter handling, so agreement is evidence the
model is transcribed correctly rather than merely self-consistent. On the reference span:

| Quantity | Agreement with GNPy |
|---|---|
| α (power attenuation) | exact to 1e-9 |
| β₂ | within 0.1% |
| η, pairwise form | **0.065 dB** |
| η, closed form | **0.025 dB** |
| Resulting peak GSNR | **0.03 dB** |

Comfortably inside the 1 dB target. The two internal forms also agree with each other to **0.91%**,
which means the closed form and the pairwise sum are independently right rather than jointly wrong.

GNPy is a **dev-only** dependency. The physics core keeps a numpy/scipy-only footprint, and the
cross-check tests skip cleanly if it is absent.

---

## The data model

> **Grain: one row per simulation run × route × channel.**

That is the finest level at which a measurement exists — the model produces a GSNR and a capacity for
one channel of one route under one scenario, and nothing finer. Declaring the grain atomically is
what lets every higher aggregate (per-route, per-fiber, per-band, per-country Tb/s) roll up by plain
summation, with no double counting and no summary tables to keep in sync.

```
                     dim_country
                          ↑
                     dim_region                  ← snowflaked geography
                          ↑
                  dim_landing_station
                          ↑  (origin & destination roles)
      dim_run         dim_route         dim_fiber
          ↘               ↓                ↙
           ──── fact_channel_performance ────
          ↗               ↓                ↖
   dim_amplifier     dim_channel     dim_modulation
```

**One** fact table. **Six** conformed dimensions — `dim_run`, `dim_route`, `dim_fiber`,
`dim_amplifier`, `dim_modulation`, `dim_channel` — plus a three-level snowflaked geography hierarchy.
**287,280 fact rows** from 210 runs across 15 routes.

**Additivity.** `capacity_gbps` and `shannon_capacity_gbps` are fully additive, which is why every
headline number uses them. `gsnr_db`, `osnr_db` and `nli_db` are logarithms: neither additive nor
averageable in dB, so `analytics.sql` averages them as `10·log10(AVG(power(10, gsnr_db/10)))` and
says so at the call site. `margin_db` takes `MIN()`, since a route is limited by its worst channel.

Capacity is additive across **channels within one run**, never across runs — runs are mutually
exclusive designs, not parts of one system. Getting that wrong reported 404 Tb/s on an 11,806 km
route before a test caught it; there is now an invariant asserting no per-route figure exceeds the
single-configuration ceiling of 49.15 Tb/s.

**`modulation_key` is nullable** because a channel whose GSNR cannot clear DP-QPSK plus margin
carries nothing. That is a measured outcome, not missing data, so the row exists with
`capacity_gbps = 0`. A `CHECK` constraint enforces that a margin exists exactly when a format does.

**Why snowflake the geography?** Not storage. Country and region are shared by many landing stations
and many routes, and a route has *two* ends. Flattening would put
`country_a`/`region_a`/`country_b`/`region_b` on every route row and require updating both copies
whenever a country attribute changed. The cost is real and worth naming: three extra joins on every
geographic query, which makes the roll-up the slowest of the five analytical queries.

`dim_route` carries **two** FKs into `dim_landing_station`, in origin and destination roles — the
standard role-playing-dimension pattern. A single FK would model only half of every route and
silently attribute each transatlantic cable to one country.

---

## Query performance

`EXPLAIN (ANALYZE, BUFFERS)`, planning + execution, median of 5, over 287,280 fact rows.

**Best-configuration lookup for one route** — the query the API serves:

| | Median |
|---|---|
| No indexes beyond the primary key | 13.30 ms |
| FK + covering index | **3.59 ms** (3.71×) |
| Via materialized view | **0.010 ms** (1,330×) |

**The same aggregation over all routes at once** — reported deliberately:

| | Median |
|---|---|
| Unindexed | 29.65 ms |
| Indexed | 28.63 ms (**1.04×**) |

That second table is not a small-table artefact, and growing the sweep would not change it: the query
`GROUP BY`s over every row, so a sequential scan is already the optimal plan and no index can beat
it — both sides would simply scale together. Both numbers are here because quoting only the
flattering one would be dishonest. The lesson is that indexes reward *selectivity*: the covering
index earns its 3.71× because a route filter is selective, and the payload columns in its `INCLUDE`
list let the aggregation run as an index-only scan with no heap fetches.

**What the materialized view costs, as well as what it buys:**

- **Staleness.** It is a snapshot; rows loaded after the last `REFRESH` are invisible to it. Fine
  here, because the warehouse is loaded once by `sim` and then read-only. It would **not** be fine
  under continuous ingest without a refresh policy.
- **Refresh time: 880 ms** — roughly the cost of one unindexed aggregation, every time.
- Storage, plus a second thing that can be wrong. `REFRESH CONCURRENTLY` avoids locking readers but
  needs a unique index and is strictly slower.

A test asserts the view agrees exactly with the fact table immediately after a refresh, which catches
a wrong aggregation that staleness would otherwise mask.

---

## Run it

One command, on a clean machine:

```bash
make run
```

That builds the images and runs `db → sim → api`: apply schema, seed dimensions, run the full sweep,
bulk-load 287,280 fact rows, apply indexes, refresh the materialized view, then serve. The dependency
chain is the point — `api` waits on `service_completed_successfully` from `sim`, not on a port, so it
never serves a half-loaded warehouse. Measured: **58 s** for the sim stage.

Then:

```bash
curl -s localhost:8000/health
```

```json
{"status":"ok","fact_rows":287280}
```

Four read-only endpoints, each one query from `analytics.sql`: `GET /routes`,
`GET /routes/{name}/best-config`, `GET /routes/{name}/channels`, `GET /compare/fibers`. Interactive
docs at `localhost:8000/docs`.

Exactly three Compose services. The image is multi-stage — no compilers in the runtime layer, running
as a non-root user: **1.44 GB builder → 853 MB runtime**, a 41% reduction.

The physics and planner suites need no database at all:

```bash
make test-fast
```

That separation is deliberate — the part that has to be right is verifiable without standing up a
warehouse. Other targets: `make test`, `make lint`, `make metrics`, `make plots`, `make timing`,
`make image-sizes`, `make down`.

**210 tests**, 97.2% coverage of `optical/` + `planner/`.

---

## Limitations

Stated plainly, because knowing what was left out is the point.

- **No stimulated Raman scattering.** In wideband systems SRS transfers power from short to long
  wavelengths and is a first-order source of spectral tilt. Its absence is the main reason the
  modelled channel-to-channel GSNR spread is ~1.3 dB rather than several dB — and therefore the main
  reason the median optimizer gain is 0%. **Adding SRS would likely raise the measured capacity gain
  substantially**, and is the single highest-value extension.
- **No amplifier gain ripple or dynamic gain equalization.** Amplifiers are assumed perfectly flat
  and to restore every channel exactly. Real ripple accumulates over spans and is another reason
  real systems need per-channel pre-emphasis.
- **Incoherent GN accumulation.** NLI powers are added across spans, ignoring inter-span correlation.
  Standard engineering simplification; optimistic by a fraction of a dB on long links.
- **Band-average loss inside the NLI model.** ASE uses each channel's own wavelength-dependent
  attenuation exactly, but η is computed at the 1550 nm value. Loss reaches NLI only through `L_eff`,
  where a 10% swing in α moves η by well under a dB — an order of magnitude less than its effect on
  ASE.
- **Approximate FEC thresholds.** The five required-SNR values are representative published figures,
  not measurements. Everything downstream inherits ±1–2 dB.
- **No ROADM, filtering, or transceiver penalties.** No add/drop, no filter narrowing, no
  implementation penalty beyond what the FEC thresholds absorb.
- **Single format per channel, fixed grid per run.** No probabilistic constellation shaping, no
  gridless spectrum assignment.
- **No polarization-mode dispersion or nonlinear phase noise.**
- **Uniform span length per route.** Real cables vary span length along the path.

---

## Data sources and scope

Public data only.

- **Route lengths** — TeleGeography's public [submarine cable map](https://www.submarinecablemap.com/).
  Eleven routes carry published routed cable lengths with a per-row `source_url`. Four are generic
  reach classes (80 / 400 / 1,000 / 2,000 km) explicitly marked as *not deployed routes*, included so
  the capacity-vs-reach curve spans its full range. Every row in
  [`data/routes.csv`](data/routes.csv) carries a `distance_basis` column stating where its number came
  from — including the New York → London row, whose 5,600 km is a **great-circle distance, not a cable
  length**. The same city pair's real routed length appears separately as the Yellow cable at
  7,001 km.
- **Fiber parameters** — published nominal values from ITU-T G.652 (11/2016) and G.654 (03/2020).
  C-band loss slopes are straight-line fits to the published attenuation curves.
- **Amplifier noise figures** — a 4.0–7.0 dB sweep spanning published EDFA ranges.
- **GN model** — Poggiolini et al., *JLT* 2014 (doi:10.1109/JLT.2013.2295208) and *JLT* 2012
  (arXiv:1209.0394), transcribed via oopt-gnpy.

**This project models no vendor's products and uses no proprietary or vendor-specific
specifications.** It is not named after, affiliated with, or derived from any equipment manufacturer,
and it encodes no insider knowledge of any company's designs.

---

## Layout

```
optical/     pure physics — numpy/scipy only, no DB, no I/O
planner/     SciPy optimization, fair baseline, scenario sweep
warehouse/   star-schema DDL, bulk loader, analytical SQL, indexes
api/         read-only FastAPI over the warehouse
scripts/     sweep entrypoint, metric and timing measurement, figures
data/        public route list with per-row provenance
tests/       210 tests
```

`optical/` imports nothing from `warehouse/` or `api/`, and is fully testable with nothing else
running.
