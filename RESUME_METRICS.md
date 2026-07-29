# Resume metrics

**Generated output. Do not hand-edit.** Regenerate with `make metrics`.

Code version: `90aa60c`

Every value below came out of a query or a command that actually ran. Anything
that could not be measured says `MEASURE ME` rather than carrying a plausible
guess.

| Placeholder | Value | Source |
|---|---|---|
| `<<N>>` routes | 15 | `SELECT COUNT(*) FROM dim_route` (11 subsea, rest terrestrial/metro reference reaches) |
| `<<X%>>` capacity gain (best well-conditioned) | 50.0% | analytics.sql #4, headline row: Pacific Light Cable Network, G.654.E, NF 6.00 dB, 50.0 GHz / 32.0 GBd (12.29 -> 18.43 Tb/s) |
| `<<X%>>` capacity gain (mean, well-conditioned) | 4.9% | mean over 1,008 matched comparisons -- **this is the number to put on the resume** |
| `<<M>>` fact rows | 287,280 | `SELECT COUNT(*) FROM fact_channel_performance` |
| distinct simulation runs | 210 | `SELECT COUNT(*) FROM dim_run` |
| `<<D>>` conformed dimensions | 6 | dim_run, dim_route, dim_fiber, dim_amplifier, dim_modulation, dim_channel (+3 snowflaked geography tables: dim_landing_station, dim_region, dim_country) |
| `<<t>>ms` best-config lookup | 3.59 ms | EXPLAIN (ANALYZE, BUFFERS) planning+execution, median of 5, post-index, single route `Dunant` (pre-index: 13.30 ms; via materialized view: 0.010 ms) |
| `<<T>>` tests | 208 | `pytest --collect-only -q` |
| coverage of optical/ + planner/ | 97.2% | `pytest --cov=optical --cov=planner` |
| distinct channel definitions | 456 | `SELECT COUNT(*) FROM dim_channel` |

## Read this before using `<<M>>`

The bullet says "simulation runs". The fact-row count above is
`runs x routes x channels`, which is a larger and different thing than a run.
The two numbers in the table are both reported so the noun can match the number:

* **287,280** is the number of modelled *channel-configurations* (one row per run x route x channel -- the fact-table grain).
* **210** is the number of distinct *simulation runs* (one per scenario: fiber x noise figure x grid x optimizer).

Phrase the bullet to match whichever you use. "Modelled 287,280 channel-configurations across 210 simulation runs" is accurate for both.

## Read this before quoting the lookup time

The quoted figure is a **selective** lookup: the best configuration for one
named route, which is what the API serves and what "best-configuration lookup"
means. Indexes help it because the route filter is selective.

For contrast, the same aggregation over **all** routes at once measures
29.6 ms unindexed and 28.6 ms indexed -- essentially no gain. That is not a small-table artefact: the query
GROUPs over every row, so a sequential scan is already the optimal plan and no
index can improve it. Adding rows would scale both sides equally. Reported here
rather than omitted, because quoting only the flattering number would be the
dishonest choice.

## Capacity-gain distribution

Comparisons are matched on (route, fiber, noise figure, grid), so the only
difference between the two sides is the optimization strategy.

**Well-conditioned configurations** -- those where the uniform baseline lights
the entire band, so both sides are viable systems. **Quote these numbers.**

* comparisons: **1,008**
* mean gain **4.93%**
* median gain **0.00%**
* max gain **50.00%**
* min gain **0.00%**
* improved: **499** of 1,008
* for reference, the analytic closed form alone gains 3.72% on average -- the difference is what the per-channel search adds over per-channel formats alone

**Degenerate configurations** -- those where the uniform baseline cannot light
the whole band. Reported for completeness; **do not quote these as the gain.**

* comparisons: **42**
* mean gain 125.95%, max 850.00%

These are the long, noisy configurations where the uniform baseline collapses
to a fraction of a Tb/s because most channels go dark. A percentage gain over a
denominator near zero is arithmetically correct and substantively meaningless:
the 850% figure is a statement
about a tiny baseline, not about the optimizer. Excluded from the headline for
that reason.

Across **all** 1,050 comparisons including the degenerate ones: mean 9.77%, median 0.28%.

### Why the spread is wide

Capacity is a staircase in GSNR. The format ladder steps every 3 dB, while the
channel-to-channel GSNR spread across a loaded C band is about 1.3 dB. Where a
band sits entirely inside one rung there is genuinely nothing to win and the
honest gain is 0% -- which is why roughly half the comparisons show no
improvement. Where the band straddles a threshold, per-channel provisioning
recovers a real slice. The mean is the number to quote; the max only ever with
its configuration named alongside it.

## The two named routes

| Route | Distance | Spans | Fiber | Mean GSNR | Mean launch | Total Tb/s | Optimizer |
|---|---|---|---|---|---|---|---|
| New York - London | 5,600 km | 86 | G.654.E | 15.40 dB | -0.23 dBm | 32.77 | scipy |
| Los Angeles - Tokyo (Unity) | 9,620 km | 148 | G.654.E | 12.86 dB | -0.80 dBm | 24.70 | scipy |

