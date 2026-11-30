# Curve v5: does each band's cheapest price fall at its own rate?

Built by `uv run python scripts/build_curve_v5.py`, after `build_curve_v4.py`. v5 reads v4's files and never writes
them. Numbers are in [`curve_v5_results.json`](curve_v5_results.json); every single estimate is in
[`curve_v5_band_rates.csv`](curve_v5_band_rates.csv).

**Question.** The forward view rolls the cheapest model for every workflow band forward at one rate: ÷1.29 a year,
taken from the ECI ≥ 160 band. Does history support one rate for small, mid and frontier?

**Answer: no.** Frontier-level capability got cheaper about **÷9 a year**, and small- and mid-level capability about
**÷2 a year**. Small and mid can't be told apart. All three are faster than v4's ÷1.29. The small and mid rates are
mostly the distance to a price floor: almost every one of their estimates ends at the same two cheap models. So v5
gives each band its own rate and stops every band at that floor.

**Effect on the forward view (cheapest view, base, month 36):** small and mid fall −31% (v4: −53%), all of it by
month 7. Frontier falls −93% (v4: −53%) and reaches the floor by month 15. See
[`workflows/v5/forward_view.md`](workflows/v5/forward_view.md).

![Band rates](curve_v5_band_rates.png)

## Method

- **Bands as gaps below the best model.** The band edges in `config/capability_bands.yaml` are absolute ECI values set
  against today's best priced model (ECI 169.21). As gaps, they are small 29.2, mid 15.2 and frontier 5.2 points below
  the best.
- **One estimate.** Take an anchor month *m* and a horizon *k* of 12 or 24 months. The level that defined the band
  *k* months earlier is L = (best ECI at *m − k*) − gap. The decline is the cheapest blended (3:1) price among models
  with ECI ≥ L at *m*, divided by the cheapest at *m − k*. Then annualise it.
- **Same price rules as v4.** v4's panel is used unchanged: the maker's own price first, otherwise v3's one
  reference provider per model, then OpenRouter, with hedonic outliers removed (`build_curve_v4.panel_v3`).
- **Range.** One estimate for each of the last 12 anchor months (Dec 2025 to Nov 2026). The central rate is their
  median, and the range is their minimum to maximum.
- **Thin data.** An estimate is used only if at least 3 models qualified at the start month (v3's `MIN_MODELS`). The
  others are still reported. A band and horizon is marked too thin when fewer than half its anchors are usable or
  its estimates rest on 2 or fewer models.

## Results

### Today's estimate (anchor Nov 2026)

These are the comparisons the question asks for: the level that defined each band 12 and 24 months ago.

| Band | Horizon | Level (ECI ≥) | Then: cheapest model, price (models qualifying) | Now: cheapest model, price | Per year |
|---|---|---|---|---|---|
| small | 12 months | 122.1 | gpt-oss-20b, $0.0875 (49) | gpt-oss-20b, $0.0875 | no change |
| small | 24 months | 106.1 | Llama 3.1 8B, $0.10 (15) | gpt-oss-20b, $0.0875 | ÷1.07 |
| mid | 12 months | 136.1 | gpt-5-nano, $0.1375 (27) | gpt-5-nano, $0.1375 | no change |
| mid | 24 months | 120.1 | GPT-4o mini, $0.2625 (7) | gpt-oss-20b, $0.0875 | ÷1.73 |
| frontier | 12 months | 146.1 | GPT-5, $3.44 (6) | Claude Haiku 5.5, $0.20 | ÷17.2 |
| frontier | 24 months | 130.1 | o1-mini, $5.25 (**2: too thin**) | gpt-oss-20b, $0.0875 | ÷7.7 |

Each row comes down to two models, so one anchor month on its own is too noisy to set a rate.

### Rate per band: 12 estimates each (anchors Dec 2025 to Nov 2026)

| Band | Horizon | Central, per year | Range, per year | Estimates used | Models behind them | Fewest qualifying at start |
|---|---|---|---|---|---|---|
| small | 12 months | **÷2.0** | no change to ÷3.0 | 12 of 12 | 4 | 15 |
| mid | 12 months | **÷2.0** | no change to ÷51 | 12 of 12 | 6 | 4 |
| frontier | 12 months | **÷9.1** | ÷2.9 to ÷18 | 8 of 12 | 10 | 3 |
| small | 24 months | ÷1.07 | ÷1.07 to ÷5.5 | 9 of 12 | 5 | 3 |
| mid | 24 months | ÷2.4 | ÷1.7 to ÷5.5 | 9 of 12 | 4 | 3 |
| frontier | 24 months | (÷1.7) | n/a | **2 of 12: too thin** | 2 | 4 |

"Models behind them" counts the distinct start and end models across the estimates used.

**Where the data is too thin:**
- **Frontier, 24 months.** Two years ago only 1 or 2 priced models were within 5 points of the best in most months.
  The two usable estimates both start from GPT-4o mini and end at the floor, so they show the floor rather than a
  rate.
- **Frontier, 12 months, 4 of 12 anchors.** These start from 1 or 2 qualifying models, for example o1 alone at
  $26.25 in Jan 2025, and would give ÷6.3 to ÷250 a year. They are not used.
- **Mid's fast end (÷51)** is one estimate: Mistral Large 2407 at $4.50 in Jan 2025, the cheapest model at that level
  that month among 4 qualifying.
- **Small and mid end at the floor.** Every small estimate ends at gpt-oss-20b ($0.0875). Every mid estimate ends at
  gpt-oss-20b or gpt-5-nano ($0.1375). What the small and mid rates measure is how far above the floor their level
  was a year earlier.
- **Before 2025**, fewer than about 20 priced models have an ECI score. That is why the 24-month comparisons are
  only a cross-check.

### Sensitivity (12-month central rate per year)

| Variant | small | mid | frontier |
|---|---|---|---|
| Main | ÷2.0 | ÷2.0 | ÷9.1 |
| Level 2 ECI points lower | ÷1.14 | ÷2.0 | ÷4.7 |
| Level 2 ECI points higher | ÷2.0 | ÷2.0 | ÷14 (6 of 12 used) |
| Each endpoint the median of 3 months | ÷2.0 | ÷2.0 | ÷8.5 |
| Last 24 anchors instead of 12 | ÷1.14 | ÷3.0 | ÷7.5 |

The frontier rate ranges from ÷4.7 to ÷14 across these variants. Small and mid stay between no change and ÷3. In
every variant frontier is the fastest, by a factor of at least 2.3.

### Decision

- **The rule.** The rates differ meaningfully if one band's central rate lies outside another band's range of 12
  estimates.
- **Frontier differs from small and from mid.** The small and mid central rate (÷2.0) is outside frontier's whole
  range (÷2.9 to ÷18). Frontier's central rate (÷9.1) is outside small's range.
- **Small and mid do not differ.** Their central rates are the same.
- **So v5 is built.** Small and mid keep separate entries, but they carry the same rate.

## Curve v5

Only the cheapest view changes: the capability lookup, `capability_v5.csv`. `curve_v5.csv` and
`tier_history_v5.csv` are copies of v4's. The median tiers and the `eci>=N` tiers used by tier profiles are
unchanged.

| Band (thresholds) | Base | Fast | Slow | v4 (all three scenarios' base) |
|---|---|---|---|---|
| floor (120–139) | v4 | v4 (135–139 follow the floor) | v4 | flat |
| small (140–153) | ÷2.0 | ÷3.0 | no change | ÷1.29 |
| mid (154–163) | ÷2.0 | ÷51 | no change | ÷1.29 |
| frontier (164 and up) | ÷9.1 | ÷18 | no change | ÷1.29 |
| **price floor** (from today's ECI ≥ 139 price, $0.1375) | flat | ÷2.0 (small's base rate) | flat | — |

**Rules for each scenario and month:**
1. **Own path** (thresholds from 140 up). Today's price (v4's month 0) × the band's annual factor ^ (months / 12).
   Thresholds below 140 keep their v4 path.
2. **Floor** (thresholds from 140 up). No path falls below the floor: today's ECI ≥ 139 price (gpt-5-nano, $0.1375
   blended) × the scenario's floor factor ^ (months / 12). The floor factor is a scenario parameter
   (`floor_factors` in the script, `floor` in `curve_v5.json`): flat in base and slow, and in fast it falls at the
   small band's measured base rate, ÷2.0 a year. A path that would go lower is held at the floor and keeps its own
   model's price structure (`floored = true`).
3. **Cheapest at or above** (every threshold). No threshold costs more than a higher one, because a model that meets
   the higher threshold also meets the lower one. Where a higher threshold is cheaper, its row is taken
   (`from_higher_threshold = true`). In fast, the floor (÷2.0) falls faster than v4's path for ECI 135–139
   (gpt-5-nano, ÷1.86), so those thresholds follow the floor. ECI 120–134 (gpt-oss-20b, $0.0875) stay below it
   for the whole 36 months.

**Checks** (in the script and in `tests/test_cost.py`):
- History, month 0 and the floor band are identical to v4, except ECI 135–139 in fast, which a higher threshold
  undercuts.
- The floor starts at today's ECI ≥ 139 price and moves at its scenario factor. Floored rows sit exactly on it.
- The lookup is monotone in ECI in every month and scenario.
- No threshold in the small, mid or frontier bands goes below the floor.
- In every scenario, fast ≤ base ≤ slow.
- The median view is never below the cheapest view.

**Band edges, base scenario, blended USD per 1M tokens:**

| Edge | Model today | Month 0 | Month 12 | Month 24 | Month 36 | Reaches floor | v4 month 36 | Unfloored month 36 |
|---|---|---|---|---|---|---|---|---|
| small (140) | Claude Haiku 5.5 | 0.20 | 0.1375 | 0.1375 | 0.1375 | month 7 | 0.094 | 0.025 |
| mid (154) | Claude Haiku 5.5 | 0.20 | 0.1375 | 0.1375 | 0.1375 | month 7 | 0.094 | 0.025 |
| frontier (164) | GPT-6.1 Terra | 2.00 | 0.22 | 0.1375 | 0.1375 | month 15 | 0.94 | 0.0027 |

In base, by month 15 the cheapest model meeting any band edge costs the same blended price.

**What this means.** Frontier-level capability from 24 months ago now sells at the floor: o1-mini's level, $5.25 in
Nov 2024, is now met by gpt-oss-20b at $0.0875. v5 assumes the same thing happens to today's frontier edge. In
the fast scenario, all three edges reach $0.0172 at month 36, because the floor itself falls ÷2.0 a year.

### The floor as a scenario parameter

Before this change the floor followed v4's ECI ≥ 139 path: flat in base and slow, ÷1.86 a year in fast (v3's
constant-capability rate). Now it is set per scenario: base flat, fast ÷2.0 (the small band's measured base rate),
slow flat. Base and slow are therefore unchanged, and so is the median view. Only the cheapest view in fast moves.
Once a band reaches the floor its price is the floor, so every workflow moves by the same percentage. In fast every
band is on the floor by month 15, so the move at months 24 and 36 is the floor's alone:
(1.86 / 2.0) ^ 2 − 1 = −13.4% and (1.86 / 2.0) ^ 3 − 1 = −19.4%.

Cheapest view, fast scenario, central volumes. *Token volumes: assumed volumes, v2, 27 Nov 2026.*

| Workflow | Band | Per task, month 24 | Per task, month 36 | Per month, month 24 | Per month, month 36 |
|---|---|---|---|---|---|
| W1-data-qa | small | $1.61e-04 → $1.39e-04 (−13.4%) | $8.64e-05 → $6.96e-05 (−19.4%) | $0.0241 → $0.0209 | $0.0130 → $0.0104 per user |
| W2a-screening-tool-calling | mid | $7.60e-04 → $6.58e-04 (−13.4%) | $4.09e-04 → $3.29e-04 (−19.4%) | $0.0160 → $0.0138 | $0.0086 → $0.0069 per user |
| W2b-screening-data-in-prompt | mid | $0.0103 → $0.0089 (−13.4%) | $0.0055 → $0.0045 (−19.4%) | $0.217 → $0.188 | $0.116 → $0.0938 per user |
| W3-earnings-call-summary | small | $4.76e-04 → $4.12e-04 (−13.4%) | $2.56e-04 → $2.06e-04 (−19.4%) | $0.0048 → $0.0041 | $0.0026 → $0.0021 per analyst or agent |
| W4-portfolio-review-cached | frontier | $0.0043 → $0.0038 (−13.4%) | $0.0023 → $0.0019 (−19.4%) | $0.0912 → $0.0789 | $0.0490 → $0.0395 per firm |
| W4-portfolio-review-no-cache | frontier | $0.0126 → $0.0109 (−13.4%) | $0.0068 → $0.0054 (−19.4%) | $0.264 → $0.228 | $0.142 → $0.114 per firm |
| W5-comps-research-note | mid | $0.0013 → $0.0011 (−13.4%) | $6.93e-04 → $5.59e-04 (−19.4%) | $0.0645 → $0.0559 | $0.0347 → $0.0279 per agent |
| W6-monitoring-check | small | $3.97e-05 → $3.44e-05 (−13.4%) | $2.13e-05 → $1.72e-05 (−19.4%) | $0.834 → $0.722 | $0.448 → $0.361 per client |

The largest move is W6's monthly cost at month 24: $0.11 less per client per month. In fast, the month-36 change
from today goes from −89% to −91% for small and mid, and from −98.9% to −99.1% for frontier.

## Forward view on v5

Rerun with `uv run python -m workflows.forward_view --version v5`. Results are in
[`workflows/v5/`](workflows/v5/forward_view.md). The v4 forward view in `reports/workflows/` has the same numbers;
only its text changed (the ratio table below replaced the large / widening flags in both).

| | v4 | v5 |
|---|---|---|
| Cheapest view, base, month 36 | −53% for every workflow | small and mid −31%, frontier −93% |
| Cheapest view, fast, month 36 | −84% for every workflow | small and mid −91%, frontier −99% |
| Median / cheapest ratio, month 36 vs month 0 (base) | 2.1× for every workflow | small and mid 1.45×, frontier 14.5× |
| Frontier ratio (W4 cached, W4 no-cache) | 4.8× → 10×, 4.5× → 9.6× | 4.8× → 69×, 4.5× → 65× |
| Largest monthly gap at month 36 | W4 no-cache, $53.56 per firm | W4 no-cache, $58.90 per firm |

- **Workflows no longer share one trend.** The cheapest view now differs by band. Within a band, every workflow
  still changes by the same percentage.
- **The ratio is not overpayment.** The forward view now reports the median / cheapest ratio at months 0, 12, 24
  and 36 instead of large / widening flags. The tier median buys better models over time, while the cheapest view
  holds today's capability fixed. Small and mid ratios stop growing at month 7, when their cheapest model reaches
  the floor. Frontier ratios grow until month 15.

## Judgement calls

1. **Band levels follow today's gaps.** The gaps are 29.2, 15.2 and 5.2 points below the best model, taken from the
   config edges against today's best (169.21). A ±2-point shift moves frontier between ÷4.7 and ÷14. It does not
   change the decision.
2. **12-month estimates set the rate, and 24-month ones are only a cross-check.** The 24-month frontier estimates
   are too thin. 24 months back also reaches the period when few models had ECI scores.
3. **The central rate is the median of 12 overlapping estimates. The range is their minimum to maximum, not a
   confidence interval.** The windows overlap, so they hold about two independent years of evidence. The range
   understates the uncertainty.
4. **Scenarios.**
   - Base is the central rate.
   - Fast is the fastest estimate. For mid that is a single estimate (÷51). It hardly matters, because the floor
     binds within 2 months either way.
   - The floor is its own scenario parameter: flat in base and slow, and ÷2.0 a year in fast. Fast uses the small
     band's base rate because the floor comes from small- and mid-level history: it is how fast the cheapest
     capability has been getting cheaper.
   - Slow is no change, v4's definition, even though frontier's slowest estimate is ÷2.9. That keeps slow comparable
     across versions and conservative for a cost model.
5. **The floor.** The floor starts at today's price of ECI ≥ 139 and moves at its scenario factor.
   - **Why.** Every small and mid estimate ends at gpt-oss-20b or gpt-5-nano. The history therefore shows prices
     falling to the floor, not through it.
   - **Without it,** frontier at ÷9.1 would reach $0.0027 by month 36, about 30× below the cheapest model priced
     today.
   - **Why ECI ≥ 139 and not ECI ≥ 120 ($0.0875).** Today nothing at ≥ 140 can be cheaper than the cheapest model at
     ≥ 139. Where the fast floor falls below gpt-5-nano's v4 path, ECI 135–139 follow it, so the lookup stays
     monotone.
6. **Floor first, then cheapest at or above.** In the other order, unfloored frontier paths, which can fall far
   below the floor, would replace Claude Haiku 5.5 at the small and mid edges with GPT-6.1 Terra after month 18. That
   would change their token mix but not their blended price.
7. **ECI 161–163 follow the frontier path.** They lie in the mid band, but today they are priced by the same model
   as the frontier edge (GPT-6.1 Terra). Under the "cheapest at or above" rule they take the frontier path.
8. **One rate for every token type**, as in v4.
9. **The frontier rate assumes the frontier keeps moving.** It was measured in a year in which the best ECI rose
   about 18 points (151.3 to 169.2). A fixed level gets cheaper because new, cheaper models pass it. If the frontier
   slows, so does this decline.

## Limitations and what this does not test

- **The median tiers' flat trend is still untested.** The forward view's second assumption is that the median tiers
  have no trend. v5 does not touch it. Against a flat median, the frontier gap now grows to 65–69×, so that
  assumption carries more weight in v5 than in v4. It is the next thing to test.
- **Each estimate is two models.** The cheapest model at a level is one model. A single launch or repricing, such as
  Claude Haiku 5.5 at $0.20, sets a whole estimate.
- **v4's lookup was not monotone in the forecast.** From month 18 in base, v4 put ECI ≥ 140 (Claude Haiku 5.5
  at ÷1.29 a year) below ECI ≥ 139 (gpt-5-nano, flat): $0.094 against $0.1375 at month 36. v5's floor removes this.
  v4 is left as it is.
- v3's and v4's limitations still apply: list prices only, no usage weighting, and the coverage of ECI scores.

## Files

| File | Content |
|---|---|
| [`scripts/build_curve_v5.py`](../scripts/build_curve_v5.py) | Measurement, decision, v5 build and checks. |
| [`curve_v5_band_rates.csv`](curve_v5_band_rates.csv) | Every estimate: anchor, horizon, band, level, start and end model and price, qualifying counts, `used`. |
| [`curve_v5_results.json`](curve_v5_results.json) | Summaries, sensitivities, decision, rates and band-edge paths (v4, v5, unfloored). |
| [`curve_v5_band_rates.png`](curve_v5_band_rates.png) | The chart above. |
| [`data/curves/capability_v5.csv`](../data/curves/capability_v5.csv) | v5 lookup: v4's columns plus `blended_unfloored`, `floored` and `from_higher_threshold`. |
| [`data/curves/curve_v5.json`](../data/curves/curve_v5.json) | Band rates per scenario and the rules. |
| `data/curves/curve_v5.csv`, `tier_history_v5.csv` | Copies of v4's, so the cost model loads v5 as one set (`PriceCurves.load(version="v5")`). |
| [`workflows/v5/`](workflows/v5/forward_view.md) | Forward view on v5. |
