# Finance capability check: do the band routing gaps hold on finance tasks?

*Source: Artificial Analysis (artificialanalysis.ai), free tier, fetched 2026-11-30. ECI: Epoch AI. Prices: this
project's curve v4 panel. Token volumes in the workflow table: assumed volumes, v2, 27 Nov 2026.*

Built by `uv run python scripts/finance_capability_check.py`. The raw Artificial Analysis (AA) response is kept in
the git-ignored `.cache/aa/` only. The free tier needs attribution and doesn't allow redistribution, so this
report, the tables in [`finance/`](finance/) and the chart carry derived values only, each marked with the source.

**Question.** The workflow bands are defined on Epoch's ECI, a general capability index. Does the mid-band routing
gap (tier median 20× the cheapest model) still hold when "meets the band" is judged on AA's finance and accounting
index instead?

**Answer: yes for mid, and it gets wider; frontier narrows; small can't be tested.**
- **Claude Haiku 5.5 still meets the mid band on finance.** It scores 43.6 against a mid edge of 33.9. It drops from
  13th to 15th of the 36 models scored on both indexes, still 9.7 points clear.
- **Mid.** Among models with an ECI, Haiku 5.5 is still the cheapest that meets the band, so the gap stays at
  **20×**. Counting models we price that Epoch hasn't scored yet, Inkling 2 Mini ($0.1155 blended, finance 35.3)
  meets the band too, and the gap widens to **35×**. Its margin is only 1.4 points.
- **Frontier.** GPT-6.1 Terra, the cheapest model at ECI ≥ 164, scores 49.0 on finance, below the frontier edge
  of 51.7. The cheapest model that meets the edge is Qwen4 Max ($2.14, no ECI yet), which puts the gap at **4.2×**
  instead of 4.5×. Among models with an ECI it is Grok 4.7 ($3.00, ECI 156.4), at **3.0×**.
- **Small.** Every model with both scores sits above the small edge (lowest ECI 140.2), so the small edge has no
  place on the finance scale.

![ECI vs finance index](finance/finance_vs_eci.png)

## Method

1. **Fetch, once.** `GET https://artificialanalysis.ai/api/v2/language/models/free` with the `x-api-key` header.
   The response has 4 pages of up to 200 rows, so pages 2–4 came from the same call with `?page=N`. That gives 772
   rows, 171 of which have a finance and accounting index, covering 93 base models. The data is saved to
   `.cache/aa/models_free_2026-11-30_p{1..4}.json`.
2. **Match.** AA lists one row per model and reasoning effort, such as "Claude Haiku 5.5 (Max)" and "(High)".
   - The effort suffix is dropped. The name is then matched to our model's Epoch name, or to the model part of its
     canonical id.
   - Three keys are tried in order:
     1. name tokens in order;
     2. words in any order, numbers in order, so "Claude 4.5 Haiku" matches "Claude Haiku 4.5" but GPT-4.5 never
        matches GPT-5.4;
     3. the same without release-stage words (preview, IT, instruct) and four-digit date codes, as in
        "Grok 4.20 0309".
   - AA's creator must map to the canonical id's vendor (Alibaba → `qwen`, Kimi → `moonshotai`, SpaceXAI →
     `x-ai`, …). A key must point to exactly one AA base model.
   - Result: 137 of our 163 priced ECI models match (115 by key 1, 5 by key 2, 17 by key 3). I checked every match
     that carries a finance score by hand.
3. **One score per model.** Each model gets the variant with the highest finance index, usually "Max", since ECI
   also reflects a model's best setting. As a sensitivity, every model is rescored with its "High" variant.
4. **Positions and band edges.** Among the 36 models with both an ECI and a finance score:
   - **Correlation.** The two indexes agree well: Pearson 0.93, Spearman 0.91.
   - **Mapping each edge.** Each band edge is mapped to the finance scale by rank. The finance edge is the score at
     which as many models qualify on finance as qualify on ECI. For example, 23 models have ECI ≥ 154, and the 23rd
     best finance score is 33.9.
   - **Fit check.** A linear fit of finance on ECI gives nearly the same mid and frontier edges: 33.5 and 50.5,
     against 33.9 and 51.7 by rank.
5. **Cheapest per band.**
   - **On ECI:** the capability lookup's month-0 model, which is the same in curve v4 and v5.
   - **On finance:** the cheapest finance-scored model we price whose score meets the band's finance edge. This
     includes 27 models that are priced and AA-scored but have no ECI yet.
   - **Price rule:** the month-0 base level used by the lookup, each token type the median of the model's last
     3 months under v4's reference-provider rules.
   - **Ties:** broken by the higher finance score.
6. **Routing gap** = median-tier price (curve v5 month 0, the same as v4) ÷ cheapest price. It is computed per band
   on blended prices, and per workflow on each model's full price set and the workflow's token mix.

## Results

### Band edges on the finance scale

| Band | ECI edge | Finance edge (rank) | Finance edge (linear fit) | Finance edge ("High" variants) | ECI models meeting the ECI edge |
|---|---|---|---|---|---|
| small | 140 | 7.1 | 9.6 | 7.8 | 36 of 36: **can't be placed** |
| mid | 154 | 33.9 | 33.5 | 29.3 | 23 |
| frontier | 164 | 51.7 | 50.5 | 50.1 | 8 |

**Models that change side of an edge on finance:**
- **Mid band, out:** Kimi K3 (ECI 158.6, finance 28.3; AA scores only its Low setting) and GPT-5.6 Luna (156.7,
  31.8).
- **Mid band, in:** GLM-5.3-Flash (153.8, 38.8) and Qwen 3.8 27B (152.6, 35.5).
- **Frontier band, out:** GPT-6.1 Terra (167.7, 49.0) and Claude Opus 5 (164.7, 49.7).
- **Frontier band, in:** Kimi K3.1 Pro (161.2, 53.3) and Grok 4.7 (156.4, 51.7).

### Claude Haiku 5.5 and the mid band

| AA variant | Finance index | Meets mid edge 33.9 (rank) / 29.3 ("High" edges)? |
|---|---|---|
| Max (used) | 43.6 | yes / yes |
| Xhigh | 41.1 | yes / yes |
| High | 37.8 | yes / yes |
| Medium | 34.9 | yes, by 1.0 / yes |
| Low | 28.5 | **no** / **no** |

Haiku 5.5 meets the mid band on finance at High effort or above. At Low it doesn't. A workflow that runs it at low
reasoning effort to save tokens would be below the band.

**Used in the cost model.** `config/capability_bands.yaml` records `cheapest_effort: high` for mid. The Medium
margin of 1.0 point is treated as within scoring noise. A mid profile labelled below high (W2a, W2b and W5 are
labelled medium) is priced with its high reasoning volume in the cheapest view. Its median / cheapest ratio at
month 0 drops from 20× to 10.5× (W2a), 18.7× (W2b) and 10.6× (W5). Small and frontier record none: the small edge
can't be placed, and no effort setting brings GPT-6.1 Terra up to the frontier edge.

### Cheapest model meeting each band, and the routing gap (month 0, blended USD per 1M tokens)

| Band | Median tier | Cheapest on ECI | Gap on ECI | Cheapest on finance (any priced model) | Gap on finance | Cheapest on finance, ECI models only | Gap |
|---|---|---|---|---|---|---|---|
| small | $1.0625 | Claude Haiku 5.5, $0.20 | 5.3× | Gemma 4 E4B, $0.04 (finance 14.3) | 26.6×, *edge can't be placed* | Claude Haiku 5.5, $0.20 | 5.3× |
| mid | $4.00 | Claude Haiku 5.5, $0.20 | **20×** | Inkling 2 Mini, $0.1155 (35.3) | **34.6×** | Claude Haiku 5.5, $0.20 | **20×** |
| frontier | $9.00 | GPT-6.1 Terra, $2.00 | **4.5×** | Qwen4 Max, $2.14 (54.1) | **4.2×** | Grok 4.7, $3.00 | **3.0×** |

The sensitivities agree:
- **Linear-fit edges:** the same picks as the rank edges.
- **"High" variants:** the same mid and frontier picks. For small the pick is Nemotron 3.5 Lightning, $0.105.

### Per workflow (month 0, central volumes, each model's full price set)

| Workflow | Band | Median / cheapest on ECI | Median / cheapest on finance | Cheapest on finance |
|---|---|---|---|---|
| W1-data-qa | small | 8.9× | 20.1× (edge can't be placed) | Gemma 4 E4B |
| W2a-screening-tool-calling | mid | 20.0× | 32.2× | Inkling 2 Mini |
| W2b-screening-data-in-prompt | mid | 20.0× | 30.5× | Inkling 2 Mini |
| W3-earnings-call-summary | small | 5.2× | 26.1× (edge can't be placed) | Gemma 4 E4B |
| W4-portfolio-review-cached | frontier | 4.8× | 4.4× | Qwen4 Max |
| W4-portfolio-review-no-cache | frontier | 4.5× | 3.5× | Qwen4 Max |
| W5-comps-research-note | mid | 19.6× | 32.6× | Inkling 2 Mini |
| W6-monitoring-check | small | 6.5× | 22.2× (edge can't be placed) | Gemma 4 E4B |

The mid workflows' gap widens less than the blended 35×. Inkling 2 Mini's cache reads cost 20% of its input
price, against 10% for Haiku 5.5, and it lists no cache-write discount. The frontier W4 gaps narrow, the no-cache variant most.

### Tier models with no AA match

| Tier | Members (Nov 2026) | Matched | With a finance score | No match at all |
|---|---|---|---|---|
| frontier | 8 | 8 | 8 | none |
| mid | 35 | 34 | 15 | GPT-5.2 Pro (AA lists GPT-5.2 and GPT-5.2 Codex, but no Pro) |
| small | 36 | 34 | 11 | Qwen 3.5 Plus, Qwen 3.6 Flash (neither listed by AA) |

**Matched but with no finance score.** AA's finance index covers mostly models released since mid-2026.
- **Mid (19):** Claude Fable 5, Opus 4.6, 4.7 and 4.8, Claude Sonnet 5, Gemini 3.1 Pro, 3.5 Flash, 3.6 Flash and
  3.7 Flash, Muse Spark 1.1 and 1.2, GPT-5.2, 5.4, 5.4 Pro, 5.5, 5.5 Pro and 5.6 Sol, Qwen 3.7 Max, Grok 4.5.
- **Small (23):** Claude Opus 4.5, Sonnet 4.6, DeepSeek V3.2, Gemini 3 Flash and 3 Pro, Kimi K2.5, K2.6,
  K2.7 Code and K2 Thinking, GPT-5.1, 5.4 Mini and 5.4 Nano, seven Qwen 3.5 to 3.7 models, Grok 4.20, GLM-4.7, GLM-5,
  GLM-5.1.

One of the mid tier's three median models, Claude Sonnet 5, has no finance score. The other two, Kimi K3.1 Pro
(53.3) and GPT-6 Sol (47.5), meet the mid edge on finance.

## Judgement calls

1. **Best variant per model.** ECI reflects a model's best setting, so each model uses its best AA variant.
   Finance scores vary with effort: Haiku 5.5 runs from 28.5 to 43.6. The "High" sensitivity moves no mid or
   frontier conclusion.
2. **Band edges mapped by rank.** "Meets the band" keeps the same number of models on both scales, so the test is
   about which models qualify, not how many. The linear fit gives the same picks.
3. **Models with no ECI count as finance candidates.** A finance score is enough to meet a finance edge. They are
   also the newest and often cheapest models (Inkling 2 Mini, Qwen4 Max), so excluding them would understate the
   finance routing gap. Both versions are reported.
4. **Our prices, not AA's.** Prices come from this project's panel so the gap compares like with like. AA lists
   some models differently: Inkling 2 Mini is $0.15 / $0.50 there, $0.1155 blended at our reference provider.

## Limitations

- **The finance index is thin and recent.** Only 36 of our 163 priced ECI models have a finance score, all with
  ECI above 140. Mid has 15 scored members out of 35, small 11 out of 36. The small band can't be tested at all.
- **Edges sit on one model's score.** The rank-mapped edge is always some model's score: Grok 4.7's for
  frontier and GPT-6 Luna's for mid. A point or two of AA scoring noise moves which model just qualifies. Inkling 2
  Mini clears mid by 1.4 points, and GPT-6.1 Terra misses frontier by 2.7.
- **Each pick is one model on one day.** The finance picks are new models with only a month or two of prices.
  Their prices and scores may change.
- **A finance index is not a workflow test.** AA's finance and accounting index is a benchmark aggregate. It says
  nothing about tool calling, long documents or the specific W1–W6 tasks, and meeting an edge doesn't mean a
  model does the job.
- **Month 0 only.** The forward view's rates are unchanged here. With the v5 floor, small and mid prices converge
  within months anyway, so a lower starting price mostly changes the gap's level, not its shape.
- **Names can drift.** Matching is by name. A model renamed between Epoch, our price sources and AA would show as
  unmatched, not mismatched; I checked every scored match by hand.

## Files

| File | Content |
|---|---|
| [`scripts/finance_capability_check.py`](../scripts/finance_capability_check.py) | Matching, edge mapping, cheapest per band, routing gaps, chart. Reads `.cache/aa/`; never fetches. |
| [`finance/finance_model_positions.csv`](finance/finance_model_positions.csv) | Derived: each tier member and finance-scored model we price, with ECI, the AA variant used, its finance score, ranks and band membership on both scales. |
| [`finance/finance_band_cheapest.csv`](finance/finance_band_cheapest.csv) | Derived: per band, finance edges, cheapest on ECI and on finance (with sensitivities), routing gaps. |
| [`finance/finance_routing_gap_workflows.csv`](finance/finance_routing_gap_workflows.csv) | Derived: per workflow, month-0 cost on the median tier and on each cheapest model. |
| [`finance/finance_results.json`](finance/finance_results.json) | Counts, correlation, edges, tier coverage and unmatched lists. |
| [`finance/finance_vs_eci.png`](finance/finance_vs_eci.png) | The chart above. |

Every table and the chart carry "Source: Artificial Analysis (artificialanalysis.ai)".
