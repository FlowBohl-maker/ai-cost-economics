# Workflow Definitions (draft v2)

Status: v2, 27 Nov 2026. Repo copy with the numbers only; findings, review decisions and open questions are kept in the project doc. Token volumes are still assumptions until calibrated.

## How this doc fits the model

The model has two layers:
1. **Core: token price curve** - price per 1M tokens by band, token type, month and scenario.
2. **Workflow layer: token profiles** - each workflow is a YAML profile of assumed token volumes. Cost per task = profile x curve.

This doc defines the workflows. Each card becomes a YAML profile under `workflows/profiles/`.

## Conventions

- **Token types:** uncached input, cache read, cache write, output, reasoning. Reasoning is priced at the output rate.
- **Low / central / high** are ranges of token *volume* (how big the task is). They are separate from the two *price* views in the core (low price = cheapest model meeting the band, central price = tier median model).
- **Rules of thumb:** ~4 characters per token for English text; ~5 tokens per numeric table cell including separators; a system prompt is 1-2k tokens; tool definitions (e.g. an MCP toolset) are 2-10k tokens and are re-sent on every call.
- **Default architecture is tool-calling:** the model calls tools that return only the data it needs, rather than receiving whole datasets in the prompt. Where the alternative matters, it is shown as a variant.
- **Caching:** the shared prefix (system prompt + tool definitions) is identical across users, so it is assumed to be a cache read on every call. In multi-turn agents, the growing conversation history is cached: new content each turn is a cache write, the rest a cache read. A no-cache variant is shown where the effect is large.
- **Agent maths:** every call re-sends the whole context, so total input over a task is the *sum* of the context at each turn, not the final context size.
- **Runs per month** always states its unit (per user, per agent, per firm, per client). 21 working days a month.
- **Bands:** small, mid, frontier. The floor band is too thin to use for now.

## Summary (central volumes, central price view, Nov 2026)

| # | Workflow | Band | Effort | Tokens per task | Cost per task | Runs per month (unit) | Cost per month (unit) |
|---|---|---|---|---|---|---|---|
| W1 | Data Q&A | small | low | ~14k | ~$0.007 | 150 (user) | ~$1.10 |
| W2a | Screening / biggest movers, tool-calling | mid | medium | ~38k | ~$0.08 | 21 (user) | ~$1.60 |
| W2b | Same, data in prompt (variant) | mid | medium | ~500k | ~$1.04 | - | - |
| W3 | Earnings call summary | small | low | ~15k | ~$0.013 | 10 (analyst / agent) | ~$0.13 |
| W4 | Portfolio review agent, cached | frontier | high | ~525k | ~$1.04 | 21 (firm) | ~$22 |
| W4 | Same, no caching (variant) | frontier | high | ~525k | ~$2.85 | - | - |
| W5 | Comps table / research note draft | mid | medium | ~81k | ~$0.13 | 50 (agent) | ~$6.40 |
| W6 | Monitoring check, per company | small | none | ~2.6k | ~$0.0013 | 21,000 (client) | ~$27 |

Central prices used ($ per 1M tokens: input / output / cache read / cache write): small 0.50 / 2.75 / 0.32 / 0.50; mid 2.00 / 10.00 / 0.20 / 2.33; frontier 4.50 / 22.50 / 0.35 / 5.625.

---

## W1 - Data Q&A

**What:** An analyst or PM asks a short factual question. The model calls 1-2 data tools and answers in a short paragraph or small table.

**Runs:** 5-10 questions a day: ~150 per user per month (low 105, high 210).

**Inputs:** System prompt ~1.5k; tool definitions ~4k; question ~100; tool results ~2k. **Steps:** 2 calls central, 3 high. **Band / effort:** small, low.

| Token type | Low | Central | High |
|---|---|---|---|
| Uncached input | 1,500 | 2,500 | 6,000 |
| Cache read | 6,000 | 11,000 | 30,000 |
| Cache write | 0 | 0 | 10,000 |
| Output | 200 | 400 | 1,000 |
| Reasoning | 0 | 500 | 3,000 |

---

## W2 - Screening / biggest movers

**What:** Find the biggest movers in a 5,000-company x 20-field universe against 3-4 criteria and explain the shortlist.

**Runs:** One screening session a week with several screens, ~1 screen per working day: ~21 per user per month. One task = one screen.

### W2a - Tool-calling (default)

3 calls central (build query, refine, explain); the tool returns the top 50 rows x 20 fields (~5k tokens). Screening tool definitions ~6k. **Band / effort:** mid, medium.

| Token type | Low | Central | High |
|---|---|---|---|
| Uncached input | 8,000 | 16,000 | 40,000 |
| Cache read | 12,000 | 18,000 | 40,000 |
| Cache write | 0 | 0 | 10,000 |
| Output | 600 | 1,100 | 2,500 |
| Reasoning | 1,000 | 3,000 | 10,000 |

### W2b - Data in prompt (variant)

1 call with the whole universe in the prompt (~500k tokens central; low 1,500 companies, high 10,000). **Band / effort:** mid, medium.

| Token type | Low | Central | High |
|---|---|---|---|
| Uncached input | 150,000 | 500,000 | 1,000,000 |
| Cache read | 0 | 0 | 0 |
| Cache write | 0 | 0 | 0 |
| Output | 600 | 1,000 | 2,000 |
| Reasoning | 1,000 | 3,000 | 10,000 |

---

## W3 - Earnings call summary

**What:** Summarise one earnings call transcript (8-20k tokens) into key points, guidance changes and risks. 1 call.

**Runs:** ~10 per analyst or agent per month (low 5, high 40). **Band / effort:** small, low.

| Token type | Low | Central | High |
|---|---|---|---|
| Uncached input | 9,000 | 13,000 | 22,000 |
| Cache read | 0 | 0 | 0 |
| Cache write | 0 | 0 | 0 |
| Output | 600 | 1,200 | 3,000 |
| Reasoning | 0 | 1,000 | 5,000 |

---

## W4 - Portfolio review agent (mid-sized asset manager: 50 funds, 3,000 holdings)

**What:** Pre-market review across the firm: aggregated exposures and limit checks, flagged holdings, news, deep dives on the most important names, risk commentary. Works aggregate first, because the full holdings table (~150k tokens) cannot be re-sent every turn.

**Runs:** assumed daily per firm, ~21 per month (to be confirmed). **Band / effort:** frontier, high.

**Cases:** low = lighter aggregate review, 8 turns; central = aggregate first, 15 turns (~500k total input); high = fund-by-fund, 50 sub-reviews plus synthesis (~3.4M total input).

Cached (default):

| Token type | Low | Central | High |
|---|---|---|---|
| Uncached input | 2,000 | 5,000 | 20,000 |
| Cache read | 111,000 | 448,000 | 2,910,000 |
| Cache write | 19,000 | 45,000 | 470,000 |
| Output | 3,000 | 5,000 | 80,000 |
| Reasoning | 8,000 | 22,000 | 260,000 |

No-cache variant:

| Token type | Low | Central | High |
|---|---|---|---|
| Uncached input | 132,000 | 498,000 | 3,400,000 |
| Cache read | 0 | 0 | 0 |
| Cache write | 0 | 0 | 0 |
| Output | 3,000 | 5,000 | 80,000 |
| Reasoning | 8,000 | 22,000 | 260,000 |

---

## W5 - Comps table / research note draft

**What:** Comps table for a target and 8 peers, filing and transcript excerpts, a 1-2 page note. ~6 turns central.

**Runs:** ~50 per agent per month (a human analyst does ~8). **Band / effort:** mid, medium.

| Token type | Low | Central | High |
|---|---|---|---|
| Uncached input | 2,000 | 3,000 | 10,000 |
| Cache read | 20,000 | 55,000 | 250,000 |
| Cache write | 8,000 | 16,000 | 50,000 |
| Output | 1,500 | 3,300 | 8,000 |
| Reasoning | 1,000 | 4,000 | 15,000 |

---

## W6 - Daily monitoring / alerts batch

**What:** Each morning, check each company in a client's coverage list for material overnight news or filings. One task = one company check. 1 call, usually no alert.

**Runs:** 1,000 companies x 21 days = ~21,000 per client per month. **Band / effort:** small, none.

| Token type | Low | Central | High |
|---|---|---|---|
| Uncached input | 1,000 | 1,500 | 4,000 |
| Cache read | 1,000 | 1,000 | 2,000 |
| Cache write | 0 | 0 | 0 |
| Output | 30 | 80 | 300 |
| Reasoning | 0 | 0 | 500 |
