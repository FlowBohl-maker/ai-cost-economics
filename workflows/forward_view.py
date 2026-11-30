"""Forward view of workflow costs: every profile, months 0-36, every curve_v4 scenario, both price views.

  uv run python -m workflows.forward_view                  # workflows/profiles -> reports/workflows/
  uv run python -m workflows.forward_view --out out/

Writes to <out> (default reports/workflows/):
  forward_view.csv          one row per profile, scenario, price view and month: cost per task and per month (central volumes)
  forward_summary.csv       months 0, 12, 24, 36 per profile, scenario and price view, with % change from month 0
  routing_gap.csv           median minus cheapest per profile, scenario and month, in $ and %
  forward_view_task.png     small multiples, cost per task
  forward_view_month.png    small multiples, cost per month (per runs_unit)
  routing_gap.png           median / cheapest ratio over time
  forward_view.md           method, tables, charts, limitations

Every output carries the profiles' volumes_label ("assumed volumes, v2, 27 Nov 2026"), and the profiles' runs_unit
is the unit of every monthly figure.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

from .cost import SCENARIOS, PriceCurves
from .profile import load_profiles
from .run_profiles import GRID, INK, INK2, cost_table

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = (0, 12, 24, 36)
VIEWS = ("median", "cheapest")
VIEW_NAME = {"median": "tier median model", "cheapest": "cheapest model meeting the band"}
COLOR = {"median": "#2a78d6", "cheapest": "#eb6834"}
# Routing-gap flag, on the base scenario: large = the median model costs at least LARGE_RATIO times the cheapest
# model at month 0; widening = that ratio is at least WIDEN times larger at month 36.
LARGE_RATIO = 5.0
WIDEN = 1.5


def build(profiles, curves: PriceCurves) -> pd.DataFrame:
    """Long table: one row per profile, scenario, price view and month 0-36."""
    months = pd.date_range(curves.anchor, curves.end, freq="MS")
    raw = cost_table(profiles, curves, months, SCENARIOS)
    df = raw[["profile", "band", "effort", "volumes_label", "runs_unit", "runs_per_month_central", "scenario", "price_view",
              "month", "months_ahead", "basis", "cost_per_task_central_volume"]].rename(
        columns={"cost_per_task_central_volume": "cost_per_task"})
    df["cost_per_month"] = df.cost_per_task * df.runs_per_month_central
    return df


def summary(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df.months_ahead.isin(CHECKPOINTS)]
    keys = ["profile", "scenario", "price_view"]
    out = d.pivot_table(index=keys, columns="months_ahead", values=["cost_per_task", "cost_per_month"]).sort_index(axis=1)
    out.columns = [f"{a}_m{b}" for a, b in out.columns]
    for m in CHECKPOINTS[1:]:
        out[f"change_pct_m{m}"] = (out[f"cost_per_task_m{m}"] / out["cost_per_task_m0"] - 1) * 100
    out = out.reset_index()
    meta = df.groupby("profile")[["band", "volumes_label", "runs_unit", "runs_per_month_central"]].first().reset_index()
    out = out.merge(meta, on="profile")
    order = {p: i for i, p in enumerate(dict.fromkeys(df.profile))}
    out["_o"] = out.profile.map(order)
    out["_s"] = out.scenario.map({s: i for i, s in enumerate(SCENARIOS)})
    out["_v"] = out.price_view.map({v: i for i, v in enumerate(VIEWS)})
    return out.sort_values(["_o", "_s", "_v"]).drop(columns=["_o", "_s", "_v"]).reset_index(drop=True)


def routing_gap(df: pd.DataFrame) -> pd.DataFrame:
    """Median minus cheapest, per profile, scenario and month. gap_pct is the median's premium over the cheapest model."""
    keys = ["profile", "scenario", "month", "months_ahead"]
    w = df.pivot_table(index=keys, columns="price_view", values=["cost_per_task", "cost_per_month"]).reset_index()
    w.columns = [a if not b else f"{a}_{b}" for a, b in w.columns]
    g = w[keys].copy()
    g["cost_per_task_median"] = w["cost_per_task_median"]
    g["cost_per_task_cheapest"] = w["cost_per_task_cheapest"]
    g["gap_per_task"] = g.cost_per_task_median - g.cost_per_task_cheapest
    g["gap_per_month"] = w["cost_per_month_median"] - w["cost_per_month_cheapest"]
    g["ratio"] = g.cost_per_task_median / g.cost_per_task_cheapest
    g["gap_pct"] = (g.ratio - 1) * 100
    meta = df.groupby("profile")[["band", "volumes_label", "runs_unit"]].first().reset_index()
    return g.merge(meta, on="profile").sort_values(["profile", "scenario", "months_ahead"]).reset_index(drop=True)


def flags(gap: pd.DataFrame) -> pd.DataFrame:
    b = gap[gap.scenario == "base"].set_index(["profile", "months_ahead"])
    rows = []
    for p in dict.fromkeys(gap.profile):
        a, z = b.loc[(p, 0)], b.loc[(p, 36)]
        rows.append({"profile": p, "ratio_m0": a.ratio, "ratio_m36": z.ratio, "ratio_growth": z.ratio / a.ratio,
                     "gap_task_m0": a.gap_per_task, "gap_task_m36": z.gap_per_task,
                     "gap_month_m0": a.gap_per_month, "gap_month_m36": z.gap_per_month, "runs_unit": a.runs_unit,
                     "large": a.ratio >= LARGE_RATIO, "widening": z.ratio / a.ratio >= WIDEN})
    f = pd.DataFrame(rows)
    f["flag"] = f.large & f.widening
    return f


# ---------------------------------------------------------------- charts

def _title(fig, text, label):
    fig.suptitle(f"{text}  |  Token volumes: {label}", x=0.01, ha="left", fontsize=11, color=INK, fontweight="bold")


def small_multiples(df: pd.DataFrame, value: str, ylabel: str, title: str, label: str, path: Path):
    names = list(dict.fromkeys(df.profile))
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2))
    d = df.assign(month=pd.to_datetime(df.month))
    unit = d.groupby("profile").runs_unit.first()
    for ax, name in zip(axes.flat, names):
        g = d[d.profile == name]
        for view in VIEWS:
            v = g[g.price_view == view]
            rng = v.groupby("month")[value].agg(["min", "max"])
            ax.fill_between(rng.index, rng["min"], rng["max"], color=COLOR[view], alpha=0.18, lw=0)
            b = v[v.scenario == "base"]
            ax.plot(b.month, b[value], color=COLOR[view], lw=2)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1, 3)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"${x:g}"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        t = name + (f"\nband {g.band.iloc[0]}, per {unit[name]}" if value == "cost_per_month" else f"\nband {g.band.iloc[0]}")
        ax.set_title(t, loc="left", fontsize=9, color=INK)
        ax.tick_params(colors=INK2, labelsize=8, length=0)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(ylabel, color=INK2, fontsize=8.5)
    handles = [Line2D([], [], color=COLOR[v], lw=2, label=f"{VIEW_NAME[v]}, base scenario") for v in VIEWS]
    handles += [plt.Rectangle((0, 0), 1, 1, color=INK2, alpha=0.2, label="range across base, fast and slow scenarios")]
    fig.legend(handles=handles, frameon=False, fontsize=9, labelcolor=INK2, loc="lower center", ncol=3)
    _title(fig, title, label)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def gap_chart(gap: pd.DataFrame, label: str, path: Path):
    names = list(dict.fromkeys(gap.profile))
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.2))
    d = gap.assign(month=pd.to_datetime(gap.month))
    sty = {"base": ("-", 2), "fast": ((0, (4, 2)), 1.4), "slow": ((0, (1, 2)), 1.4)}
    for ax, name in zip(axes.flat, names):
        for sc, s in d[d.profile == name].groupby("scenario"):
            ax.plot(s.month, s.ratio, color="#6250d6", ls=sty[sc][0], lw=sty[sc][1])
        ax.axhline(LARGE_RATIO, color=INK2, lw=0.8, ls=":")
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}x"))
        ax.set_title(name, loc="left", fontsize=9, color=INK)
        ax.tick_params(colors=INK2, labelsize=8, length=0)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ax.spines.values():
            s.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("tier median cost / cheapest-model cost", color=INK2, fontsize=8.5)
    handles = [Line2D([], [], color="#6250d6", ls=sty[sc][0], lw=2, label=f"{sc} scenario" + (" (hidden behind fast: same ratio)" if sc == "slow" else "")) for sc in SCENARIOS]
    handles += [Line2D([], [], color=INK2, lw=0.8, ls=":", label=f"{LARGE_RATIO:g}x (the 'large' threshold)")]
    fig.legend(handles=handles, frameon=False, fontsize=9, labelcolor=INK2, loc="lower center", ncol=4)
    _title(fig, "Routing gap: how many times dearer the tier median is than the cheapest model", label)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- markdown

def money(v: float) -> str:
    if pd.isna(v):
        return "-"
    a = abs(v)
    return f"${v:,.2f}" if a >= 10 else f"${v:,.3f}" if a >= 0.1 else f"${v:.4f}" if a >= 0.001 else f"${v:.2e}"


def pct(v: float) -> str:
    return "-" if pd.isna(v) else f"{v:+.0f}%"


def span(v: pd.Series) -> str:
    lo, hi = v.min(), v.max()
    return f"{lo:+.0f}%" if round(lo) == round(hi) else f"{lo:+.0f}% to {hi:+.0f}%"


def table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return "\n".join(out)


def summary_tables(sm: pd.DataFrame):
    task, month = [], []
    for r in sm.itertuples():
        view = "median" if r.price_view == "median" else "cheapest"
        task.append([r.profile, r.scenario, view] + [money(getattr(r, f"cost_per_task_m{m}")) for m in CHECKPOINTS]
                    + [pct(getattr(r, f"change_pct_m{m}")) for m in CHECKPOINTS[1:]])
        month.append([r.profile, f"per {r.runs_unit}", r.scenario, view]
                     + [money(getattr(r, f"cost_per_month_m{m}")) for m in CHECKPOINTS])
    t1 = table(["Workflow", "Scenario", "Price view", "Month 0", "Month 12", "Month 24", "Month 36", "Change at 12", "Change at 24", "Change at 36"], task)
    t2 = table(["Workflow", "Unit", "Scenario", "Price view", "Month 0", "Month 12", "Month 24", "Month 36"], month)
    return t1, t2


def write_md(path: Path, df, sm, gap, fl, curves, label):
    t1, t2 = summary_tables(sm)
    g = gap[gap.months_ahead.isin(CHECKPOINTS)]
    base = g[g.scenario == "base"]
    rows = []
    for name in dict.fromkeys(gap.profile):
        b = base[base.profile == name].set_index("months_ahead")
        f = fl[fl.profile == name].iloc[0]
        rows.append([name, "yes" if f.flag else "no"]
                    + [f"{money(b.loc[m, 'gap_per_task'])} ({b.loc[m, 'gap_pct']:,.0f}%)" for m in CHECKPOINTS]
                    + [f"{money(b.loc[0, 'gap_per_month'])} / {money(b.loc[36, 'gap_per_month'])} per {f.runs_unit}", f"{f.ratio_m0:.1f}x -> {f.ratio_m36:.1f}x"])
    gap_base = table(["Workflow", "Flag", "Gap per task, month 0", "Month 12", "Month 24", "Month 36", "Gap per month, month 0 / 36", "Median / cheapest, month 0 -> 36"], rows)
    rows = []
    for name in dict.fromkeys(gap.profile):
        for sc in ("fast", "slow"):
            s = gap[(gap.profile == name) & (gap.scenario == sc)].set_index("months_ahead")
            rows.append([name, sc] + [f"{money(s.loc[m, 'gap_per_task'])} ({s.loc[m, 'gap_pct']:,.0f}%)" for m in CHECKPOINTS])
    gap_other = table(["Workflow", "Scenario", "Gap per task, month 0", "Month 12", "Month 24", "Month 36"], rows)
    flagged = fl[fl.flag]
    unflagged = fl[~fl.flag]
    big = fl.sort_values("gap_month_m36", ascending=False).iloc[0]
    flag_names = ", ".join(flagged.profile) or "none"
    unflag_names = ", ".join(unflagged.profile) or "none"
    bandmap = df.groupby("profile").band.first()
    a0 = curves.anchor.strftime("%b %Y")
    a36 = curves.end.strftime("%b %Y")
    med_fall = sm[(sm.scenario == "base") & (sm.price_view == "median")].change_pct_m36.abs().max()
    cheap_base = sm[(sm.scenario == "base") & (sm.price_view == "cheapest")].change_pct_m36
    fast_med = sm[(sm.scenario == "fast") & (sm.price_view == "median")].change_pct_m36
    fast_cheap = sm[(sm.scenario == "fast") & (sm.price_view == "cheapest")].change_pct_m36
    slow_cheap = sm[(sm.scenario == "slow") & (sm.price_view == "cheapest")].change_pct_m36
    lastfl = fl.set_index("profile")
    band_ratio = "; ".join(f"{b} {lastfl.loc[list(bandmap[bandmap == b].index), 'ratio_m0'].min():.1f}x to {lastfl.loc[list(bandmap[bandmap == b].index), 'ratio_m0'].max():.1f}x" for b in ("small", "mid", "frontier"))
    material = "; ".join(f"{r.profile} ({money(r.gap_month_m36)} per {r.runs_unit})" for r in fl[fl.gap_month_m36 >= 10].itertuples()) or "none"
    prices = []
    for tier in ("small", "mid", "frontier"):
        r = curves.curve[(curves.curve.tier == tier) & (curves.curve.scenario == "base") & (curves.curve.months_ahead == 0)].iloc[0]
        prices.append([tier, f"${r.input:.2f}", f"${r.output:.2f}", f"${r.cache_read:.2f}", f"${r.cache_write:.3f}"])
    price_tbl = table(["Tier (median model)", "Input", "Output", "Cache read", "Cache write"], prices)
    text = f"""# Forward view of workflow costs

**Token volumes: {label}.** Every cost below is token volumes the doc [`workflow-definitions.md`](../../docs/workflow-definitions.md) assumes, priced with the curve_v4 price forecast. None of the volumes is measured. Treat the dollar levels as illustrative and the *shape* (how costs move, and the gap between price views) as the result.

Months {a0} (month 0, today's prices) to {a36} (month 36). Generated by `uv run python -m workflows.forward_view`.

## Method

- **Cost per task** = the profile's central token volumes (uncached input, cache read, cache write, output, reasoning) x the price per 1M tokens for that token type, month, scenario and price view. Reasoning is priced at the output rate.
- **Cost per month** = cost per task x central runs per month. The unit of a monthly figure is the profile's `runs_unit`, and the tables say which: per user, per analyst or agent, per firm, per agent or per client. Monthly figures are **not** comparable across workflows, because each is per a different unit.
- **Scenarios.** `base`, `fast` and `slow` are curve_v4's own forward scenarios. For the three median tiers, base and slow are flat (v3 finds no significant trend in a tier defined relative to the best model); fast falls at the tier's fast rate. For the cheapest-model view, base falls at the rate of the model that is cheapest today, slow does not move, and fast falls faster.
- **Price views.**
  - *Tier median:* the median model of the band's tier (small, mid or frontier), with every token type from the same model(s). This is the central price case.
  - *Cheapest:* the cheapest model whose Epoch ECI meets the band's lower edge, month by month. This is the low price case.
  - Central prices today (USD per 1M tokens):

{price_tbl}

- **Bands used:** {", ".join(f"{p}: {b}" for p, b in bandmap.items())}.
- **Routing gap** = tier-median cost minus cheapest-model cost for the same workflow and volumes: the money saved if every task could be sent to the cheapest model that meets the band. `gap %` is the median's premium over the cheapest model (median / cheapest - 1). The *flag* applies to the base scenario: **large** = the median costs at least {LARGE_RATIO:g}x the cheapest at month 0; **widening** = that ratio is at least {WIDEN:g}x larger at month 36. Both thresholds are judgement calls, not outputs of the model.

Data files: [`forward_view.csv`](forward_view.csv) (every month), [`forward_summary.csv`](forward_summary.csv), [`routing_gap.csv`](routing_gap.csv). All carry the `volumes_label` column.

## Findings

- **The tier-median view barely moves in base.** Base is flat for small, mid and frontier, so every workflow's median-view cost is unchanged over 36 months (largest base change {med_fall:.0f}%). Declines show up only in the fast scenario ({span(fast_med)} at month 36).
- **The cheapest-model view falls.** At month 36: base {span(cheap_base)}; fast {span(fast_cheap)}; slow {span(slow_cheap)}. The percentage is the same for every workflow, because the cheapest-model path for every band falls at one rate (see limitation 3), so differences between workflows are in levels, not in trends.
- **The routing gap widens for every workflow in base**, because one view is flat and the other falls: the median / cheapest ratio is {fl.ratio_growth.mean():.1f}x its month-0 value in all eight. So "widening" does not separate workflows; "large" does. Flagged (large and widening): {flag_names}. Not flagged: {unflag_names} (the median is under {LARGE_RATIO:g}x the cheapest at month 0, but the ratio still doubles, to about {fl[~fl.flag].ratio_m36.min():.0f}x).
- **Gap by band at month 0:** {band_ratio}. The mid band has the widest gap.
- **Material in dollars.** Per-task gaps are small in absolute terms for most workflows. At month 36 the base gap per month is at least $10 per unit for: {material}. The rest are below that.
- **Largest monthly gap at month 36:** {big.profile}, {money(big.gap_month_m36)} per {big.runs_unit} per month in base.

## Summary table

Cost per task at central volumes, months 0, 12, 24 and 36, with the change from month 0. *Token volumes: {label}.* The monthly cost changes by the same percentage, because runs per month are held constant.

{t1}

Cost per month, central volumes and central runs, in the unit shown. *Token volumes: {label}.*

{t2}

## Routing gap

Median minus cheapest, per task, with the premium in brackets. Base scenario, flagged where large and widening. *Token volumes: {label}.*

{gap_base}

Fast and slow scenarios:

{gap_other}

![Routing gap](routing_gap.png)

## Charts

Cost per task, both price views under the base scenario (lines) with the range across the base, fast and slow scenarios (shading). Log scale. *Token volumes: {label}.*

![Cost per task](forward_view_task.png)

Cost per month, in the unit shown on each panel title.

![Cost per month](forward_view_month.png)

## Limitations

1. **Assumed volumes.** Every token volume comes from an unreviewed draft ({label}). Levels, monthly totals and the ranking of workflows by cost all move with those assumptions. Percentage changes and the median / cheapest ratios depend mostly on the token mix and the price curve, not on the absolute volumes, so they are the more robust outputs.
2. **Few models per tier, so the median is lumpy.** A median tier is the average of one or two median models: small's is `moonshotai/kimi-k2-thinking` and `qwen/qwen-3-8-27b`; mid's and frontier's are three and four named models (Nov 2026, `median_models` in `tier_history_v4.csv`). A single repricing or a model entering or leaving the tier moves the whole tier. The flat base median is a modelling choice (no trend found), not a forecast that prices will not fall.
3. **The cheapest view is a lookup of one model, at one rate.** It is today's cheapest qualifying model, rolled forward at one rate. Every band uses the same rate here (the ECI >= 160 judgement in `reports/curve_v4.md`, a smooth fall of about 1.29x a year), which is why every workflow's cheapest-view change is identical and the widening of the gap is a property of the curve, not of a workflow. If a cheaper model arrives or that one is withdrawn, the path breaks. A band edge close to a model's ECI makes the price jump (see the edge warnings in `reports/curve_v4.md`).
4. **Small-tier cache price quirk.** One of the two small median models (Kimi K2 Thinking) lists no cache price at its reference provider, so its cache reads are priced at its input price. That makes the small tier's cache read $0.32 against $0.50 input (64%), where mid is $0.20 against $2.00 (10%) and frontier $0.35 against $4.50 (8%). Cache-heavy small-band workflows (W1, W6) therefore look less cache-discounted than they would on a model that lists a cache price. W3 has no cache tokens and is not affected.
5. **One rate for all token types.** The forward curve moves input, output, cache read and cache write at the same annual rate per tier. If caching gets cheaper faster than input, cache-heavy workflows (W4 cached, W5, W1) are overstated.
6. **No batch discounts.** Prices are standard on-demand list prices. Batch APIs (commonly about half price for work that can wait) would lower any workflow that can wait (W3 and W6 most plausibly); flex and priority tiers are not modelled either.
7. **Prices only.** No change in volumes over time (a model that is 10x cheaper tends to be used far more), no retries or failed runs, no agent-loop growth, no tool or infrastructure costs. The same band is assumed to suffice for 36 months, while task difficulty and the capability needed move.
8. **Routing is an upper bound.** The gap assumes the cheapest model meeting the band does the job as well as the tier median, and ignores the cost of building and evaluating a router. Meeting a band's ECI edge is a necessary rather than a sufficient test of quality for a given task.
"""
    path.write_text(text)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default=str(ROOT / "workflows" / "profiles"))
    ap.add_argument("--out", default=str(ROOT / "reports" / "workflows"))
    ap.add_argument("--curves", default=str(ROOT / "data" / "curves"))
    a = ap.parse_args(argv)
    curves = PriceCurves.load(a.curves)
    profiles = load_profiles(a.folder)
    if not profiles:
        raise SystemExit(f"no *.yaml profiles in {a.folder}")
    df = build(profiles, curves)
    labels = sorted(set(df.volumes_label.dropna()))
    if len(labels) != 1 or df.volumes_label.isna().any():
        raise SystemExit(f"every profile needs the same volumes_label; found {labels or 'none'}")
    label = labels[0]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sm, gap = summary(df), routing_gap(df)
    fl = flags(gap)
    df.to_csv(out / "forward_view.csv", index=False)
    sm.to_csv(out / "forward_summary.csv", index=False)
    gap.to_csv(out / "routing_gap.csv", index=False)
    small_multiples(df, "cost_per_task", "USD per task, central volumes (log)", "Cost per task, months 0-36", label, out / "forward_view_task.png")
    small_multiples(df, "cost_per_month", "USD per month, per runs unit (log)", "Cost per month, months 0-36", label, out / "forward_view_month.png")
    gap_chart(gap, label, out / "routing_gap.png")
    write_md(out / "forward_view.md", df, sm, gap, fl, curves, label)
    print(fl.round(3).to_string(index=False))
    print(f"wrote forward_view.{{csv,md}}, forward_summary.csv, routing_gap.csv and 3 charts to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
