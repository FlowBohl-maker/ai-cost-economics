"""Token price curve v5: band-specific decline rates for the cheapest-model view.

  uv run python scripts/build_curve_v5.py      # run after build_curve_v4.py; v4's files are read, never written

v4 rolls every workflow band's cheapest model forward at one rate (the ECI >= 160 band's, ÷1.29 a year). v5 tests
that with history and, where the bands differ, gives each band its own rate.

1. Measurement. For each workflow band with a median tier (small, mid, frontier in config/capability_bands.yaml),
   the band's gap below the best priced model today defines a relative capability level. For an anchor month m and a
   horizon k (12 or 24 months): L = best ECI at m-k minus the gap; the decline is the cheapest blended price among
   models with ECI >= L at m, divided by the same at m-k. Same panel as v4 (v3's reference-provider rule, hedonic
   outliers removed). Each anchor month in the last 12 months gives one estimate; estimates whose start month had
   fewer than 3 qualifying models are reported but not used (v3's MIN_MODELS).
2. Decision. The rates "differ meaningfully" if one band's central rate lies outside another band's range.
3. If they do, capability_v5.csv: thresholds in the small, mid and frontier bands are projected at their band's
   measured rate (base = median of the 12-month estimates, fast = the fastest estimate, slow = no change, as in v4).
   No threshold in those bands projects below a floor: today's ECI >= 139 price, moved by a scenario parameter
   (FLOOR_FACTORS: base flat, fast at the small band's measured base rate, slow flat). A path that would go lower is
   held at the floor, keeping its own model's price structure (`floored`). The lookup stays monotone in ECI: no
   threshold costs more than a higher one. History and month 0 are v4's, and so is the floor band (ECI 120-139)
   except where the fast floor makes a higher threshold cheaper (ECI 135-139). curve_v5.csv and tier_history_v5.csv are copies of
   v4's (the median tiers and eci>=N tiers are unchanged), so the cost model can load v5 as one set.

Outputs: data/curves/capability_v5.csv, curve_v5.csv, tier_history_v5.csv, curve_v5.json,
         reports/curve_v5_band_rates.csv, curve_v5_results.json, curve_v5_band_rates.png
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import build_curve as bc  # noqa: E402
import build_curve_v4 as v4  # noqa: E402
from workflows.bands import load_bands  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT, REP = ROOT / "data" / "curves", ROOT / "reports"
TYPES = v4.TYPES
HORIZONS = (12, 24)
WINDOW = 12            # anchor months used for the range: the last 12
RATE_HORIZON = 12      # v5's rates come from the 12-month comparisons (24-month ones are a cross-check)
LEVEL_SHIFT = 2.0      # sensitivity: band level +/- this many ECI points (the config's edge_warning_points)
SMOOTH = 3             # sensitivity: each endpoint price = median of the cheapest price over 3 months


def floor_factors(rates: dict) -> dict:
    """The floor's annual factor per scenario: flat in base and slow; in fast it falls at the small band's measured
    base rate (the band whose history the floor comes from)."""
    return {"base": 1.0, "fast": rates["small"]["base"], "slow": 1.0}


def cheapest(p: pd.DataFrame, month: pd.Timestamp, level: float, smooth: int = 1):
    """Cheapest model with ECI >= level in `month`; with smooth > 1, the price is the median over that many months."""
    q = p[(p.month == month) & (p.eci >= level)]
    if q.empty:
        return None
    r = q.loc[q.blended.idxmin()]
    price = r.blended
    if smooth > 1:
        ms = [month - pd.DateOffset(months=i) for i in range(smooth)]
        w = p[p.month.isin(ms) & (p.eci >= level)]
        price = float(w.groupby("month").blended.min().median())
    return {"model": r.canonical_id, "eci": float(r.eci), "price": float(price), "n": int(q.canonical_id.nunique())}


def measure(p: pd.DataFrame, gaps: dict, shift: float = 0.0, smooth: int = 1) -> pd.DataFrame:
    best = p.groupby("month").eci.max()
    rows = []
    for m in best.index:
        for k in HORIZONS:
            m0 = m - pd.DateOffset(months=k)
            if m0 not in best.index:
                continue
            for band, gap in gaps.items():
                level = best[m0] - gap + shift
                a, z = cheapest(p, m0, level, smooth), cheapest(p, m, level, smooth)
                if a is None or z is None:
                    continue
                ratio = z["price"] / a["price"]
                rows.append({"anchor": m, "start": m0, "horizon_months": k, "band": band, "gap": gap, "level": level,
                             "start_model": a["model"], "start_eci": a["eci"], "start_price": a["price"], "n_start": a["n"],
                             "end_model": z["model"], "end_eci": z["eci"], "end_price": z["price"], "n_end": z["n"],
                             "ratio": ratio, "annual_factor": ratio ** (12 / k)})
    d = pd.DataFrame(rows)
    d["used"] = d.n_start >= bc.MIN_MODELS
    return d


def summarise(d: pd.DataFrame, last: pd.Timestamp, window: int = WINDOW) -> dict:
    out = {}
    for (band, k), g in d.groupby(["band", "horizon_months"]):
        w = g[g.anchor > last - pd.DateOffset(months=window)]
        u = w[w.used]
        t = g[g.anchor == last].iloc[0]
        s = {"today": {"level": round(float(t.level), 2), "start_model": t.start_model, "start_price": float(t.start_price),
                       "end_model": t.end_model, "end_price": float(t.end_price), "n_start": int(t.n_start),
                       "n_end": int(t.n_end), "annual_factor": float(t.annual_factor), "used": bool(t.used)},
             "n_anchors": int(len(w)), "n_anchors_used": int(len(u)),
             "n_models": int(len(set(u.start_model) | set(u.end_model))),
             "n_start_models_min": int(u.n_start.min()) if len(u) else 0}
        if len(u):
            s.update(central=float(u.annual_factor.median()), fast_end=float(u.annual_factor.min()),
                     slow_end=float(u.annual_factor.max()), all_anchors_central=float(w.annual_factor.median()))
        # thin: fewer than half the anchors usable, or the estimates rest on two or fewer distinct models
        s["thin"] = bool(len(u) < window / 2 or s["n_models"] <= 2)
        out.setdefault(band, {})[f"{k}m"] = s
    return out


def decide(summ: dict) -> dict:
    """Meaningfully different: some band's central rate lies outside another band's range (12-month estimates)."""
    key = f"{RATE_HORIZON}m"
    s = {b: v[key] for b, v in summ.items()}
    pairs = {}
    for a in s:
        for b in s:
            if a < b:
                out_ab = not (s[b]["fast_end"] <= s[a]["central"] <= s[b]["slow_end"])
                out_ba = not (s[a]["fast_end"] <= s[b]["central"] <= s[a]["slow_end"])
                pairs[f"{a} vs {b}"] = {"differ": out_ab or out_ba,
                                        "central_ratio": s[a]["central"] / s[b]["central"]}
    return {"rule": "a band's central 12-month rate outside another band's range", "pairs": pairs,
            "differ": any(v["differ"] for v in pairs.values())}


def capability_v5(cap4: pd.DataFrame, bands, rates: dict, floor_f: dict) -> pd.DataFrame:
    """v4's lookup, with thresholds in the small, mid and frontier bands projected at their band's own rate.

    Three steps per scenario and month:
    1. Own path, for thresholds at or above the small band's edge: today's price (v4's month 0) x the band's annual
       factor ^ (months / 12). Thresholds below keep v4's path.
    2. Floor, for the same thresholds: no path falls below today's price of the highest threshold below the small band
       (ECI >= 139), moved at floor_f[scenario] a year. A path that would is held there, keeping its own model's price
       structure (`floored`).
    3. Cheapest at or above, for every threshold: none is dearer than a higher one, since a model meeting the higher
       threshold meets it too. Where a higher threshold's (floored) path is cheaper, its row (model and prices) is
       taken (`from_higher_threshold`). This makes ECI 161-163, priced today by the frontier edge's model, follow that
       model's frontier path rather than the mid rate; and in fast, where the floor falls faster than v4's ECI >= 135
       band, ECI 135-139 follow the floor.
    History and month 0 stay v4's."""
    hist = cap4[cap4.scenario == "history"]
    fwd = cap4[cap4.scenario != "history"].copy()
    fwd["band"] = fwd.eci_min.map(lambda t: bands.containing(t).name)
    new = fwd.band.isin(rates)
    base0 = fwd[fwd.months_ahead == 0].set_index(["eci_min", "scenario"])
    for (thr, sc), g in fwd[new].groupby(["eci_min", "scenario"]):
        f = rates[g.band.iloc[0]][sc]
        k = g.months_ahead.to_numpy()
        for t in [*TYPES, "blended"]:
            fwd.loc[g.index, t] = base0.loc[(thr, sc), t] * f ** (k / 12)
        fwd.loc[g.index, "annual_factor"] = f
        fwd.loc[g.index, "rate_from"] = f"v5 {g.band.iloc[0]} band (measured)"
    fwd["blended_unfloored"] = fwd.blended
    fwd["from_higher_threshold"] = False
    fwd["floored"] = False
    lo = min(bands.get(b).min_eci for b in rates)
    floor0 = float(base0.loc[(lo - 1, "base"), "blended"])
    cols = ["model", "model_eci", *TYPES, "blended", "blended_unfloored", "annual_factor", "rate_from"]
    out = []
    for (sc, m), g in fwd.groupby(["scenario", "month"]):
        g = g.sort_values("eci_min").copy()
        up = g[g.eci_min >= lo]
        # 2. floor: today's price of the highest threshold below the small band, moved at the scenario's floor factor
        floor = floor0 * floor_f[sc] ** (int(g.months_ahead.iloc[0]) / 12)
        low = g.index.isin(up.index) & (g.blended < floor * (1 - 1e-12))
        scale = floor / g.loc[low, "blended"]
        for t in [*TYPES, "blended"]:
            g.loc[low, t] = g.loc[low, t] * scale
        g.loc[low, "floored"] = True
        # 3. cheapest at or above, over every threshold: take the row of a higher threshold where it is cheaper
        # (ties keep their own row)
        up = g
        b = up.blended.to_numpy()
        src = np.arange(len(b))
        for i in range(len(b)):
            j = i + int(np.argmin(b[i:]))
            if b[j] < b[i] * (1 - 1e-9):
                src[i] = j
        moved = src != np.arange(len(b))
        g.loc[up.index, [*cols, "floored"]] = up.iloc[src][[*cols, "floored"]].to_numpy()
        g.loc[up.index[moved], "from_higher_threshold"] = True
        out.append(g)
    fwd = pd.concat(out).drop(columns="band")
    cap = pd.concat([hist, fwd], ignore_index=True)
    for c in ("from_higher_threshold", "floored"):
        cap[c] = cap[c].astype("boolean").fillna(False).astype(bool)
    return cap.sort_values(["eci_min", "scenario", "month"]).reset_index(drop=True)


def chart(d: pd.DataFrame, cap4: pd.DataFrame, cap5: pd.DataFrame, edges: dict, last: pd.Timestamp, path):
    ink, ink2, grid = bc.INK, bc.INK2, bc.GRID
    color = {b: bc.PALETTE[i] for i, b in enumerate(edges)}
    width = {b: 4.5 - 1.25 * i for i, b in enumerate(edges)}  # lower bands drawn wider underneath, so overlaps stay visible
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax = axes[0]
    g12 = d[(d.horizon_months == 12) & (d.anchor > last - pd.DateOffset(months=24))]
    ax.axvspan(last - pd.DateOffset(months=WINDOW - 1) - pd.DateOffset(days=15), last + pd.DateOffset(days=15),
               color=grid, alpha=0.5, lw=0)
    for b in edges:
        s = g12[g12.band == b].sort_values("anchor")
        ax.plot(s.anchor, s.annual_factor, color=color[b], lw=width[b], solid_capstyle="round")
        ax.scatter(s[~s.used].anchor, s[~s.used].annual_factor, s=34, facecolor="white", edgecolor=color[b], lw=1.6, zorder=3)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "no change" if np.isclose(v, 1) else f"÷{1 / v:.3g}"))
    ax.set_title("Price change over 12 months at the level that defined the band 12 months earlier",
                 loc="left", fontsize=10.5, color=ink, pad=10)
    ax.set_ylabel("Price change per year (log)", color=ink2, fontsize=9)
    ax.set_xlabel("Anchor month (end of the 12 months); shaded: anchors behind v5's rates", color=ink2, fontsize=9)
    h = [Line2D([], [], color=color[b], lw=2.5, label=f"{b} (gap {last_gap:.0f} ECI points)")
         for b, last_gap in zip(edges, d.groupby("band").gap.first().reindex(list(edges)))]
    h += [Line2D([], [], color=ink2, lw=0, marker="o", markerfacecolor="white", label="start month had < 3 qualifying models (not used)")]
    ax.legend(handles=h, frameon=False, fontsize=8.5, labelcolor=ink2, loc="upper left", bbox_to_anchor=(0, -0.13), ncol=2)

    ax = axes[1]
    for b, e in edges.items():
        for cap, ls in ((cap4, (0, (3, 2))), (cap5, "-")):
            s = cap[(cap.eci_min == e) & (cap.scenario == "base")].sort_values("month")
            ax.plot(s.months_ahead, s.blended, color=color[b], ls=ls, lw=width[b] if ls == "-" else 1.6)
    fl = cap5[(cap5.eci_min == min(edges.values()) - 1) & (cap5.scenario == "base")].sort_values("month")
    ax.plot(fl.months_ahead, fl.blended, color=ink2, lw=1, ls=(0, (1, 2)))
    ax.annotate(f"floor: ECI ≥ {min(edges.values()) - 1:g} ({fl.model.iloc[0].split('/')[-1]})", (8, fl.blended.iloc[-1]),
                xytext=(0, -9), textcoords="offset points", ha="left", va="top", color=ink2, fontsize=8)
    start = cap5[(cap5.months_ahead == 0) & (cap5.scenario == "base") & cap5.eci_min.isin(edges.values())]
    for (price, model), g in start.groupby(["blended", "model"]):
        names = " and ".join(b for b, e in edges.items() if e in set(g.eci_min))
        ax.annotate(f"{names}: {model.split('/')[-1]}", (0, price), xytext=(6, 7), textcoords="offset points",
                    color=ink2, fontsize=8)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    ax.set_xlim(0, bc.HORIZON)
    ax.set_title("Cheapest model meeting each band edge, base scenario", loc="left", fontsize=10.5, color=ink, pad=10)
    ax.set_xlabel("Months ahead", color=ink2, fontsize=9)
    ax.set_ylabel("Blended (3:1) price, USD per 1M tokens (log)", color=ink2, fontsize=9)
    h = [Line2D([], [], color=ink2, lw=2, label="v5: band's own rate, floored"),
         Line2D([], [], color=ink2, lw=1.6, ls=(0, (3, 2)), label="v4: one rate (÷1.29 a year)")]
    ax.legend(handles=h, frameon=False, fontsize=8.5, labelcolor=ink2, loc="upper right")
    for a in axes:
        a.tick_params(colors=ink2, labelsize=8.5, length=0)
        a.grid(True, which="major", color=grid, lw=0.8)
        a.set_axisbelow(True)
        for s in a.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    v4.v3_setup()
    p = v4.panel_v3()
    last = p.month.max()
    top = float(p[p.month == last].eci.max())
    bands = load_bands()
    edges = {b.name: b.min_eci for b in bands.bands if b.median_tier}
    gaps = {b: top - e for b, e in edges.items()}

    d = measure(p, gaps)
    summ = summarise(d, last)
    sens = {"level_minus": summarise(measure(p, gaps, shift=-LEVEL_SHIFT), last),
            "level_plus": summarise(measure(p, gaps, shift=LEVEL_SHIFT), last),
            "smooth_3m": summarise(measure(p, gaps, smooth=SMOOTH), last),
            "window_24": summarise(d, last, window=24)}
    decision = decide(summ)
    hed = json.loads((REP / "curve_v3_results.json").read_text())["v3"]["hedonic_annual_factor"]
    rates = {b: {"base": s[f"{RATE_HORIZON}m"]["central"], "fast": s[f"{RATE_HORIZON}m"]["fast_end"], "slow": 1.0}
             for b, s in summ.items()}

    d.assign(anchor=d.anchor.dt.strftime("%Y-%m"), start=d.start.dt.strftime("%Y-%m")).to_csv(
        REP / "curve_v5_band_rates.csv", index=False)
    results = {"anchor_month": f"{last:%Y-%m}", "best_eci_today": top, "band_edges": edges, "gaps": gaps,
               "min_start_models": bc.MIN_MODELS, "window_anchor_months": WINDOW, "summary": summ,
               "sensitivity": sens, "decision": decision, "v4_cheapest_base_factor": None,
               "hedonic_annual_factor": hed}
    cap4 = pd.read_csv(OUT / "capability_v4.csv", parse_dates=["month"])
    results["v4_cheapest_base_factor"] = {b: float(cap4[(cap4.eci_min == e) & (cap4.scenario == "base")
                                                        & (cap4.months_ahead == 1)].annual_factor.iloc[0]) for b, e in edges.items()}

    if not decision["differ"]:
        results["v5"] = "not built: the band rates do not differ meaningfully; keep v4"
        (REP / "curve_v5_results.json").write_text(json.dumps(results, indent=1, default=str))
        print(json.dumps(decision, indent=1))
        return 0

    floor_f = floor_factors(rates)
    cap5 = capability_v5(cap4, bands, rates, floor_f)
    # checks: history, month 0 and the floor band are v4's (except floor-band thresholds a higher one undercuts);
    # the lookup is monotone in ECI every month
    key = ["eci_min", "scenario", "month"]
    m = cap4.merge(cap5, on=key, suffixes=("_4", "_5"))
    same = m[(m.scenario == "history") | (m.months_ahead_4 == 0)
             | ((m.eci_min < min(edges.values())) & ~m.from_higher_threshold)]
    assert len(m) == len(cap4) == len(cap5)
    assert np.allclose(same[[f"{t}_4" for t in TYPES]].to_numpy(), same[[f"{t}_5" for t in TYPES]].to_numpy())
    f = cap5[cap5.scenario != "history"].sort_values(["scenario", "month", "eci_min"])
    assert (f.groupby(["scenario", "month"]).blended.diff().fillna(0) >= -1e-12).all()

    fmt = lambda x: x.assign(month=x.month.dt.strftime("%Y-%m-%d"))
    fmt(cap5).to_csv(OUT / "capability_v5.csv", index=False)
    shutil.copyfile(OUT / "curve_v4.csv", OUT / "curve_v5.csv")
    shutil.copyfile(OUT / "tier_history_v4.csv", OUT / "tier_history_v5.csv")
    meta = {"version": "v5", "built_from": "curve_v4; only the capability lookup's forward rates change",
            "generated_from_month": f"{last:%Y-%m}", "units": "USD per 1M tokens",
            "band_rates": {b: {"eci_from": e, "scenario_annual_factors": rates[b]} for b, e in edges.items()},
            "floor": {"eci_min": min(edges.values()) - 1, "price_today": float(
                         cap4[(cap4.eci_min == min(edges.values()) - 1) & (cap4.months_ahead == 0)].blended.iloc[0]),
                      "scenario_annual_factors": floor_f,
                      "rule": "no threshold in the small, mid or frontier bands projects below the floor; where it "
                              "would, it is held there with its own model's price structure (floored = true)"},
            "floor_band": "thresholds below the small band keep v4's paths, except where a higher threshold is cheaper "
                          "(from_higher_threshold = true: ECI 135-139 in fast)",
            "monotone": "no threshold costs more than a higher one (cheapest at or above)",
            "unchanged": "curve_v5.csv and tier_history_v5.csv are copies of v4's",
            "report": "reports/curve_v5_band_rates.md"}
    (OUT / "curve_v5.json").write_text(json.dumps(meta, indent=1))
    ends = {}
    for b, e in edges.items():
        for sc in ("base", "fast", "slow"):
            s = cap5[(cap5.eci_min == e) & (cap5.scenario == sc)].set_index("months_ahead")
            s4 = cap4[(cap4.eci_min == e) & (cap4.scenario == sc)].set_index("months_ahead")
            fl = s[s.floored]
            ends.setdefault(b, {})[sc] = {
                "model": s.loc[0, "model"], **{f"m{k}": float(s.loc[k, "blended"]) for k in (0, 12, 24, 36)},
                **{f"m{k}_unfloored": float(s.loc[k, "blended_unfloored"]) for k in (12, 24, 36)},
                **{f"m{k}_v4": float(s4.loc[k, "blended"]) for k in (12, 24, 36)},
                "first_floored_month": int(fl.index.min()) if len(fl) else None}
    results["v5"] = {"rates": rates, "floor_factors": floor_f, "band_edge_paths": ends}
    (REP / "curve_v5_results.json").write_text(json.dumps(results, indent=1, default=str))
    chart(d, cap4, cap5, edges, last, REP / "curve_v5_band_rates.png")

    print(json.dumps({"summary": summ, "decision": decision, "rates": rates, "paths": ends}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
