"""Does the mid-band routing gap hold on finance tasks? Epoch ECI vs Artificial Analysis' finance index.

  uv run python scripts/finance_capability_check.py

Reads the Artificial Analysis free-tier model list cached in .cache/aa/ (fetched once from
/api/v2/language/models/free; git-ignored, never committed: the free tier needs attribution and doesn't allow
redistribution). Writes derived tables and charts only, to reports/finance/, each marked
"Source: Artificial Analysis (artificialanalysis.ai)".

1. Match. AA lists one row per model and reasoning effort ("Claude Haiku 5.5 (Max)", "(High)", ...). The effort
   suffix is dropped and the name matched to our model map (Epoch name and canonical id) by name tokens, with the
   AA creator required to map to the canonical id's vendor. Per model, the variant with the highest finance index is
   used (AA's best setting, as ECI is); the "High" variant is a sensitivity.
2. Position. Among models with both an ECI and a finance index, each band edge (config/capability_bands.yaml) is
   mapped to the finance scale by rank: the finance edge is the score at which as many matched models qualify as
   qualify on ECI. A linear fit of finance on ECI is a sensitivity.
3. Cheapest per band on finance: the cheapest matched model (v4 price rules, month-0 base level as in the capability
   lookup) whose finance index meets the band's finance edge. Routing gap = the band's median tier (curve_v4/v5
   month 0) over that cheapest model, per band (blended) and per workflow (token mix).
"""

from __future__ import annotations

import glob
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import build_curve as bc  # noqa: E402
import build_curve_v4 as v4  # noqa: E402
from workflows.bands import load_bands  # noqa: E402
from workflows.cost import PRICE_OF, PriceCurves  # noqa: E402
from workflows.profile import load_profiles  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = sorted(glob.glob(str(ROOT / ".cache" / "aa" / "models_free_*_p*.json")))
OUT = ROOT / "reports" / "finance"
SOURCE = "Source: Artificial Analysis (artificialanalysis.ai)"
FIN = "artificial_analysis_finance_and_accounting_index"
TYPES = v4.TYPES
# AA creator name -> our canonical-id vendor prefix(es)
CREATORS = {"OpenAI": {"openai"}, "Anthropic": {"anthropic"}, "Google": {"google"}, "Meta": {"meta-llama"},
            "Alibaba": {"qwen"}, "Kimi": {"moonshotai"}, "DeepSeek": {"deepseek"}, "Mistral": {"mistralai"},
            "Z AI": {"z-ai"}, "SpaceXAI": {"x-ai"}, "xAI": {"x-ai"}, "MiniMax": {"minimax"},
            "Thinking Machines": {"thinkingmachines"}, "NVIDIA": {"nvidia"}, "IBM": {"ibm"}, "Cohere": {"cohere"},
            "Xiaomi": {"xiaomi"}, "StepFun": {"stepfun"}, "Baidu": {"baidu"}, "Tencent": {"tencent"},
            "Microsoft": {"microsoft"}, "Amazon": {"amazon"}, "ByteDance Seed": {"bytedance"}, "Liquid AI": {"liquid"},
            "Upstage": {"upstage"}, "InclusionAI": {"inclusionai"}, "LG AI Research": {"lgai"}}
EFFORT = re.compile(r"\s*\(([^)]*)\)\s*$")


def tokens(name: str) -> list[str]:
    """Lower-case word and number tokens; letters and digits are split ("Qwen3.8" -> qwen, 3, 8)."""
    name = re.sub(r"\((?:[A-Z][a-z]{2} \d{4}|\d{4})\)", " ", name)  # Epoch's "(Jul 2025)", AA's "(0902)" dates
    return re.findall(r"[a-z]+|\d+", name.lower())


STOP = {"preview", "it", "instruct", "latest", "v"}


def keys(name: str) -> tuple[str, str, str]:
    """Three keys, tried in order:
    1. tokens in order;
    2. words sorted, numbers kept in order ('Claude 4.5 Haiku' == 'Claude Haiku 4.5', but 'GPT-4.5' != 'GPT-5.4');
    3. as 2, without release-stage words (preview, it, instruct, latest) and 4-digit date codes ('Grok 4.20 0309')."""
    t = tokens(name)
    k2 = " ".join(sorted(x for x in t if x.isalpha())) + " | " + " ".join(x for x in t if x.isdigit())
    u = [x for x in t if x not in STOP and not (x.isdigit() and len(x) == 4)]
    k3 = " ".join(sorted(x for x in u if x.isalpha())) + " | " + " ".join(x for x in u if x.isdigit())
    return " ".join(t), k2, k3


def load_aa() -> pd.DataFrame:
    rows = []
    for f in RAW:
        rows += json.loads(Path(f).read_text())["data"]
    out = []
    for r in rows:
        m = EFFORT.search(r["name"])
        effort = m.group(1).split(",")[0].strip() if m else ""
        base = EFFORT.sub("", r["name"]).strip()
        out.append({"aa_id": r["id"], "aa_name": r["name"], "aa_base": base, "aa_effort": effort or "(none)",
                    "aa_creator": r["model_creator"]["name"], "aa_release": r.get("release_date"),
                    "finance": r["evaluations"].get(FIN), "aa_intelligence": r["evaluations"].get("artificial_analysis_intelligence_index"),
                    "aa_input": r["pricing"].get("price_1m_input_tokens"), "aa_output": r["pricing"].get("price_1m_output_tokens")})
    return pd.DataFrame(out)


def match(ours: pd.DataFrame, aa: pd.DataFrame) -> pd.DataFrame:
    """One AA base model per canonical id, or none. Names tried: Epoch name (if any), then the canonical id's model
    part. The AA creator must map to the canonical id's vendor, and a key must point to exactly one AA base model."""
    aa = aa.copy()
    aa["k1"], aa["k2"], aa["k3"] = zip(*aa.aa_base.map(keys))
    aa["vendors"] = aa.aa_creator.map(lambda c: CREATORS.get(c, {re.sub(r"[^a-z0-9]+", "-", c.lower())}))
    rows = []
    for r in ours.itertuples():
        vendor = r.canonical_id.split("/")[0]
        cand = aa[aa.vendors.map(lambda v: vendor in v)]
        hit, how = None, ""
        for name in [r.epoch_model, r.canonical_id.split("/")[1]]:
            if not isinstance(name, str):
                continue
            for k, col, label in zip(keys(name), ("k1", "k2", "k3"), ("name", "name, word order", "name, no stage or date")):
                c = cand[cand[col] == k]
                if c.aa_base.nunique() == 1:
                    hit, how = c, label
                    break
            if hit is not None:
                break
        if hit is None:
            rows.append({"canonical_id": r.canonical_id, "match": "none"})
            continue
        scored = hit[hit.finance.notna()]
        best = scored.loc[scored.finance.idxmax()] if len(scored) else hit.iloc[0]
        high = scored[scored.aa_effort.str.lower() == "high"]
        rows.append({"canonical_id": r.canonical_id, "match": how, "aa_base": best.aa_base, "aa_creator": best.aa_creator,
                     "aa_variants": int(len(hit)), "aa_variant_used": best.aa_name,
                     "finance": best.finance if len(scored) else np.nan,
                     "finance_high": float(high.finance.iloc[0]) if len(high) else (best.finance if len(scored) and len(hit) == 1 else np.nan),
                     "aa_input": best.aa_input, "aa_output": best.aa_output})
    return pd.DataFrame(rows)


def edge_by_rank(eci: pd.Series, fin: pd.Series, edge: float) -> tuple[float, int]:
    """Finance score at which as many matched models qualify as qualify on ECI at `edge`."""
    n = int((eci >= edge).sum())
    s = fin.sort_values(ascending=False).to_numpy()
    return (float(s[n - 1]) if n else float("inf")), n


def chart(m: pd.DataFrame, cand: pd.DataFrame, edges: dict, fin_edges: dict, cheap: pd.DataFrame, path: Path):
    ink, ink2, grid = bc.INK, bc.INK2, bc.GRID
    color = {b: bc.PALETTE[i] for i, b in enumerate(edges)}
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
    ax = axes[0]
    ax.scatter(m.eci, m.finance, s=26, color=bc.PALETTE[0], alpha=0.55, lw=0)
    for b, e in edges.items():
        ax.axvline(e, color=color[b], lw=1, ls=(0, (3, 2)))
        ax.axhline(fin_edges[b], color=color[b], lw=1, ls=(0, (3, 2)))
        ax.annotate(f"{b} edge", (e, ax.get_ylim()[0] if False else m.finance.min()), xytext=(3, 0),
                    textcoords="offset points", rotation=90, va="bottom", color=ink2, fontsize=7.5)
    for name in ("anthropic/claude-haiku-5-5", "openai/gpt-6-1-terra", "openai/gpt-6-luna", "x-ai/grok-4-7"):
        r = m[m.canonical_id == name]
        if len(r):
            ax.scatter(r.eci, r.finance, s=60, facecolor="none", edgecolor=ink, lw=1.4, zorder=3)
            ax.annotate(name.split("/")[1], (r.eci.iloc[0], r.finance.iloc[0]), xytext=(6, -3), textcoords="offset points",
                        color=ink, fontsize=8)
    ax.set_xlabel("Epoch ECI", color=ink2, fontsize=9)
    ax.set_ylabel("AA finance & accounting index (best variant)", color=ink2, fontsize=9)
    ax.set_title("Position on ECI vs on the finance index (matched models)", loc="left", fontsize=10.5, color=ink, pad=10)
    ax.text(0.01, 0.98, "dashed: band edges (vertical: ECI; horizontal: the same edge mapped\nto the finance index by rank)",
            transform=ax.transAxes, ha="left", va="top", color=ink2, fontsize=7.5)

    ax = axes[1]
    ax.scatter(m.finance, m.blended, s=26, color=bc.PALETTE[0], alpha=0.55, lw=0, label="has an ECI")
    nx = cand[cand.eci.isna()]
    ax.scatter(nx.finance, nx.blended, s=26, facecolor="none", edgecolor=bc.PALETTE[0], lw=1, label="no ECI yet")
    for b in edges:
        ax.axvline(fin_edges[b], color=color[b], lw=1, ls=(0, (3, 2)))
        c = cheap[(cheap.band == b)]
        size = 150 - 40 * list(edges).index(b)  # the same model can be cheapest for two bands: draw both rings
        for col, mk in (("eci_cheapest", "s"), ("fin_cheapest", "o")):
            mid = c[col].iloc[0]
            r = cand[cand.canonical_id == mid]
            if len(r):
                ax.scatter(r.finance, r.blended, s=size, marker=mk, facecolor="none", edgecolor=color[b], lw=1.8, zorder=3)
        ax.annotate(f"{b}: cheapest on finance\n{c.fin_cheapest.iloc[0].split('/')[1]}",
                    (fin_edges[b], cand.blended.max()), xytext=(3, -2), textcoords="offset points", va="top",
                    color=color[b], fontsize=7.5)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:g}"))
    ax.legend(frameon=False, fontsize=8, labelcolor=ink2, loc="lower right")
    ax.set_xlabel("AA finance & accounting index (best variant)", color=ink2, fontsize=9)
    ax.set_ylabel("Blended (3:1) price, USD per 1M tokens, Nov 2026 (log)", color=ink2, fontsize=9)
    ax.set_title("Price vs finance index; squares: cheapest on ECI, circles: cheapest on finance",
                 loc="left", fontsize=10.5, color=ink, pad=10)
    for a in axes:
        a.tick_params(colors=ink2, labelsize=8.5, length=0)
        a.grid(True, color=grid, lw=0.8)
        a.set_axisbelow(True)
        for s in a.spines.values():
            s.set_visible(False)
    fig.text(0.01, 0.005, f"{SOURCE}, free tier, fetched 2026-11-30. ECI: Epoch AI. Prices: this project's curve_v4 panel.",
             color=ink2, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cheapest(d: pd.DataFrame) -> tuple[pd.Series, list[str]]:
    """Cheapest by blended price; ties broken by the higher finance score. Returns the pick and every tied model."""
    d = d.sort_values(["blended", "finance"], ascending=[True, False])
    tied = d[np.isclose(d.blended, d.blended.iloc[0])].canonical_id.tolist()
    return d.iloc[0], tied


def main() -> int:
    if not RAW:
        raise SystemExit("no cached AA data in .cache/aa/ (fetch /api/v2/language/models/free once first)")
    OUT.mkdir(parents=True, exist_ok=True)
    aa = load_aa()
    v4.v3_setup()
    p = v4.panel_v3()  # models with an ECI: v3's reference-provider rule, hedonic outliers removed (as curve v4)
    last = p.month.max()
    # models without an ECI, same price rules: a finance score needs no ECI, so they can be finance candidates
    raw = bc.build_panel(ref_provider=True)
    nx = raw[raw.eci.isna()].merge(v4.cache_ratios(raw), on=["month", "canonical_id"], how="left")
    for t in v4.CACHE_TYPES:
        nx[f"{t}_listed"] = nx[f"{t}_listed"].fillna(False).astype(bool)
        nx[t] = nx.input * nx[f"{t}_ratio"].fillna(1.0)
    bands = load_bands()
    edges = {b.name: b.min_eci for b in bands.bands if b.median_tier}

    def priced(df, panel):
        """Month-0 base prices as the capability lookup sets them: each type the median of the model's last 3 months."""
        b = {mid: v4.model_base(panel, mid, last) for mid in df.canonical_id}
        for t in TYPES:
            df[t] = df.canonical_id.map(lambda x: b[x][t])
        df["blended"] = bc.INPUT_WEIGHT * df.input + (1 - bc.INPUT_WEIGHT) * df.output
        return df

    # our ECI models priced this month; tier = median-tier membership (small / mid / frontier)
    mem = v4.gap_members(p)
    mem = mem[mem.month == last][["canonical_id", "tier"]]
    names = pd.read_csv(ROOT / "data" / "models.csv")[["canonical_id", "epoch_model"]]
    ours = p[p.month == last][["canonical_id", "eci"]].merge(names, on="canonical_id", how="left").merge(mem, on="canonical_id", how="left")
    ours["band"] = ours.eci.map(lambda e: bands.containing(e).name)
    mt = priced(ours, p).merge(match(ours, aa), on="canonical_id", how="left")
    mt["matched"] = mt["match"] != "none"
    mt["scored"] = mt.finance.notna()
    m = mt[mt.scored].copy()
    # models without an ECI: kept only if they match a finance-scored AA model
    extra = nx[nx.month == last][["canonical_id"]].drop_duplicates()
    xm = match(extra.assign(epoch_model=np.nan), aa)
    xm = priced(xm[xm.finance.notna()].copy(), nx).assign(eci=np.nan, tier=np.nan, band=np.nan, matched=True, scored=True)
    cand = pd.concat([m, xm], ignore_index=True)

    # positions: rank on each scale among models with both scores (1 = best); edges mapped by rank, fit as a check
    m["eci_rank"] = m.eci.rank(ascending=False, method="min").astype(int)
    m["finance_rank"] = m.finance.rank(ascending=False, method="min").astype(int)
    fit = np.polyfit(m.eci, m.finance, 1)
    corr = {"pearson": float(np.corrcoef(m.eci, m.finance)[0, 1]), "spearman": float(m.eci.rank().corr(m.finance.rank()))}
    mh = m[m.finance_high.notna()]
    fin_edges, fin_edges_fit, fin_edges_high, n_q = {}, {}, {}, {}
    for b, e in edges.items():
        fin_edges[b], n_q[b] = edge_by_rank(m.eci, m.finance, e)
        fin_edges_fit[b] = float(np.polyval(fit, e))
        fin_edges_high[b] = edge_by_rank(mh.eci, mh.finance_high, e)[0]
        m[f"meets_{b}_eci"] = m.eci >= e
        m[f"meets_{b}_finance"] = m.finance >= fin_edges[b]

    # cheapest per band. On ECI: the capability lookup's month-0 model (curve v5 = v4 at month 0). On finance: the
    # cheapest finance-scored model we price (with or without an ECI) at or above the band's finance edge.
    curves = PriceCurves.load(version="v5")
    rows, prices = [], {}
    for b, e in edges.items():
        lk = curves.capability_prices(e, curves.anchor, "base")
        lk_model = lk["basis"].split(", ")[-1]
        lk_bl = bc.INPUT_WEIGHT * lk["input"] + (1 - bc.INPUT_WEIGHT) * lk["output"]
        fin_r, tied = cheapest(cand[cand.finance >= fin_edges[b]])
        fin_f, _ = cheapest(cand[cand.finance >= fin_edges_fit[b]])
        ch = cand[cand.finance_high.notna()]
        fin_h, _ = cheapest(ch[ch.finance_high >= fin_edges_high[b]])
        fin_e, _ = cheapest(m[m.finance >= fin_edges[b]])  # ECI models only
        med = curves.tier_prices(b, curves.anchor, "base")
        med_bl = bc.INPUT_WEIGHT * med["input"] + (1 - bc.INPUT_WEIGHT) * med["output"]
        prices[b] = {"median": med, "eci": lk, "fin": fin_r}
        fin_of = cand.set_index("canonical_id").finance
        rows.append({"band": b, "eci_edge": e, "finance_edge_rank": fin_edges[b], "finance_edge_fit": fin_edges_fit[b],
                     "finance_edge_high_variants": fin_edges_high[b], "n_eci_scored_meeting_eci_edge": n_q[b],
                     "median_tier_blended": med_bl,
                     "eci_cheapest": lk_model, "eci_cheapest_blended": lk_bl, "eci_cheapest_finance": fin_of.get(lk_model, np.nan),
                     "eci_cheapest_meets_finance_edge": bool(fin_of.get(lk_model, -1) >= fin_edges[b]),
                     "fin_cheapest": fin_r.canonical_id, "fin_cheapest_blended": fin_r.blended, "fin_cheapest_eci": fin_r.eci,
                     "fin_cheapest_finance": fin_r.finance, "fin_cheapest_ties": "; ".join(tied),
                     "fin_cheapest_eci_models_only": fin_e.canonical_id, "fin_cheapest_eci_models_only_blended": fin_e.blended,
                     "fin_cheapest_fit_edge": fin_f.canonical_id, "fin_cheapest_fit_edge_blended": fin_f.blended,
                     "fin_cheapest_high": fin_h.canonical_id, "fin_cheapest_high_blended": fin_h.blended,
                     "n_candidates_meeting_finance_edge": int((cand.finance >= fin_edges[b]).sum()),
                     "ratio_eci": med_bl / lk_bl, "ratio_finance": med_bl / fin_r.blended,
                     "ratio_finance_eci_models_only": med_bl / fin_e.blended,
                     "ratio_finance_fit_edge": med_bl / fin_f.blended, "ratio_finance_high": med_bl / fin_h.blended})
    cheap = pd.DataFrame(rows)

    # per workflow, month 0: median-tier cost / cheapest cost, on ECI and on finance (each model's full price set)
    wrows = []
    for pr in load_profiles(ROOT / "workflows" / "profiles"):
        if pr.band not in prices:
            continue
        cost = lambda px: sum(pr.tokens[t].central * float(px[PRICE_OF[t]]) for t in pr.tokens) / 1e6
        c_med, c_eci, c_fin = cost(prices[pr.band]["median"]), cost(prices[pr.band]["eci"]), cost(prices[pr.band]["fin"])
        wrows.append({"profile": pr.name, "band": pr.band, "cost_median": c_med, "cost_cheapest_eci": c_eci,
                      "cost_cheapest_finance": c_fin, "ratio_eci": c_med / c_eci, "ratio_finance": c_med / c_fin,
                      "cheapest_eci": cheap.set_index("band").eci_cheapest[pr.band],
                      "cheapest_finance": prices[pr.band]["fin"].canonical_id, "volumes_label": pr.volumes_label})
    wf = pd.DataFrame(wrows)

    # ---- derived tables (no raw AA rows: one finance score per matched model we price) and the chart
    cols = ["canonical_id", "tier", "band", "eci", "blended", "match", "aa_base", "aa_variant_used", "finance", "finance_high"]
    keep = (mt.tier.notna() | mt.canonical_id.isin(cheap.eci_cheapest) | mt.scored)
    tbl = pd.concat([mt[keep][cols], xm[cols]], ignore_index=True).merge(
        m[["canonical_id", "eci_rank", "finance_rank", *[c for c in m if c.startswith("meets_")]]], on="canonical_id", how="left")
    tbl = tbl.sort_values(["eci", "finance"], ascending=False, na_position="last")
    for d in (tbl, cheap, wf):
        d["source"] = SOURCE
    tbl.to_csv(OUT / "finance_model_positions.csv", index=False)
    cheap.to_csv(OUT / "finance_band_cheapest.csv", index=False)
    wf.to_csv(OUT / "finance_routing_gap_workflows.csv", index=False)
    chart(m, cand, edges, fin_edges, cheap, OUT / "finance_vs_eci.png")
    tiers = mt[mt.tier.notna()]
    res = {"source": SOURCE, "fetched": "2026-11-30", "aa_rows": int(len(aa)), "aa_rows_with_finance": int(aa.finance.notna().sum()),
           "aa_base_models_with_finance": int(aa[aa.finance.notna()].aa_base.nunique()),
           "our_eci_models_priced": int(len(ours)), "eci_models_matched": int(mt.matched.sum()), "eci_models_scored": int(mt.scored.sum()),
           "eci_scored_min_eci": float(m.eci.min()), "non_eci_candidates_scored": int(len(xm)),
           "match_methods": mt["match"].value_counts().to_dict(), "correlation": corr, "fit": [float(x) for x in fit],
           "finance_edges_rank": fin_edges, "finance_edges_fit": fin_edges_fit, "finance_edges_high": fin_edges_high,
           "tier_coverage": {t: {"members": int(len(g)), "matched": int(g.matched.sum()), "scored": int(g.scored.sum()),
                                 "unmatched": sorted(g[~g.matched].canonical_id),
                                 "matched_unscored": sorted(g[g.matched & ~g.scored].canonical_id)}
                             for t, g in tiers.groupby("tier")}}
    (OUT / "finance_results.json").write_text(json.dumps(res, indent=1, default=str))
    pd.set_option("display.width", 250)
    print(json.dumps(res, indent=1, default=str))
    print(cheap.T.to_string())
    print(wf.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
