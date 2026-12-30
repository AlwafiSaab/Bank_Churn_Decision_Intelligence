import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ==========================================
# PAGE CONFIG & HIGH-CONTRAST SKY-BLUE THEME
# ==========================================
st.set_page_config(
    page_title="Bank Churn DI",
    page_icon="🏦",
    layout="wide",
)

# High-contrast palette (no faint gray text anywhere)
SKY_PRIMARY = "#0284C7"   # Main brand / PuLP
INK_DARK    = "#0F172A"   # Crisp primary text (almost black)
INK_BODY    = "#1E293B"   # Strong readable body text
INK_SECOND  = "#334155"   # Secondary labels / captions
BAR_MUTED   = "#94A3B8"   # Neutral baseline bars ONLY (never text)
TEAL_SAFE   = "#0F766E"   # Safe / lowers risk
ROSE_RISK   = "#BE123C"   # Risk / loss

# Human-readable labels for SHAP features
FEATURE_LABELS = {
    "Age": "Customer Age",
    "NumOfProducts": "Number of Products",
    "IsActiveMember": "Active Member Status",
    "Gender": "Gender",
    "Geography_Germany": "Country: Germany",
    "Geography_France": "Country: France",
    "Geography_Spain": "Country: Spain",
    "Balance": "Account Balance",
    "BalanceSalaryRatio": "Balance-to-Salary Ratio",
    "IsZeroBalance": "Zero Balance Account",
    "EstimatedSalary": "Estimated Salary",
    "CreditScore": "Credit Score",
    "Tenure": "Years with Bank (Tenure)",
    "HasCrCard": "Has Credit Card",
}


def pretty_feature(name: str) -> str:
    return FEATURE_LABELS.get(str(name), str(name).replace("_", " "))


st.markdown(
    f"""
    <style>
      .block-container {{max-width: 1200px; padding-top: 3.5rem;}}
      [data-testid="stMetric"] {{border-top: 2px solid {SKY_PRIMARY}; padding-top: 10px;}}
      [data-testid="stMetricLabel"] p {{font-weight: 600; color: {INK_SECOND};}}
      [data-testid="stMetricValue"] {{font-weight: 700; color: {INK_DARK};}}
      [data-testid="stMetricDelta"] svg {{display: none;}}
      [data-testid="stCaptionContainer"] {{color: {INK_SECOND}; opacity: 1;}}
      .stTabs [data-baseweb="tab-list"] {{gap: 28px;}}
      .stTabs [data-baseweb="tab"] p {{font-weight: 600; font-size: 1rem;}}
      .takeaway {{border-left: 3px solid {SKY_PRIMARY}; padding: 4px 16px; margin: 18px 0; font-size: 1.05rem;}}
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# PATHS & HELPERS
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
AUDIT_LOG_PATH = BASE_DIR / "di_audit_log.jsonl"


def find_col(df: pd.DataFrame, keywords: list[str], exclude: tuple[str, ...] = ()) -> str | None:
    """Safely locate the first column containing all keywords."""
    for col in df.columns:
        low = col.lower()
        if all(k.lower() in low for k in keywords) and not any(x.lower() in low for x in exclude):
            return col
    return None


def style_fig(
    fig: go.Figure,
    title: str = "",
    x_title: str = "",
    y_title: str = "",
    height: int = 350,
    right_margin: int = 40,
) -> go.Figure:
    """Apply crisp high-contrast white + sky-blue styling to Plotly charts."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=INK_DARK)) if title else None,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color=INK_DARK, size=13),
        height=height,
        margin=dict(l=24, r=right_margin, t=54 if title else 28, b=34),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(color=INK_DARK, size=12),
        ),
    )
    fig.update_xaxes(
        title_text=x_title or None,
        title_font=dict(color=INK_DARK, size=13),
        tickfont=dict(color=INK_BODY, size=12),
        gridcolor="#E2E8F0",
        linecolor="#64748B",
        zerolinecolor="#64748B",
    )
    fig.update_yaxes(
        title_text=y_title or None,
        title_font=dict(color=INK_DARK, size=13),
        tickfont=dict(color=INK_BODY, size=12),
        gridcolor="#E2E8F0",
        linecolor="#64748B",
        zerolinecolor="#64748B",
    )
    return fig


def evaluate_scenario(
    df: pd.DataFrame,
    horizon: float,
    margin: float,
    lift_mult_1_2: float,
    lift_mult_3p: float,
    cost_mult: float,
    prob_mult: float = 1.0,
) -> pd.DataFrame:
    """Transparent unit-economics replay on the locked PuLP portfolio."""
    out = df.copy()
    is_3plus = out["NumOfProducts"] >= 3
    lift_mult = np.where(is_3plus, lift_mult_3p, lift_mult_1_2)

    out["sim_prob"] = np.clip(out["churn_prob"] * prob_mult, 0.0, 1.0)
    out["sim_lift"] = np.clip(out["retention_lift"] * lift_mult, 0.0, 1.0)
    out["sim_clv"] = np.maximum(0.0, out["annual_non_deposit_rev"] + (out["Balance"] * margin)) * horizon
    out["sim_cost"] = out["retention_cost"] * cost_mult
    out["sim_net"] = (out["sim_prob"] * out["sim_lift"] * out["sim_clv"]) - out["sim_cost"]
    return out


def log_audit_event(action: str, details: dict) -> None:
    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "action": action,
        **details,
    }
    with AUDIT_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


# ==========================================
# LOAD PRE-COMPUTED ARTIFACTS (NO TRAINING)
# ==========================================
@st.cache_data
def load_artifacts() -> dict:
    if not ARTIFACTS_DIR.exists():
        raise FileNotFoundError(
            f"Folder not found: {ARTIFACTS_DIR}. Unzip churn_di_artifacts.zip into artifacts/ next to app.py."
        )

    with (ARTIFACTS_DIR / "project_config.json").open("r", encoding="utf-8") as f:
        config = json.load(f)

    files = {
        "ml_comparison":   "ml_comparison.csv",
        "all_test":        "all_test_customers.csv",
        "universe":        "universe_customers.csv",
        "pulp_selected":   "pulp_selected.csv",
        "tier_summary":    "tier_summary.csv",
        "segment_summary": "segment_summary.csv",
        "benchmark":       "strategy_benchmark.csv",
        "pulp_seg_mix":    "pulp_segment_mix.csv",
        "mc_worlds":       "monte_carlo_worlds.csv",
        "risk_summary":    "risk_summary.csv",
        "stress":          "stress_scenarios.csv",
        "shap_global":     "shap_global_importance.csv",
        "shap_values":     "shap_universe_values.csv",
        "shap_top3":       "shap_universe_top3_reasons.csv",
    }

    loaded = {"config": config}
    for key, filename in files.items():
        path = ARTIFACTS_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing artifact file: {filename}")
        frame = pd.read_csv(path)
        if "CustomerId" in frame.columns:
            frame["CustomerId"] = frame["CustomerId"].astype(int)
        for flag in ("in_pulp", "in_legacy", "in_ml_only"):
            if flag in frame.columns:
                frame[flag] = frame[flag].astype(bool)
        loaded[key] = frame

    base_h = float(config["econ_config"]["horizon_years"])
    base_m = float(config["econ_config"]["deposit_net_margin"])
    for key in ("all_test", "universe", "pulp_selected"):
        item = loaded[key]
        if "annual_non_deposit_rev" not in item.columns:
            item["annual_non_deposit_rev"] = (item["clv"] / base_h) - (item["Balance"] * base_m)

    return loaded


try:
    data = load_artifacts()
except Exception as exc:
    st.error(f"Unable to load dashboard artifacts: {exc}")
    st.stop()

config          = data["config"]
econ_cfg        = config["econ_config"]
opt_cfg         = config["opt_config"]
sim_cfg         = config["sim_config"]
pulp_cfg_sum    = config["pulp_summary"]
be_cfg          = config["break_even_summary"]
validation_cfg  = config.get("validation_report", {})

ml_comp_df      = data["ml_comparison"]
all_test_df     = data["all_test"]
universe_df     = data["universe"]
pulp_df         = data["pulp_selected"]
tier_df         = data["tier_summary"]
bench_df        = data["benchmark"]
pulp_seg_mix_df = data["pulp_seg_mix"]
mc_df           = data["mc_worlds"]
risk_df         = data["risk_summary"]
stress_df       = data["stress"]
shap_global_df  = data["shap_global"]
shap_values_df  = data["shap_values"]
shap_top3_df    = data["shap_top3"]

BASE_HORIZON = float(econ_cfg["horizon_years"])
BASE_MARGIN  = float(econ_cfg["deposit_net_margin"])
BASE_BUDGET  = float(opt_cfg["total_budget"])

# Dynamic KPIs calculated straight from data
BASE_COUNT = len(pulp_df)
BASE_SPEND = float(pulp_df["retention_cost"].sum())
BASE_NET   = float(pulp_df["expected_net_value"].sum())
BASE_ROI   = (BASE_NET / BASE_SPEND * 100) if BASE_SPEND > 0 else 0.0
BASE_NEG   = int((pulp_df["expected_net_value"] < 0).sum())
RM_CAP     = int(opt_cfg.get("cap_tier3_rm", 0))
RM_USED    = int(pulp_df["action_tier"].eq("Tier 3: Dedicated RM").sum())
RM_UTIL    = RM_USED / RM_CAP if RM_CAP > 0 else None

# Session state for stress simulator
DEFAULTS = {
    "s_horizon": BASE_HORIZON,
    "s_margin":  round(BASE_MARGIN * 100, 2),
    "s_lift_3p": 1.00,
    "s_lift_12": 1.00,
    "s_cost":    1.00,
    "s_prob":    1.00,
}
for k, v in DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def reset_stress_sliders() -> None:
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


def money(v: float, signed: bool = False) -> str:
    sign = "-" if round(v) < 0 else ("+" if signed else "")
    return f"{sign}${abs(v):,.0f}"


# Set exact CSV headers here. None means auto-detect (the result is listed in Tab 4).
COLUMNS = {
    "bench_strategy": None, "bench_net": None, "bench_losses": None,
    "mc_pulp": None, "mc_legacy": None, "mc_ml": None,
}
RESOLVED: list[dict] = []


def pick_col(key, df, *keywords, exclude=()):
    name = COLUMNS[key]
    if name is not None and name not in df.columns:
        st.error(f"Column '{name}' set for '{key}' was not found.")
        st.stop()
    col = name or find_col(df, list(keywords), exclude=exclude)
    RESOLVED.append({"Used for": key, "Column": col or "Not found", "Source": "Set in code" if name else "Auto-detected"})
    return col


def show_chart(fig, **kwargs):
    st.plotly_chart(fig, config={"displayModeBar": False}, **kwargs)


# HEADER
head, action = st.columns([4, 1], vertical_alignment="bottom")
with head:
    st.title("Bank Churn Decision Intelligence")
    st.markdown("Decide which customers to save under a fixed budget, then test how safe that decision is.")
    st.caption(
        f"{len(all_test_df):,} customers evaluated. {len(universe_df):,} in the optimization universe. "
        f"{int(sim_cfg.get('n_sims', len(mc_df))):,} simulations."
    )
with action:
    st.download_button(
        "Export action list (CSV)", data=pulp_df.to_csv(index=False),
        file_name="pulp_selected_action_list.csv", mime="text/csv",
        key="dl_pulp_header", type="primary", width="stretch",
    )

tab_decision, tab_risk, tab_customers, tab_audit = st.tabs([
    "1. The Decision", "2. Is It Safe? (Risk)", "3. Who & Why? (Customers)", "4. Audit & Limits",
])


# TAB 1
with tab_decision:
    st.subheader("Who should we target, and how much value does it create?")
    k1, k2, k3, k4 = st.columns(4, gap="large")
    k1.metric("Expected Net Value", money(BASE_NET), f"Net Value / Spend: {BASE_ROI:.0f}%", delta_color="off")
    k2.metric("Customers to Contact", f"{BASE_COUNT:,}", f"{BASE_NEG} loss-making picks", delta_color="off")
    k3.metric("Budget Used", money(BASE_SPEND), f"{BASE_SPEND / BASE_BUDGET:.0%} of {money(BASE_BUDGET)} cap", delta_color="off")
    k4.metric(
        "Dedicated RM Capacity",
        f"{RM_USED:,} / {RM_CAP:,}" if RM_CAP else f"{RM_USED:,}",
        f"{RM_UTIL:.0%} of cap" if RM_UTIL is not None else "No cap configured",
        delta_color="off",
    )

    strat_col = pick_col("bench_strategy", bench_df, "strategy") or bench_df.columns[0]
    net_col = pick_col("bench_net", bench_df, "net") or find_col(bench_df, ["value"])
    neg_col = pick_col("bench_losses", bench_df, "neg") or find_col(bench_df, ["loss"])
    names = bench_df[strat_col].astype(str)
    is_pulp = names.str.lower().str.contains("pulp")

    if net_col and is_pulp.any():
        pulp_net_b = float(bench_df.loc[is_pulp, net_col].iloc[0])
        others = bench_df[~is_pulp]
        diffs = [f"<strong>{money(pulp_net_b - float(r[net_col]), signed=True)}</strong> vs {r[strat_col]}" for _, r in others.iterrows()]
        traps = [f"{int(r[neg_col])} in {r[strat_col]}" for _, r in others.iterrows() if neg_col and r[neg_col] > 0]
        note = f" Loss-making picks: {', '.join(traps)}, {BASE_NEG} in PuLP." if traps else ""
        st.markdown(f'<div class="takeaway">With the same budget, the PuLP plan changes net value by {" and ".join(diffs)}.{note}</div>', unsafe_allow_html=True)

    if net_col:
        fig_bench = go.Figure(go.Bar(
            y=names, x=bench_df[net_col], orientation="h",
            marker_color=[SKY_PRIMARY if p else BAR_MUTED for p in is_pulp],
            text=[money(v) for v in bench_df[net_col]], textposition="outside",
            textfont=dict(color=INK_DARK, size=14), cliponaxis=False,
        ))
        style_fig(fig_bench, "Expected net value by strategy (base case)", height=260, right_margin=90)
        fig_bench.update_yaxes(autorange="reversed", showgrid=False)
        fig_bench.update_xaxes(visible=False)
        show_chart(fig_bench, width="stretch")
        st.caption("Older strategies rank by churn risk alone. PuLP balances risk, customer value, cost and team capacity.")

    with st.expander("See Detailed Tables (Strategy Benchmark, Segment Mix & Model Calibration)"):
        st.markdown("**Strategy Comparison**")
        st.dataframe(bench_df, width="stretch", hide_index=True)
        c_mix, c_tier = st.columns(2)
        with c_mix:
            st.markdown("**PuLP Segment Mix**")
            st.dataframe(pulp_seg_mix_df, width="stretch", hide_index=True)
        with c_tier:
            st.markdown("**Action Tier Summary**")
            st.dataframe(tier_df, width="stretch", hide_index=True)
        st.markdown("**Model Calibration Check (Legacy vs Calibrated)**")
        st.dataframe(ml_comp_df, width="stretch", hide_index=True)


# ==========================================
# TAB 2 — RISK & BREAK-EVEN (IS IT SAFE?)
# ==========================================
with tab_risk:
    st.subheader("What if market conditions turn worse than expected?")
    skip = ("vs", "diff", "win", "beat", "spend", "roi", "loss")
    pulp_mc_col = pick_col("mc_pulp", mc_df, "pulp", exclude=skip + ("cost", "lift", "margin", "horizon"))
    legacy_mc_col = pick_col("mc_legacy", mc_df, "legacy", exclude=skip)
    ml_mc_col = pick_col("mc_ml", mc_df, "ml", exclude=skip)

    if pulp_mc_col:
        pulp_sims = mc_df[pulp_mc_col].to_numpy(dtype=float)
        p10, p50, p90 = np.percentile(pulp_sims, [10, 50, 90])
        loss_prob = float((pulp_sims < 0).mean() * 100)

        r1, r2, r3 = st.columns(3, gap="large")
        r1.metric("Downside (P10)", money(p10), "90% of scenarios beat this", delta_color="off")
        r2.metric("Typical (P50)", money(p50), "Middle scenario", delta_color="off")
        r3.metric("Upside (P90)", money(p90), "10% of scenarios beat this", delta_color="off")

        wins = [
            f"{label} in {(pulp_sims > mc_df[col].to_numpy(dtype=float)).mean():.2%}"
            for label, col in (("Legacy", legacy_mc_col), ("ML-Only", ml_mc_col)) if col
        ]
        win_txt = f" PuLP beats {' and '.join(wins)} of scenarios." if wins else ""
        st.markdown(f'<div class="takeaway">Chance of loss: <strong>{loss_prob:.1f}%</strong>.{win_txt}</div>', unsafe_allow_html=True)

        show_base = st.checkbox("Compare with Legacy & ML-Only", value=True)
        rows = [("PuLP (our plan)", pulp_mc_col, SKY_PRIMARY)]
        if show_base:
            rows += [(n, c, BAR_MUTED) for n, c in (("ML-Only", ml_mc_col), ("Legacy", legacy_mc_col)) if c]
        fig_mc = go.Figure()
        ends = [0.0]
        for name, col, color in rows:
            q10, q50, q90 = np.percentile(mc_df[col].to_numpy(dtype=float), [10, 50, 90])
            ends += [q10, q90]
            fig_mc.add_trace(go.Scatter(
                x=[q10, q50, q90], y=[name] * 3, mode="lines+markers+text",
                line=dict(color=color, width=6), marker=dict(color=color, size=[10, 18, 10]),
                text=[money(q10), money(q50), money(q90)],
                textposition=["middle left", "top center", "middle right"],
                textfont=dict(color=INK_DARK, size=13), cliponaxis=False, showlegend=False,
            ))
        pad = (max(ends) - min(ends)) * 0.15
        fig_mc.add_vline(x=0, line_dash="dash", line_color=ROSE_RISK)
        style_fig(fig_mc, "Net value range: P10, P50 (large dot), P90", x_title="Net value. Dashed line = break-even", height=120 + 75 * len(rows))
        fig_mc.update_xaxes(range=[min(ends) - pad, max(ends) + pad], tickprefix="$")
        fig_mc.update_yaxes(autorange="reversed", showgrid=False)
        show_chart(fig_mc, width="stretch")
    else:
        st.warning("Could not locate the PuLP column in monte_carlo_worlds.csv.")

    st.divider()
    st.subheader("Break-even points")
    b1, b2, b3 = st.columns(3, gap="large")
    b1.metric("Minimum retention success", f"{be_cfg['lift_breakeven_pct_of_base']}%", "Of the assumed lift", delta_color="off")
    b2.metric("Minimum customer stay", f"{be_cfg['horizon_breakeven_years']} yrs", f"Base: {BASE_HORIZON:.1f} yrs", delta_color="off")
    b3.metric("Minimum deposit margin (NIM)", f"{be_cfg['margin_breakeven_nim_pct']}%", f"Base: {BASE_MARGIN:.2%}", delta_color="off")

    st.divider()
    st.subheader("What-if simulator")
    st.markdown(
        "Sliders **replay the locked action list**. They do not rerun PuLP or change who is selected. "
        "A new budget or capacity needs a new optimization run and new artifacts."
    )
    st.caption(
        f"Base retention lift: {econ_cfg['lift_1_2_active']:.0%} (active, 1-2 products), "
        f"{econ_cfg['lift_1_2_inactive']:.0%} (inactive, 1-2 products), "
        f"{econ_cfg['lift_3plus_products']:.0%} (3+ products). A multiplier of 1.0x means no change."
    )

    s1, s2, s3 = st.columns(3)
    with s1:
        sim_horizon = st.slider("Customer Stay Horizon (years)", 0.5, 5.0, step=0.1, key="s_horizon")
    with s2:
        sim_margin_pct = st.slider("Deposit Margin / NIM (%)", 0.0, 3.0, step=0.05, key="s_margin")
    with s3:
        sim_lift_3p = st.slider("Retention-lift multiplier — 3+ products", 0.1, 1.5, step=0.05, key="s_lift_3p")

    with st.expander("More stress sliders (optional)"):
        a1, a2, a3 = st.columns(3)
        with a1:
            sim_lift_12 = st.slider("Retention-lift multiplier — 1-2 products", 0.2, 1.5, step=0.05, key="s_lift_12")
        with a2:
            sim_cost = st.slider("Retention Cost Multiplier", 0.5, 2.0, step=0.05, key="s_cost")
        with a3:
            sim_prob = st.slider("Churn Risk Multiplier", 0.5, 1.5, step=0.05, key="s_prob")

    stressed_df = evaluate_scenario(
        pulp_df,
        horizon=sim_horizon,
        margin=sim_margin_pct / 100.0,
        lift_mult_1_2=sim_lift_12,
        lift_mult_3p=sim_lift_3p,
        cost_mult=sim_cost,
        prob_mult=sim_prob,
    )
    s_net = float(stressed_df["sim_net"].sum())
    s_cost = float(stressed_df["sim_cost"].sum())
    s_roi = (s_net / s_cost * 100) if s_cost > 0 else 0.0
    s_flipped = int((stressed_df["sim_net"] < 0).sum())

    slider_names = {
        "s_horizon": "Stay horizon", "s_margin": "NIM", "s_lift_3p": "Lift 3+",
        "s_lift_12": "Lift 1-2", "s_cost": "Cost", "s_prob": "Churn risk",
    }
    changed = [
        f"{label} {st.session_state[k]:.2f} (base {DEFAULTS[k]:.2f})"
        for k, label in slider_names.items() if not np.isclose(st.session_state[k], DEFAULTS[k])
    ]
    if changed:
        st.warning("Changed from base: " + "; ".join(changed))

    diff = s_net - BASE_NET
    moved = abs(diff) >= 0.5
    lk1, lk2, lk3 = st.columns(3, gap="large")
    lk1.metric("Stressed Net Value", money(s_net), f"{money(diff, signed=True)} vs base" if moved else "No change vs base", delta_color="normal" if moved else "off")
    lk2.metric("Stressed Net Value / Spend", f"{s_roi:.0f}%", f"Spend: {money(s_cost)}", delta_color="off")
    lk3.metric("Customers Turned Loss", f"{s_flipped} / {BASE_COUNT}")

    bc1, bc2, _ = st.columns([1, 1.3, 3])
    bc1.button("Reset Sliders", on_click=reset_stress_sliders, width="stretch")
    if bc2.button("Save Snapshot to Audit Log", width="stretch"):
        log_audit_event(
            "stress_snapshot",
            {
                "horizon": sim_horizon,
                "nim_pct": sim_margin_pct,
                "lift_3p": sim_lift_3p,
                "lift_12": sim_lift_12,
                "cost_mult": sim_cost,
                "prob_mult": sim_prob,
                "net_value": round(s_net, 2),
                "flipped_loss": s_flipped,
            },
        )
        st.success("Snapshot saved to di_audit_log.jsonl")

    with st.expander("See Named Stress Scenarios & Risk Summary Tables"):
        st.markdown("**Named Stress Scenarios**")
        st.dataframe(stress_df, width="stretch", hide_index=True)
        st.markdown("**Monte Carlo Risk Summary**")
        st.dataframe(risk_df, width="stretch", hide_index=True)


# ==========================================
# TAB 3 — WHO & WHY? (CUSTOMERS & SHAP)
# ==========================================
with tab_customers:
    st.subheader("What makes customers leave, and why should we call a specific person?")

    g_plot = shap_global_df.head(6).copy().sort_values("mean_abs_shap", ascending=True)
    g_plot["label"] = g_plot["feature"].map(pretty_feature)

    fig_g = go.Figure(
        go.Bar(
            y=g_plot["label"],
            x=g_plot["mean_abs_shap"],
            orientation="h",
            marker_color=SKY_PRIMARY,
            text=[f"{v:.2f}" for v in g_plot["mean_abs_shap"]],
            textposition="outside",
            textfont=dict(color=INK_DARK, size=13),
            cliponaxis=False,
        )
    )
    show_chart(
        style_fig(
            fig_g,
            "Top 6 Factors Behind Churn Risk (Portfolio Overview)",
            x_title="Average Impact Strength (SHAP score)",
            height=300,
            right_margin=65,
        ),
        width="stretch",
    )
    top2 = " and ".join(pretty_feature(f) for f in shap_global_df.nlargest(2, "mean_abs_shap")["feature"])
    st.caption(f"Longer bar = stronger influence on the risk model. Strongest: {top2}.")

    st.divider()
    st.markdown("#### Inspect One Customer (RM Call Prep)")

    cf1, cf2 = st.columns(2)
    with cf1:
        scope_choice = st.selectbox(
            "Which group?",
            [f"PuLP Action List ({len(pulp_df)})", f"Full Comparison Group ({len(universe_df)})"],
        )
    scope_df = pulp_df.copy() if scope_choice.startswith("PuLP") else universe_df.copy()

    with cf2:
        seg_choice = st.selectbox("Products filter", ["All", "1-2 Products", "3+ Products"])
    if seg_choice == "1-2 Products":
        scope_df = scope_df[scope_df["NumOfProducts"] <= 2]
    elif seg_choice == "3+ Products":
        scope_df = scope_df[scope_df["NumOfProducts"] >= 3]

    if len(scope_df) == 0:
        st.info("No customers match this filter.")
    else:
        id_list = scope_df.sort_values("expected_net_value", ascending=False)["CustomerId"].tolist()
        selected_id = st.selectbox("Pick a Customer ID (sorted by highest expected net value)", options=id_list)

        cust_row = scope_df[scope_df["CustomerId"] == selected_id].iloc[0]
        top3_match = shap_top3_df[shap_top3_df["CustomerId"] == selected_id]
        shap_match = shap_values_df[shap_values_df["CustomerId"] == selected_id]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Churn Risk", f"{cust_row['churn_prob'] * 100:.1f}%")
        m2.metric("Customer Value (CLV)", f"${cust_row['clv']:,.0f}")
        m3.metric("Contact Cost", f"${cust_row['retention_cost']:,.0f}")
        m4.metric("Expected Net Value", f"${cust_row['expected_net_value']:,.0f}")

        prof_bits = [
            f"**Age:** {int(cust_row['Age'])}" if "Age" in cust_row else None,
            f"**Products:** {int(cust_row['NumOfProducts'])}",
            f"**Active:** {'Yes' if int(cust_row['IsActiveMember']) == 1 else 'No'}",
            f"**Balance:** ${cust_row['Balance']:,.0f}",
            f"**Selected by PuLP:** {'Yes' if bool(cust_row.get('in_pulp', False)) else 'No'}",
        ]
        st.markdown(" · ".join([p for p in prof_bits if p]))

        left_col, right_col = st.columns([1, 1.35])
        with left_col:
            st.markdown("**Top 3 Risk Drivers**")
            if not top3_match.empty:
                r = top3_match.iloc[0]
                for rank in (1, 2, 3):
                    fname = pretty_feature(r[f"top{rank}_feature"])
                    sval = float(r[f"top{rank}_shap"])
                    sdir = r[f"top{rank}_direction"]
                    up = sdir == "Increases Risk"
                    st.markdown(
                        f'**{rank}. {fname}**<br><span style="color:{ROSE_RISK if up else TEAL_SAFE}">'
                        f'{"Raises" if up else "Lowers"} risk ({sval:+.2f})</span>',
                        unsafe_allow_html=True,
                    )
            else:
                st.warning("No SHAP reasons matched this Customer ID.")

        with right_col:
            if not shap_match.empty:
                meta_cols = {"CustomerId", "base_log_odds"}
                feat_cols = [c for c in shap_values_df.columns if c not in meta_cols]
                s_vals = shap_match.iloc[0][feat_cols].astype(float)
                ind_df = pd.DataFrame(
                    {"label": [pretty_feature(c) for c in feat_cols], "shap": s_vals.to_numpy()}
                )
                ind_df["abs"] = ind_df["shap"].abs()
                ind_df = ind_df.sort_values("abs", ascending=False).head(6).sort_values("abs", ascending=True)
                bar_c = [ROSE_RISK if v > 0 else TEAL_SAFE for v in ind_df["shap"]]

                fig_ind = go.Figure(
                    go.Bar(
                        y=ind_df["label"],
                        x=ind_df["shap"],
                        orientation="h",
                        marker_color=bar_c,
                        text=[f"{v:+.2f}" for v in ind_df["shap"]],
                        textposition="outside",
                        textfont=dict(color=INK_DARK, size=12),
                        cliponaxis=False,
                    )
                )
                fig_ind.add_vline(x=0, line_color=INK_SECOND, line_width=1.5)
                show_chart(
                    style_fig(fig_ind, f"Customer {selected_id}: What Moves Their Risk?", x_title="Left = Lower Risk  |  Right = Higher Risk", height=290, right_margin=65),
                    width="stretch",
                )

    st.caption("Note: SHAP explains the risk score (log-odds space from XGBoost), not why PuLP ranked the customer by expected net value.")

    with st.expander(f"See Full Filtered Customer Table ({len(scope_df)} rows) & Download"):
        show_cols = [
            c for c in [
                "CustomerId", "Geography", "Age", "NumOfProducts", "IsActiveMember",
                "Balance", "churn_prob", "retention_cost", "clv", "expected_net_value", "in_pulp",
            ]
            if c in scope_df.columns
        ]
        merged_tbl = scope_df[show_cols].merge(
            shap_top3_df[["CustomerId", "top1_feature", "top2_feature", "top3_feature"]],
            on="CustomerId",
            how="left",
        ).sort_values("expected_net_value", ascending=False)
        st.dataframe(merged_tbl, width="stretch", hide_index=True)
        st.download_button(
            "Download Filtered Table (CSV)",
            data=merged_tbl.to_csv(index=False),
            file_name="filtered_rm_action_list.csv",
            mime="text/csv",
            key="dl_filtered_rm",
        )


# ==========================================
# TAB 4 — AUDIT & LIMITS
# ==========================================
with tab_audit:
    st.subheader("Can we trust the numbers, and what are the limits?")

    cfg_spend = float(pulp_cfg_sum.get("total_spend", BASE_SPEND))
    cfg_net   = float(pulp_cfg_sum.get("total_net_value", BASE_NET))
    universe_ids = set(universe_df["CustomerId"])
    shap_ids = set(shap_values_df["CustomerId"])
    top3_ids = set(shap_top3_df["CustomerId"])
    pulp_ids = set(pulp_df["CustomerId"])

    checks = [
        ("No duplicate IDs in PuLP list", len(pulp_df) == pulp_df["CustomerId"].nunique(), f"{len(pulp_df)} rows"),
        ("No duplicate IDs in Universe list", len(universe_df) == universe_df["CustomerId"].nunique(), f"{len(universe_df)} rows"),
        (
            "SHAP IDs match Universe IDs",
            len(shap_values_df) == len(universe_df) and shap_ids == universe_ids,
            f"{len(shap_ids & universe_ids)} matched; {len(shap_ids - universe_ids)} unexpected",
        ),
        (
            "Top-3 reason IDs match Universe IDs",
            len(shap_top3_df) == len(universe_df) and top3_ids == universe_ids,
            f"{len(top3_ids & universe_ids)} matched; {len(top3_ids - universe_ids)} unexpected",
        ),
        ("PuLP IDs are in Universe", pulp_ids <= universe_ids, f"{len(pulp_ids & universe_ids)} / {len(pulp_ids)} matched"),
        ("Total spend matches config", abs(BASE_SPEND - cfg_spend) < 0.05, f"${BASE_SPEND:,.2f}"),
        ("Total expected net value matches config", abs(BASE_NET - cfg_net) < 0.05, f"${BASE_NET:,.2f}"),
        ("Zero loss-making picks in PuLP", BASE_NEG == 0, f"{BASE_NEG} customers"),
    ]
    passed = sum(bool(ok) for _, ok, _ in checks)
    st.markdown(f"**{passed} of {len(checks)} checks passed.**")
    st.dataframe(
        pd.DataFrame([{"Check": c, "Result": "PASS" if ok else "REVIEW", "Detail": d} for c, ok, d in checks]),
        width="stretch",
        hide_index=True,
    )

    st.markdown("**Artifact data validation**")
    validation_warnings = validation_cfg.get("warnings", [])
    if validation_warnings:
        for warning in validation_warnings:
            st.warning(warning)
    else:
        st.success(f"Validation status: {validation_cfg.get('status', 'No warnings reported')}")

    st.markdown("#### Limitations")
    st.markdown(
        f"""
- **Uniform {BASE_MARGIN:.2%} deposit margin (NIM):** the data has no account-level rates. Break-even is {be_cfg['margin_breakeven_nim_pct']}%.
- **Assumed retention lift and costs:** real lift needs an A/B test.
- **Post-decision risk testing:** PuLP optimizes on base values first. Monte Carlo then tests how stable the picks are.
- **Manual ±10% probability noise:** a safety buffer, not measured from historical drift.
- **Portfolio prototype:** runs locally from saved artifacts (no live MLflow/MLOps pipeline yet).
"""
    )

    with st.expander("Column mapping used by the charts"):
        st.dataframe(pd.DataFrame(RESOLVED), width="stretch", hide_index=True)

    with st.expander("View Raw Assumptions (JSON) & Saved Scenario Log"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Economics**")
            st.json(econ_cfg)
        with c2:
            st.markdown("**Budget & Caps**")
            st.json(opt_cfg)
        with c3:
            st.markdown("**Simulation**")
            st.json(sim_cfg)

        st.divider()
        st.markdown("**Saved What-If Snapshots**")
        if AUDIT_LOG_PATH.exists():
            with AUDIT_LOG_PATH.open("r", encoding="utf-8") as f:
                logs = [json.loads(line) for line in f if line.strip()]
            if logs:
                st.dataframe(pd.DataFrame(logs), width="stretch", hide_index=True)
            else:
                st.info("No snapshots logged yet.")
        else:
            st.info("Use 'Save Snapshot to Audit Log' in Tab 2 to log a scenario.")
