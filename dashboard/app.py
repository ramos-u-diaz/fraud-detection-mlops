"""Model health dashboard (stage 8f).

    pip install -e ".[dashboard]"
    python -m streamlit run dashboard/app.py

Read-only: it reads the champion pointer, the inference log and the saved
monitoring reports from S3, and the alarm states from CloudWatch, using your
AWS CLI credentials. All loading lives in fraud_detection.dashboard_data;
this file is only layout. Bucket and region come from the same settings as
everything else (FRAUD_BUCKET_NAME, FRAUD_AWS_REGION).
"""

from datetime import datetime, timezone

import boto3
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from fraud_detection.config import get_settings
from fraud_detection.dashboard_data import (
    alarm_states,
    daily_traffic,
    history,
    load_reports,
    read_champion,
    read_scores,
)
from fraud_detection.monitoring import MODERATE, SIGNIFICANT, log_days

# One series color, status colors reserved for states, recessive grid and axes.
SERIES = "#257de0"
STATUS = {"stable": "#0aac23", "moderate": "#fbb315", "significant": "#dc3c3d"}
GRID, AXIS, MUTED = "#e7e7e7", "#c2c2c2", "#666666"
ALARM_BADGE = {
    "OK": ("✅", "OK"),
    "ALARM": ("🔴", "ALARM"),
    "INSUFFICIENT_DATA": ("⚪", "No data yet"),
    "MISSING": ("⚠️", "Not created"),
}

st.set_page_config(page_title="Fraud model health", layout="wide")
settings = get_settings()


@st.cache_resource
def clients():
    session = boto3.Session(region_name=settings.aws_region)
    return session.client("s3"), session.client("cloudwatch")


s3, cloudwatch = clients()


@st.cache_data(ttl=300)
def cached_scores(days: int) -> pd.DataFrame:
    return read_scores(s3, settings, log_days(datetime.now(timezone.utc).date(), days))


@st.cache_data(ttl=300)
def cached_reports(kind: str) -> list[dict]:
    return load_reports(s3, settings, kind)


@st.cache_data(ttl=60)
def cached_alarms() -> list[dict]:
    try:
        return alarm_states(cloudwatch)
    except Exception as exc:  # e.g. no cloudwatch:DescribeAlarms permission
        return [{"name": "alarms", "state": "MISSING", "reason": str(exc), "metric": ""}]


def style(fig: go.Figure, height: int = 300, y_title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
        plot_bgcolor="white",
        showlegend=False,
        hoverlabel=dict(bgcolor="white"),
    )
    fig.update_xaxes(showgrid=False, linecolor=AXIS, title=None)
    fig.update_yaxes(gridcolor=GRID, linecolor=AXIS, zeroline=False, title=y_title)
    return fig


def threshold_line(fig: go.Figure, y: float, label: str, position: str = "top right") -> None:
    fig.add_hline(
        y=y,
        line=dict(color=MUTED, dash="dot", width=1),
        annotation_text=label,
        annotation_font_color=MUTED,
        annotation_position=position,
    )


# --- sidebar ---------------------------------------------------------------------------

with st.sidebar:
    st.header("Window")
    days = st.select_slider("Days of live traffic", options=[1, 2, 7, 14, 30], value=7)
    if st.button("Refresh now"):
        st.cache_data.clear()
    st.caption(
        f"Bucket `{settings.bucket_name}` in `{settings.aws_region}`. "
        "Data refreshes every 5 minutes. Dates are UTC."
    )

# --- header: what is live, and is anything wrong -----------------------------------------

st.title("Fraud model health")

champion = read_champion(s3, settings)
scores = cached_scores(days)
drift = cached_reports("drift")
performance = cached_reports("performance")
comparisons = cached_reports("comparisons")
latest_drift = drift[-1] if drift else None
latest_perf = performance[-1] if performance else None

c1, c2, c3, c4 = st.columns(4)
if champion:
    since = champion.get("updated_at", "")[:10]
    c1.metric("Live model", f"v{champion['version']}", help=f"champion.json, updated {since}")
else:
    c1.metric("Live model", "none", help="No champion.json in S3 yet")
c2.metric(f"Scored, last {days} days", f"{len(scores):,}")
if len(scores):
    live_rate = scores["is_alert"].mean()
    ref_rate = latest_drift["score"]["alert_rate_reference"] if latest_drift else None
    delta = f"{live_rate - ref_rate:+.1%} vs validation" if ref_rate is not None else None
    c3.metric("Alert rate", f"{live_rate:.1%}", delta=delta, delta_color="off")
else:
    c3.metric("Alert rate", "–")
if latest_perf and "recall" in latest_perf:
    lo, hi = latest_perf["recall_95"]
    ref = (latest_perf.get("reference") or {}).get("recall")
    c4.metric(
        "Live recall",
        f"{latest_perf['recall']:.1%}",
        help=f"Share of labeled frauds the model alerted on ({latest_perf['frauds']} frauds)",
    )
    c4.caption(
        f"95% interval {lo:.0%} to {hi:.0%}"
        + (f"; validation {ref:.1%}" if ref is not None else "")
    )
else:
    c4.metric("Live recall", "–", help="No labels yet")

st.subheader("Alarms")
cols = st.columns(3)
for col, alarm in zip(cols, cached_alarms(), strict=False):
    icon, label = ALARM_BADGE.get(alarm["state"], ("❔", alarm["state"]))
    col.markdown(f"**{icon} {label}**  \n`{alarm['name']}`")
    col.caption(alarm["reason"][:160])

st.divider()

# --- traffic ----------------------------------------------------------------------------

st.header("Live traffic")
if scores.empty:
    st.info(
        f"No predictions logged in the last {days} days. "
        "Replay some with `python -m fraud_detection.replay --n 500`."
    )
else:
    traffic = daily_traffic(scores)
    left, right = st.columns(2)
    with left:
        st.markdown("**Transactions scored per day**")
        fig = px.bar(traffic, x="day", y="transactions", color_discrete_sequence=[SERIES])
        fig.update_traces(marker_line_width=0, hovertemplate="%{x|%b %d}: %{y:,} scored")
        st.plotly_chart(style(fig), width="stretch")
    with right:
        st.markdown("**Alert rate per day**")
        fig = px.line(traffic, x="day", y="alert_rate", markers=True)
        fig.update_traces(
            line=dict(color=SERIES, width=2),
            marker=dict(size=8),
            hovertemplate="%{x|%b %d}: %{y:.1%} of transactions alerted",
        )
        if latest_drift:
            threshold_line(
                fig, latest_drift["score"]["alert_rate_reference"], "validation", "bottom left"
            )
        threshold_line(fig, 0.25, "alarm")
        fig.update_yaxes(tickformat=".0%", rangemode="tozero")
        st.plotly_chart(style(fig), width="stretch")

    left, right = st.columns(2)
    with left:
        st.markdown("**Fraud score distribution** (log scale: most scores are near zero)")
        fig = px.histogram(scores, x="fraud_probability", nbins=50)
        fig.update_traces(
            marker_color=SERIES,
            marker_line_color="white",
            marker_line_width=1,
            hovertemplate="score %{x}: %{y:,} transactions",
        )
        fig.update_yaxes(type="log")
        st.plotly_chart(style(fig, y_title="transactions"), width="stretch")
    with right:
        st.markdown("**Latest alerts**")
        alerts = scores[scores["is_alert"]].sort_values("scored_at", ascending=False).head(15)
        st.dataframe(
            alerts.rename(
                columns={
                    "transaction_id": "Transaction",
                    "scored_at": "Scored at (UTC)",
                    "fraud_probability": "Fraud score",
                    "model_version": "Model",
                }
            ).drop(columns=["is_alert"]),
            hide_index=True,
            width="stretch",
            column_config={
                "Fraud score": st.column_config.NumberColumn(format="%.3f"),
                "Scored at (UTC)": st.column_config.DatetimeColumn(format="MMM D, HH:mm:ss"),
            },
        )

st.divider()

# --- drift ------------------------------------------------------------------------------

st.header("Drift")
st.caption(
    f"PSI below {MODERATE} is stable, {MODERATE} to {SIGNIFICANT} worth a look, "
    f"above {SIGNIFICANT} a real shift. The alarm watches the score, not single features."
)
if not drift:
    st.info("No drift reports yet. The daily job writes one; or run `monitoring drift --days 2`.")
else:
    trend = history(drift, "drift").dropna(subset=["score_psi"])
    left, right = st.columns(2)
    with left:
        st.markdown("**Score PSI per daily check**")
        fig = px.line(trend, x="written_at", y="score_psi", markers=True)
        fig.update_traces(
            line=dict(color=SERIES, width=2),
            marker=dict(size=8),
            customdata=trend[["live_rows"]],
            hovertemplate="%{x|%b %d %H:%M}: PSI %{y:.3f} on %{customdata[0]:,} rows",
        )
        threshold_line(fig, MODERATE, "worth a look")
        threshold_line(fig, SIGNIFICANT, "alarm")
        fig.update_yaxes(rangemode="tozero")
        st.plotly_chart(style(fig), width="stretch")
    with right:
        when = latest_drift["written_at"].strftime("%b %d %H:%M")
        st.markdown(f"**Feature PSI, latest check** ({when}, {latest_drift['live_rows']:,} rows)")
        features = pd.DataFrame(latest_drift["features"]).sort_values("psi")
        fig = px.bar(
            features,
            x="psi",
            y="feature",
            orientation="h",
            color="status",
            color_discrete_map=STATUS,
            text="status",
        )
        fig.update_traces(
            marker_line_width=0,
            textposition="outside",
            textfont_color=MUTED,
            cliponaxis=False,
            hovertemplate="%{y}: PSI %{x:.3f}",
        )
        fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
        fig.update_xaxes(range=[0, max(features["psi"].max(), SIGNIFICANT) * 1.3])
        st.plotly_chart(style(fig, height=380), width="stretch")
        if not latest_drift.get("enough_rows", True):
            st.warning("Fewer than 500 rows in this check: treat the numbers as rough.")
    with st.expander("Drift table"):
        st.dataframe(pd.DataFrame(latest_drift["features"]), hide_index=True)

st.divider()

# --- performance ------------------------------------------------------------------------

st.header("Performance on labeled transactions")
st.caption("Labels arrive weeks after a transaction, so these numbers lag the traffic above.")
perf = history(performance, "performance").dropna(subset=["recall"]) if performance else None
if perf is None or perf.empty:
    st.info("No labeled transactions yet. Labels land in `monitoring/labels/`.")
else:
    left, right = st.columns(2)
    with left:
        st.markdown("**Live recall with its 95% interval**")
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=list(perf["written_at"]) + list(perf["written_at"])[::-1],
                y=list(perf["recall_high"]) + list(perf["recall_low"])[::-1],
                fill="toself",
                mode="lines",
                fillcolor="rgba(37,125,224,0.15)",
                line=dict(width=0),
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=perf["written_at"],
                y=perf["recall"],
                mode="lines+markers",
                line=dict(color=SERIES, width=2),
                marker=dict(size=8),
                customdata=perf[["frauds", "recall_low", "recall_high"]],
                hovertemplate=(
                    "%{x|%b %d}: recall %{y:.1%} "
                    "(%{customdata[1]:.0%} to %{customdata[2]:.0%}) on %{customdata[0]} frauds"
                ),
            )
        )
        ref = (latest_perf.get("reference") or {}).get("recall")
        if ref is not None:
            threshold_line(fig, ref, "validation")
        threshold_line(fig, 0.6, "alarm")
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        st.plotly_chart(style(fig), width="stretch")
    with right:
        st.markdown(f"**Latest report** ({latest_perf['written_at']:%b %d %H:%M})")
        ref = latest_perf.get("reference") or {}
        rows = [
            {
                "metric": name,
                "live": latest_perf.get(name),
                "validation": ref.get(name),
            }
            for name in ("recall", "precision", "pr_auc", "roc_auc", "alert_rate")
            if name in latest_perf
        ]
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
            column_config={
                "live": st.column_config.NumberColumn(format="%.3f"),
                "validation": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        st.caption(
            f"{latest_perf['labeled_rows']:,} labeled transactions, "
            f"{latest_perf['frauds']} frauds. Cost {latest_perf['cost']:,.0f} "
            f"vs {latest_perf['cost_no_model']:,.0f} with no model."
        )

st.divider()

# --- retraining -------------------------------------------------------------------------

st.header("Latest retraining comparison")
if not comparisons:
    st.info("No comparison yet. See docs/retraining.md.")
else:
    last = comparisons[-1]
    versions = last.get("versions", {})
    champ, chall = versions.get("champion", "?"), versions.get("challenger", "?")
    verdict = last["recommendation"]
    icon = "✅" if verdict == "promote" else "⏸️"
    st.markdown(
        f"{icon} **{verdict.upper()}**: champion v{champ} vs challenger v{chall} "
        f"on {last['rows']:,} labeled transactions ({last['frauds']} frauds), "
        f"{last['written_at']:%b %d %H:%M} UTC"
    )
    table = pd.DataFrame({"champion": last["champion"], "challenger": last["challenger"]})
    left, right = st.columns(2)
    left.dataframe(table, width="stretch")
    lo, hi = last["bootstrap"]["cost_diff_95"]
    plo, phi = last["bootstrap"]["pr_auc_diff_95"]
    right.markdown(
        "**Challenger minus champion, 95% interval**  \n"
        f"cost: {lo:+,.0f} to {hi:+,.0f}  \nPR-AUC: {plo:+.3f} to {phi:+.3f}"
    )
    right.caption("Promote only when the whole cost interval is below zero.")
