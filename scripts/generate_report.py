#!/usr/bin/env python3
import asyncio
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, ".")

import pandas as pd

from src import AnalysisPipeline, SystemConfig
from src.analysis.valuation import (
    apply_point_in_time_valuation,
    calculate_historical_per,
    fetch_jgb_yield_history,
    fetch_nikkei_data,
)

JAPAN_TZ = ZoneInfo("Asia/Tokyo")


def _jst_now() -> datetime:
    return datetime.now(JAPAN_TZ)


def _report_status(valuation_error: str | None, pipeline_results: dict) -> str:
    valuation_evidence = pipeline_results.get("metadata", {}).get("valuation_evidence", {})
    valuation_is_available = valuation_evidence.get("method") == "historical_point_in_time_jgb_asof"
    return (
        "success" if not valuation_error and pipeline_results.get("success") and valuation_is_available else "degraded"
    )


def _format_observed_at(value) -> str:
    if pd.isna(value):
        return "Unavailable"
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def _format_multiple(value, suffix: str) -> str:
    if pd.isna(value):
        return "Unavailable"
    return f"{float(value):.1f}{suffix}"


def _format_yield(value) -> str:
    if pd.isna(value):
        return "Unavailable"
    return f"{float(value):.3f}%"


def _status_color(status: str) -> str:
    if "Under" in status:
        return "#22c55e"
    if "Over" in status:
        return "#ef4444"
    if status == "Unavailable":
        return "#94a3b8"
    return "#eab308"


def _valuation_unavailable(per_frame: pd.DataFrame) -> pd.DataFrame:
    output = per_frame.copy()
    output["jgb_yield"] = pd.NA
    output["jgb_observed_at"] = pd.NaT
    output["fair_per"] = pd.NA
    output["divergence"] = pd.NA
    output["valuation_status"] = "Unavailable"
    output["valuation_method"] = "unavailable_missing_jgb_evidence"
    return output


async def generate_report():
    print("Starting Report Generation...")
    config = SystemConfig()

    print("Fetching Valuation Data...")
    years = config.valuation.years_for_analysis
    premium = config.valuation.risk_premium

    price_data = fetch_nikkei_data(years)
    per_frame = calculate_historical_per(
        price_data,
        eps_provider=config.valuation.get_eps_for_date,
    )

    valuation_error = None
    try:
        jgb_history = fetch_jgb_yield_history(
            config.valuation.jgb_source,
            per_frame.index.min(),
            per_frame.index.max(),
        )
        valuation = apply_point_in_time_valuation(
            per_frame,
            jgb_history,
            risk_premium=premium,
            per_column="estimated_per",
        )
    except RuntimeError as exc:
        valuation_error = str(exc)
        print(f"Valuation evidence unavailable: {valuation_error}")
        valuation = _valuation_unavailable(per_frame)

    valuation_rows = []
    for date, row in valuation.iloc[::-1].iterrows():
        status = str(row["valuation_status"])
        color = _status_color(status)
        observed_at = _format_observed_at(row["jgb_observed_at"])
        jgb_yield = _format_yield(row["jgb_yield"])
        fair_per = _format_multiple(row["fair_per"], "x")
        divergence = _format_multiple(row["divergence"], "%")
        if divergence != "Unavailable" and float(row["divergence"]) >= 0:
            divergence = f"+{divergence}"
        valuation_rows.append(
            f"<tr><td>{date.strftime('%Y-%m')}</td><td>{row['price']:,.0f}</td>"
            f"<td>{row['estimated_per']:.1f}x</td><td>{jgb_yield}</td><td>{observed_at}</td><td>{fair_per}</td>"
            f"<td>{divergence}</td><td style='color:{color}'>{status}</td></tr>"
        )

    cur = valuation.iloc[-1]
    cur_date = pd.Timestamp(cur.name)
    cur_observed_at = _format_observed_at(cur["jgb_observed_at"])
    cur_jgb_yield = _format_yield(cur["jgb_yield"])
    cur_per = float(cur["estimated_per"])
    cur_fair_per = _format_multiple(cur["fair_per"], "x")
    cur_div = _format_multiple(cur["divergence"], "%")
    if cur_div != "Unavailable" and float(cur["divergence"]) >= 0:
        cur_div = f"+{cur_div}"

    observation_age_days = (_jst_now().date() - cur_date.date()).days
    if valuation_error:
        evidence_state = "VALUATION EVIDENCE UNAVAILABLE"
        evidence_detail = (
            "10-year JGB evidence could not be retrieved, so fair PER, divergence, and valuation status are unavailable. "
            "No stale yield is substituted."
        )
    elif observation_age_days > 45:
        evidence_state = "HISTORICAL SNAPSHOT — VERIFY FIRST"
        evidence_detail = f"Latest market observation is {observation_age_days} days old. Do not treat this as a current market signal."
    else:
        evidence_state = "CURRENT SNAPSHOT"
        evidence_detail = "Latest market observation is recent enough for this generated report."

    print("Running Seasonality Analysis...")
    config.output_dir = Path("docs")
    config.output_dir.mkdir(exist_ok=True)

    pipeline = AnalysisPipeline(config)
    end_date = _jst_now()
    start_date = end_date - timedelta(days=10 * 365)

    results = await pipeline.run_full_analysis(start_date, end_date, save_results=True, skip_storage=True)

    seasonality_html = ""
    heatmap_year_month = ""
    boxplot_distribution = ""
    seasonality_returns_chart = ""
    seasonality_pvalues_chart = ""
    timeseries_plot = ""
    if results["success"]:
        viz = results.get("visualization", {})
        sig_months = results["summary"]["key_findings"].get("significant_months", [])
        heatmap_year_month = viz.get("heatmap_year_month", "")
        boxplot_distribution = viz.get("boxplot_distribution", "")
        seasonality_returns_chart = viz.get("seasonality_returns_chart", "")
        seasonality_pvalues_chart = viz.get("seasonality_pvalues_chart", "")
        timeseries_plot = viz.get("timeseries_plot", "")

        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        if sig_months:
            sig_months_str = "".join([f"<span class='tag'>{month_names[m - 1]}</span> " for m in sorted(sig_months)])
        else:
            sig_months_str = "<span style='color:#94a3b8'>None detected (10y)</span>"

        valuation_chart_path = viz.get("valuation_timeseries")
        valuation_visual_html = ""
        if valuation_chart_path:
            valuation_visual_html = f"""
            <div class="chart-full">
                <h3>1. Valuation Model & Deviation (Yield Gap)</h3>
                <img src="{valuation_chart_path}" alt="Valuation Time Series" loading="lazy">
                <p class="l" style="margin-top: 1rem; text-align: left;">
                    <strong>Methodology:</strong> Historical valuation uses the latest 10-year JGB observation available on or before each market observation date plus the configured risk premium. Future JGB observations are never backfilled into older rows.
                </p>
            </div>
            """

        seasonality_html = f"""
        <div class="section">
            <h2>🌸 Advanced Seasonality Analysis</h2>

            <div class="m" style="text-align:left; margin-bottom: 2rem; display: flex; align-items: center; gap: 1rem;">
                <span class="l">Significant Months (10y):</span>
                <div>{sig_months_str}</div>
            </div>

            {valuation_visual_html}

            <div class="chart-full">
                <h3>Seasonal Stability Matrix (Year x Month)</h3>
                <img src="{heatmap_year_month}" alt="Year-Month Heatmap" loading="lazy">
                <p class="l" style="margin-top: 1rem; text-align: left;">
                    <strong>Insight:</strong> Detailed breakdown of monthly returns by year. Helps identify whether a seasonal pattern is consistent over time or driven by outliers.
                </p>
            </div>

            <div class="chart-full">
                <h3>Monthly Return Distributions</h3>
                <img src="{boxplot_distribution}" alt="Monthly Boxplots" loading="lazy">
                <p class="l" style="margin-top: 1rem; text-align: left;">
                    <strong>Statistical Robustness:</strong> Boxplots show the median, interquartile range (IQR), and outliers for each month. Narrow boxes indicate consistent behavior; wide boxes indicate high volatility.
                </p>
            </div>

            <div class="grid-2">
                <div class="chart-box">
                    <h3>Mean Returns (Avg)</h3>
                    <img src="{seasonality_returns_chart}" alt="Returns Bar Chart" loading="lazy">
                </div>
                <div class="chart-box">
                    <h3>Statistical Significance (P-Values)</h3>
                    <img src="{seasonality_pvalues_chart}" alt="Significance Chart" loading="lazy">
                </div>
            </div>

            <div class="chart-full">
                <h3>Cumulative Seasonality Trend</h3>
                <img src="{timeseries_plot}" alt="Seasonality Time Series" loading="lazy">
                <p class="l" style="margin-top: 1rem; text-align: left;">
                    <strong>Test Specification:</strong> Seasonality evaluated via One-Sample T-test (Null: Mean=0). Significance threshold p &lt; 0.05 (Bonferroni corrected).
                </p>
            </div>
        </div>
        """
    else:
        seasonality_html = "<p class='error'>Seasonality Analysis Failed.</p>"

    report_status = _report_status(valuation_error, results)
    health_banner = (
        ""
        if report_status == "success"
        else (
            "<div class='evidence' role='alert'><strong>REPORT DEGRADED</strong> "
            "This generated report is retained for diagnosis; the deployment workflow will fail closed.</div>"
        )
    )
    generated_at = _jst_now().strftime("%Y-%m-%d %H:%M %Z")
    cur_date_text = cur_date.strftime("%Y-%m-%d")
    cur_price_text = f"{cur['price']:,.0f}"
    valuation_rows_html = "".join(valuation_rows)

    html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>NK225 Valuation & Seasonality</title>
    <style>
        :root {{
            --bg-body: #0f172a;
            --bg-card: #1e293b;
            --text-primary: #f1f5f9;
            --text-secondary: #94a3b8;
            --accent-green: #22c55e;
            --accent-red: #ef4444;
            --accent-yellow: #eab308;
            --border-color: #334155;
        }}
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Inter', system-ui, -apple-system, sans-serif;
            background-color: var(--bg-body);
            color: var(--text-primary);
            padding: 2rem;
            line-height: 1.6;
            max-width: 1200px;
            margin: 0 auto;
        }}
        h1 {{ font-size: 2rem; font-weight: 800; letter-spacing: -0.025em; margin-bottom: 0.5rem; background: linear-gradient(to right, #fff, #cbd5e1); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }}
        h2 {{ font-size: 1.5rem; font-weight: 700; margin: 3rem 0 1.5rem; padding-bottom: 0.75rem; border-bottom: 1px solid var(--border-color); display: flex; align-items: center; gap: 0.5rem; }}
        h3 {{ color: var(--text-secondary); font-size: 0.875rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.05em; margin-bottom: 1rem; }}
        p.date {{ color: var(--text-secondary); font-size: 0.875rem; margin-bottom: 1rem; }}
        .evidence {{ background: var(--bg-card); border: 1px solid var(--border-color); border-left: 4px solid var(--accent-yellow); border-radius: 12px; padding: 1rem 1.25rem; margin-bottom: 2rem; }}
        .evidence strong {{ display: block; margin-bottom: 0.25rem; }}
        .evidence span {{ color: var(--text-secondary); font-size: 0.875rem; }}
        .g {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 1.5rem; margin-bottom: 2rem; }}
        .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 1.5rem; margin-bottom: 2rem; }}
        .m {{ background: var(--bg-card); padding: 1.5rem; border-radius: 16px; border: 1px solid var(--border-color); text-align: center; transition: transform 0.2s, box-shadow 0.2s; }}
        .m:hover {{ transform: translateY(-2px); box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1); border-color: #475569; }}
        .v {{ font-size: 2rem; font-weight: 700; margin-bottom: 0.25rem; letter-spacing: -0.025em; }}
        .l {{ color: var(--text-secondary); font-size: 0.875rem; font-weight: 500; }}
        .table-container {{ overflow-x: auto; border-radius: 16px; border: 1px solid var(--border-color); box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1); }}
        table {{ width: 100%; border-collapse: collapse; white-space: nowrap; background: var(--bg-card); }}
        th, td {{ padding: 1rem 1.5rem; text-align: left; border-bottom: 1px solid var(--border-color); }}
        th {{ color: var(--text-secondary); font-weight: 600; font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.05em; background: #0f172a; }}
        tr:last-child td {{ border-bottom: none; }}
        td {{ font-variant-numeric: tabular-nums; }}
        .chart-box, .chart-full {{ background: var(--bg-card); padding: 1.5rem; border-radius: 16px; border: 1px solid var(--border-color); }}
        img {{ width: 100%; height: auto; border-radius: 8px; mix-blend-mode: screen; filter: contrast(1.1); }}
        .u {{ color: var(--accent-green); }}
        .o {{ color: var(--accent-red); }}
        .w {{ color: var(--accent-yellow); }}
        .tag {{ display: inline-block; padding: 0.25rem 0.75rem; border-radius: 9999px; background: rgba(34, 197, 94, 0.2); color: #4ade80; font-size: 0.875rem; font-weight: 600; }}
        @media (max-width: 768px) {{
            body {{ padding: 1rem; }}
            .v {{ font-size: 1.5rem; }}
            .grid-2 {{ grid-template-columns: 1fr; }}
        }}
    </style>
</head>
<body data-report-status="{report_status}">
    <h1>NK225 Market Intelligence</h1>
    <p class="date">Report generated: {generated_at}</p>
    {health_banner}
    <div class="evidence" role="status" aria-label="Valuation evidence status">
        <strong>{evidence_state}</strong>
        <span>Market data through {cur_date_text} · JGB observation {cur_observed_at}. {evidence_detail}</span>
    </div>

    <div class="section">
        <h2>📊 Market Valuation</h2>
        <div class="g">
            <div class="m"><div class="v">{cur_price_text}</div><div class="l">Latest observed price</div></div>
            <div class="m"><div class="v">{cur_per:.1f}x</div><div class="l">Observed PER</div></div>
            <div class="m"><div class="v">{cur_jgb_yield}</div><div class="l">Latest 10-year JGB yield · {cur_observed_at}</div></div>
            <div class="m"><div class="v">{cur_fair_per}</div><div class="l">Point-in-time fair PER</div></div>
            <div class="m"><div class="v">{cur_div}</div><div class="l">Point-in-time divergence</div></div>
        </div>
        <div class="table-container">
            <table>
                <tr><th>Date</th><th>Price</th><th>PER</th><th>10-year JGB yield</th><th>JGB observed</th><th>Fair PER</th><th>Divergence</th><th>Status</th></tr>
                {valuation_rows_html}
            </table>
        </div>
    </div>

    {seasonality_html}

</body>
</html>
"""
    html_content = "\n".join(line.rstrip() for line in html_content.splitlines()) + "\n"

    output_path = Path("docs/index.html")
    output_path.write_text(html_content, encoding="utf-8")
    print(f"Report generated at: {output_path.absolute()}")
    return report_status


def main() -> int:
    try:
        status = asyncio.run(generate_report())
    except Exception as exc:
        print("REPORT_STATUS=failed", file=sys.stderr)
        print(f"REPORT_ERROR={type(exc).__name__}: {exc}", file=sys.stderr)
        raise
    print(f"REPORT_STATUS={status}")
    return 0 if status == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
