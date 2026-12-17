"""Benchmark runner for the 20-scenario Compliance AI Agent evaluation suite."""

from __future__ import annotations

import argparse
import json
import statistics
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.agent import run_agent
from src.config import get_settings


def _check_answer_match(scenario: Dict[str, Any], result: Dict[str, Any]) -> bool:
    answer_low = (result.get("answer") or "").lower()
    expected_value = scenario.get("expected_value")

    if expected_value is not None:
        tool_out = result.get("tool_output")
        if isinstance(tool_out, dict) and "value" in tool_out:
            if abs(float(tool_out["value"]) - float(expected_value)) > 1e-2:
                return False
        else:
            return False

    for kw in scenario.get("expected_keywords", []):
        if str(kw).lower() not in answer_low:
            return False
    return True


def run_benchmark(generate_plots: bool = True) -> Dict[str, Any]:
    settings = get_settings()
    scenarios: List[Dict[str, Any]] = json.loads(settings.eval_dataset_path.read_text(encoding="utf-8"))

    rows: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmpdir:
        temp_db = Path(tmpdir) / "eval_hitl.db"
        for sc in scenarios:
            res = run_agent(
                query=sc["query"],
                context=sc.get("context"),
                db_path=temp_db,
            )
            tool_correct = res["tool_used"] == sc["expected_tool"]
            status_correct = res["status"] == sc["expected_status"]
            answer_correct = _check_answer_match(sc, res)
            overall_pass = bool(tool_correct and status_correct and answer_correct)

            failure_mode = "none"
            if not overall_pass:
                reasons: List[str] = []
                if not tool_correct:
                    reasons.append(f"wrong_tool({res['tool_used']}!={sc['expected_tool']})")
                if not status_correct:
                    reasons.append(f"wrong_status({res['status']}!={sc['expected_status']})")
                if not answer_correct:
                    reasons.append("answer_mismatch_or_missing_keywords")
                failure_mode = "; ".join(reasons)

            rows.append(
                {
                    "id": sc["id"],
                    "category": sc["category"],
                    "query": sc["query"],
                    "expected_tool": sc["expected_tool"],
                    "actual_tool": res["tool_used"],
                    "tool_correct": tool_correct,
                    "expected_status": sc["expected_status"],
                    "actual_status": res["status"],
                    "status_correct": status_correct,
                    "answer_correct": answer_correct,
                    "overall_pass": overall_pass,
                    "confidence": res["confidence"],
                    "latency_ms": res["latency_ms"],
                    "failure_mode": failure_mode,
                    "escalation_reason": res.get("escalation_reason") or "",
                }
            )

    df = pd.DataFrame(rows)
    settings.results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = settings.results_dir / "benchmark_results.csv"
    df.to_csv(csv_path, index=False)

    latencies = df["latency_ms"].tolist()
    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))

    per_category = {}
    for cat, grp in df.groupby("category"):
        per_category[str(cat)] = {
            "count": int(len(grp)),
            "pass_rate_pct": round(float(grp["overall_pass"].mean() * 100.0), 2),
            "tool_accuracy_pct": round(float(grp["tool_correct"].mean() * 100.0), 2),
            "hitl_routing_accuracy_pct": round(float(grp["status_correct"].mean() * 100.0), 2),
            "avg_latency_ms": round(float(grp["latency_ms"].mean()), 2),
        }

    summary: Dict[str, Any] = {
        "provider": settings.llm_provider,
        "total_scenarios": int(len(df)),
        "passed_scenarios": int(df["overall_pass"].sum()),
        "failed_scenarios": int((~df["overall_pass"]).sum()),
        "overall_accuracy_pct": round(float(df["overall_pass"].mean() * 100.0), 2),
        "tool_use_accuracy_pct": round(float(df["tool_correct"].mean() * 100.0), 2),
        "hitl_routing_accuracy_pct": round(float(df["status_correct"].mean() * 100.0), 2),
        "answer_accuracy_pct": round(float(df["answer_correct"].mean() * 100.0), 2),
        "mean_latency_ms": round(float(statistics.mean(latencies)), 2),
        "median_latency_ms": round(float(statistics.median(latencies)), 2),
        "p95_latency_ms": round(float(sorted_lat[p95_idx]), 2),
        "per_category": per_category,
    }

    summary_path = settings.results_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if generate_plots:
        _generate_charts(df, summary, settings.assets_dir)

    return summary


def _generate_charts(df: pd.DataFrame, summary: Dict[str, Any], assets_dir: Path) -> None:
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Chart 1: Category-level Pass Rate & Tool Accuracy
    cats = list(summary["per_category"].keys())
    pass_rates = [summary["per_category"][c]["pass_rate_pct"] for c in cats]
    tool_accs = [summary["per_category"][c]["tool_accuracy_pct"] for c in cats]

    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=180)
    x = range(len(cats))
    width = 0.36
    bars1 = ax.bar([i - width / 2 for i in x], pass_rates, width=width, label="Overall Pass Rate (%)", color="#1E3A5F")
    bars2 = ax.bar([i + width / 2 for i in x], tool_accs, width=width, label="Tool-Use Accuracy (%)", color="#4B8BBE")

    ax.set_title(
        f"Compliance AI Agent Benchmark by Category ({summary['provider']} baseline, N={summary['total_scenarios']})",
        fontsize=11,
        fontweight="bold",
        pad=26,
    )
    ax.set_xticks(list(x))
    ax.set_xticklabels(cats, fontsize=9.5)
    ax.set_ylabel("Percentage (%)", fontsize=9.5)
    ax.set_ylim(0, 118)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=2, frameon=True)

    for b in list(bars1) + list(bars2):
        h = b.get_height()
        ax.annotate(
            f"{h:.0f}%",
            xy=(b.get_x() + b.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(assets_dir / "benchmark_metrics.png")
    plt.close(fig)

    # Chart 2: Per-Query Latency & Pass/Fail Outcomes
    from matplotlib.patches import Patch

    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=180)
    colors = ["#2E7D32" if ok else "#C62828" for ok in df["overall_pass"]]
    ax.bar(df["id"], df["latency_ms"], color=colors)
    mean_line = ax.axhline(
        summary["mean_latency_ms"],
        color="#1E3A5F",
        linestyle="--",
        linewidth=1.3,
        label=f"Mean Latency: {summary['mean_latency_ms']:.2f} ms",
    )
    ax.set_title("Per-Scenario Execution Latency & Pass/Fail Status", fontsize=11, fontweight="bold", pad=12)
    ax.set_xlabel("Scenario ID", fontsize=9.5)
    ax.set_ylabel("Latency (ms)", fontsize=9.5)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    handles = [
        Patch(facecolor="#2E7D32", label="Pass"),
        Patch(facecolor="#C62828", label="Fail (RCA Target)"),
        mean_line,
    ]
    ax.legend(handles=handles, loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(assets_dir / "latency_and_failures.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Compliance AI Agent benchmark.")
    parser.add_argument("--no-plots", action="store_true", help="Skip generating matplotlib PNG charts.")
    args = parser.parse_args()
    summary = run_benchmark(generate_plots=not args.no_plots)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
