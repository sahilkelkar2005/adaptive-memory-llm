import os
import csv
from datetime import datetime
import plotly.graph_objects as go
from eval.metrics import compare_all_approaches

# A realistic set of test queries — mimics what a real user would ask
# across a long-running conversation with this assistant
TEST_QUERIES = [
    "What do you know about my background?",
    "Help me prepare for graduate school applications",
    "What career advice would you give me?",
    "Can you summarize what we've talked about so far?",
    "What skills should I focus on improving?",
]

SESSION_ID = "test-session"  # change this if you want to eval a different session
OUTPUT_DIR = "eval/results"


def run_full_evaluation():
    """
    Run all test queries through compare_all_approaches(),
    aggregate the results, print a report, and save a chart + CSV.
    """
    print("=" * 60)
    print("ADAPTIVE MEMORY LAYER — EVALUATION REPORT")
    print("=" * 60)
    print(f"Session: {SESSION_ID}")
    print(f"Queries tested: {len(TEST_QUERIES)}")
    print("-" * 60)

    all_results = []

    for i, query in enumerate(TEST_QUERIES, 1):
        print(f"\n[{i}/{len(TEST_QUERIES)}] Query: \"{query}\"")
        comparison = compare_all_approaches(SESSION_ID, query)
        all_results.append(comparison)

        for r in comparison["results"]:
            print(f"   {r['approach']:<18} tokens: {r['total_tokens']:>6}   "
                  f"cost: ${r['cost_usd']:<8}   latency: {r['latency_sec']}s")

        print(f"   → Adaptive Memory saved {comparison['adaptive_savings_pct']}% tokens "
              f"vs Full History (${comparison['cost_saved_usd']} saved)")

    # ── Aggregate averages ─────────────────────────────────────
    avg_savings_pct = round(
        sum(r["adaptive_savings_pct"] for r in all_results) / len(all_results), 1
    )
    total_tokens_saved = sum(r["tokens_saved"] for r in all_results)
    total_cost_saved   = round(sum(r["cost_saved_usd"] for r in all_results), 5)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Average token savings:  {avg_savings_pct}%")
    print(f"Total tokens saved:     {total_tokens_saved}")
    print(f"Total cost saved:       ${total_cost_saved}")
    print("=" * 60)

    # ── Save outputs ────────────────────────────────────────────
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    _save_csv(all_results)
    _save_chart(all_results, avg_savings_pct)

    print(f"\n✅ Results saved to {OUTPUT_DIR}/")


def _save_csv(all_results):
    """Save per-query, per-approach results to a CSV file."""
    filepath = os.path.join(OUTPUT_DIR, "evaluation_results.csv")

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Query", "Approach", "Tokens", "Cost ($)", "Latency (s)"])

        for comparison in all_results:
            for r in comparison["results"]:
                writer.writerow([
                    comparison["query"],
                    r["approach"],
                    r["total_tokens"],
                    r["cost_usd"],
                    r["latency_sec"]
                ])

    print(f"   CSV saved: {filepath}")


def _save_chart(all_results, avg_savings_pct):
    """Generate and save a bar chart comparing all three approaches."""
    filepath = os.path.join(OUTPUT_DIR, "token_comparison_chart.html")

    queries = [r["query"][:30] + "..." if len(r["query"]) > 30 else r["query"] for r in all_results]

    full_tokens