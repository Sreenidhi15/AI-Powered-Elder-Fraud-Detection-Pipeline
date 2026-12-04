"""
evaluate.py

Measures the pipeline against the generator's ground-truth labels, and sweeps
the Isolation Forest contamination parameter.

Why this exists: contamination is a fixed budget, not a sensitivity dial. The
model flags that proportion of events whatever the data looks like, so asking
for 5% on a log where only ~1% of events are scam activity guarantees that
most alerts are benign. Tuning it by eye is guesswork; this measures it.

Usage:
    python evaluate.py --input logs/sample.csv
"""

import argparse

import pandas as pd

from detect_fraud import run_detection
from episodes import summarize_episodes


def score_at(input_path: str, contamination: float) -> dict:
    """Run the pipeline at one contamination setting and measure the outcome."""
    result = run_detection(input_path, contamination=contamination)

    # without labels every metric below is meaningless, and the old code
    # silently reported precision 1.0 on unlabelled data rather than refusing
    if "ground_truth" not in result.columns:
        raise ValueError(
            "Input has no ground_truth column, so recall and precision cannot be "
            "measured. Regenerate the log with generate_sample_data.py."
        )
    result["ground_truth"] = result["ground_truth"].fillna("")

    episodes = summarize_episodes(result)

    # an episode is true fraud if it contains any injected scam event
    truth_by_episode = (
        result.assign(is_scam=result["ground_truth"] != "")
        .groupby("episode_id")["is_scam"].any()
    )
    all_scam_episodes = set(truth_by_episode[truth_by_episode].index)

    surfaced = set(episodes["episode_id"])
    caught = surfaced & all_scam_episodes
    classified = episodes[episodes["fraud_typologies"] != "Unclassified"]

    return {
        "contamination": contamination,
        "events_flagged": int(result["is_anomaly"].sum()),
        "episodes": len(episodes),
        "scam_episodes_total": len(all_scam_episodes),
        "scam_episodes_caught": len(caught),
        "recall": len(caught) / len(all_scam_episodes) if all_scam_episodes else 0.0,
        "precision": len(caught) / len(episodes) if len(episodes) else 0.0,
        "classified_episodes": len(classified),
        "unclassified_rate": 1 - len(classified) / len(episodes) if len(episodes) else 0.0,
    }


def sweep(input_path: str, values: list) -> pd.DataFrame:
    return pd.DataFrame([score_at(input_path, c) for c in values])


def main():
    parser = argparse.ArgumentParser(description="Evaluate the elder fraud pipeline")
    parser.add_argument("--input", required=True, help="Labelled CSV from generate_sample_data.py")
    parser.add_argument(
        "--contamination", nargs="*", type=float,
        default=[0.05, 0.03, 0.02, 0.015, 0.01, 0.0075, 0.005],
        help="Contamination values to sweep",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if "ground_truth" not in df.columns:
        raise SystemExit(
            "Input has no ground_truth column; regenerate it with generate_sample_data.py"
        )

    table = sweep(args.input, args.contamination)
    show = table.copy()
    for col in ("recall", "precision", "unclassified_rate"):
        show[col] = (show[col] * 100).round(1).astype(str) + "%"
    print(show.to_string(index=False))

    perfect_recall = table[table["recall"] == 1.0]
    if len(perfect_recall):
        best = perfect_recall.sort_values("precision", ascending=False).iloc[0]
        print(f"\nBest precision while still catching every scam: "
              f"contamination={best['contamination']}, "
              f"{int(best['episodes'])} episodes for review, "
              f"precision {best['precision']:.0%}.")
    else:
        print("\nNo contamination value in the sweep caught every injected scam.")


if __name__ == "__main__":
    main()
