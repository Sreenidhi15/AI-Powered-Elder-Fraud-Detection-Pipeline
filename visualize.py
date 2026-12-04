"""
visualize.py

Plots scored account activity over time so a fraud analyst can see flagged
events in the context of normal account behavior, and shows how the flagged
events break down across elder fraud typologies.

Usage:
    python visualize.py --input results/scored.csv --output results/timeline.png
"""

import argparse
import os

import matplotlib
matplotlib.use("Agg")  # render to file; no display needed on a server or in CI
import matplotlib.pyplot as plt
import pandas as pd

NORMAL_COLOR = "#4878A8"
ANOMALY_COLOR = "#C44E52"


def plot_activity(result: pd.DataFrame, output_path: str) -> str:
    """Write a two panel figure: activity timeline, and flagged events by typology."""
    df = result.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    normal = df[df["is_anomaly"] == 0]
    flagged = df[df["is_anomaly"] == 1]

    fig, (ax_timeline, ax_typology) = plt.subplots(
        2, 1, figsize=(13, 9), gridspec_kw={"height_ratios": [2, 1]}
    )

    ax_timeline.scatter(
        normal["timestamp"], normal["anomaly_score"],
        s=18, alpha=0.5, color=NORMAL_COLOR, label=f"Normal ({len(normal)})",
    )
    ax_timeline.scatter(
        flagged["timestamp"], flagged["anomaly_score"],
        s=70, alpha=0.9, color=ANOMALY_COLOR, marker="X",
        label=f"Flagged ({len(flagged)})",
    )
    ax_timeline.axhline(0, color="#888888", linewidth=0.8, linestyle="--")
    ax_timeline.set_title("Elder account activity, scored by Isolation Forest")
    ax_timeline.set_xlabel("Event time")
    ax_timeline.set_ylabel("Anomaly score (lower is more anomalous)")
    ax_timeline.legend(loc="lower left")
    ax_timeline.grid(alpha=0.2)
    # rotate only the timeline's own labels; fig.autofmt_xdate() would hide them,
    # because the bar panel below it is not a date axis
    for label in ax_timeline.get_xticklabels():
        label.set_rotation(20)
        label.set_horizontalalignment("right")

    if len(flagged):
        counts = (
            flagged["fraud_typologies"]
            .str.split(", ")
            .explode()
            .value_counts()
            .sort_values()
        )
        colors = [
            "#999999" if label == "Unclassified" else ANOMALY_COLOR
            for label in counts.index
        ]
        ax_typology.barh(counts.index, counts.values, color=colors)
        ax_typology.set_xlabel("Flagged events")
        ax_typology.set_title("Flagged events by elder fraud typology")
        for y, value in enumerate(counts.values):
            ax_typology.text(value + 0.05, y, str(value), va="center", fontsize=9)
        ax_typology.grid(axis="x", alpha=0.2)
    else:
        ax_typology.text(0.5, 0.5, "No events flagged", ha="center", va="center")
        ax_typology.set_axis_off()

    fig.tight_layout()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Plot scored elder account activity")
    parser.add_argument("--input", required=True, help="Scored CSV from detect_fraud.py")
    parser.add_argument("--output", default="results/timeline.png", help="Path to write the figure")
    args = parser.parse_args()

    result = pd.read_csv(args.input)
    path = plot_activity(result, args.output)
    print(f"Visualization written to {path}")


if __name__ == "__main__":
    main()
