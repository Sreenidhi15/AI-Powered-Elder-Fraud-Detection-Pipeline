"""
detect_fraud.py

Trains an Isolation Forest on engineered elder account activity features,
flags statistically anomalous events, classifies flagged events against
known elder fraud typologies, and can export SOAR-ready JSON alerts for
bank fraud teams or Adult Protective Services caseworkers.

Usage:
    python detect_fraud.py --input logs/sample.csv
    python detect_fraud.py --input logs/sample.csv --output results/scored.csv --json alerts.json
    python detect_fraud.py --input logs/sample.csv --plot results/timeline.png
"""

import argparse
import json
import os

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from features import load_data, engineer_features, get_feature_matrix
from episodes import build_episodes, summarize_episodes
from fraud_typology import annotate
from visualize import plot_activity


DEFAULT_CONTAMINATION = 0.01


def run_detection(input_path: str, contamination: float = DEFAULT_CONTAMINATION,
                  random_state: int = 42) -> pd.DataFrame:
    """Load account activity logs, engineer features, and score every event."""
    raw_df = load_data(input_path)
    featured_df = engineer_features(raw_df)

    if featured_df.empty:
        # Isolation Forest raises an opaque "Found array with 0 sample(s)" here,
        # so return an empty scored frame and let the caller report it plainly
        empty = featured_df.assign(anomaly_score=[], is_anomaly=[])
        return build_episodes(annotate(empty))

    X = get_feature_matrix(featured_df)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
    )
    model.fit(X_scaled)

    featured_df["anomaly_score"] = model.decision_function(X_scaled)
    featured_df["is_anomaly"] = (model.predict(X_scaled) == -1).astype(int)

    result = build_episodes(annotate(featured_df))
    return result.sort_values("anomaly_score")


def summarize(result: pd.DataFrame) -> None:
    total = len(result)
    if not total:
        print("No events to score.")
        return

    flagged = int(result["is_anomaly"].sum())
    episodes = summarize_episodes(result)
    print(f"Scored {total} events, flagged {flagged} as anomalous ({flagged / total:.1%}).")
    print(f"Grouped into {len(episodes)} episodes for review "
          f"across {episodes['account_id'].nunique() if len(episodes) else 0} accounts.")

    if len(episodes):
        classified = episodes[episodes["fraud_typologies"] != "Unclassified"]
        print(f"{len(classified)} of {len(episodes)} episodes matched a known fraud typology.")
        print()
        print("Top episodes for review:")
        view = episodes.head(10)[[
            "account_id", "start", "n_flagged", "amount_transferred",
            "typology_codes", "worst_anomaly_score",
        ]].rename(columns={
            "n_flagged": "flagged",
            "amount_transferred": "amount",
            "typology_codes": "typology",
            "worst_anomaly_score": "score",
        })
        view["score"] = view["score"].round(4)
        print(view.to_string(index=False))
        print()
        print("Codes: ATO=Account Takeover, ROMANCE=Romance/Grandparent Scam,")
        print("       TECH_SUPPORT=Tech Support Scam, PHISHING=Phishing Credential Reset,")
        print("       '-' = flagged by the model, no known pattern matched.")
        print("Full typology names are in the CSV and JSON output.")


def _severity(episode) -> str:
    """Rank an episode by what the evidence actually supports."""
    matched = episode["fraud_typologies"] != "Unclassified"
    moved_money = episode["amount_transferred"] > 0

    if matched and moved_money:
        return "high"
    if matched:
        return "medium"  # a scam pattern caught before funds left the account
    return "low"  # the model found it unusual, but no known pattern explains it


def build_json_alerts(result: pd.DataFrame) -> list:
    """Build SOAR-ready alerts, one per episode rather than one per event."""
    episodes = summarize_episodes(result)

    alerts = []
    for _, episode in episodes.iterrows():
        severity = _severity(episode)
        alerts.append({
            "episode_id": episode["episode_id"],
            "account_id": episode["account_id"],
            "window_start": str(episode["start"]),
            "window_end": str(episode["end"]),
            "events_in_episode": int(episode["n_events"]),
            "events_flagged": int(episode["n_flagged"]),
            "event_types": episode["event_types"],
            "amount_transferred": float(episode["amount_transferred"]),
            "worst_anomaly_score": float(episode["worst_anomaly_score"]),
            "fraud_typologies": episode["fraud_typologies"],
            "severity": severity,
            "recommended_action": {
                "high": "Escalate to fraud team for account hold and customer verification call",
                "medium": "Contact customer to verify the account changes before further activity",
                "low": "Analyst review; no known fraud pattern matched",
            }[severity],
        })
    return alerts


def main():
    parser = argparse.ArgumentParser(description="Isolation Forest elder fraud detection pipeline")
    parser.add_argument("--input", required=True, help="Path to input CSV account activity log")
    parser.add_argument("--output", default=None, help="Path to write scored CSV output")
    parser.add_argument("--json", default=None, help="Path to write SOAR-ready JSON alerts")
    parser.add_argument("--plot", default=None, help="Path to write the activity visualization PNG")
    parser.add_argument("--contamination", type=float, default=DEFAULT_CONTAMINATION,
                         help=f"Expected proportion of anomalous events "
                              f"(default: {DEFAULT_CONTAMINATION}). This is a budget, not a "
                              f"sensitivity dial: the model flags this proportion whatever the "
                              f"data looks like. Use evaluate.py to pick it for your own data.")
    args = parser.parse_args()

    result = run_detection(args.input, contamination=args.contamination)
    summarize(result)

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        result.to_csv(args.output, index=False)
        print(f"\nFull scored output written to {args.output}")

    if args.json:
        alerts = build_json_alerts(result)
        os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
        with open(args.json, "w") as f:
            json.dump(alerts, f, indent=2)
        print(f"SOAR-ready JSON alerts written to {args.json} ({len(alerts)} episode alerts)")

    if args.plot:
        path = plot_activity(result, args.plot)
        print(f"Visualization written to {path}")


if __name__ == "__main__":
    main()
