"""
episodes.py

Groups scored events into episodes so the pipeline emits one case per incident
instead of one alert per event.

Two problems this solves:

1. Alert multiplication. An account takeover is a burst of failed logins
   followed by a success. Scored event by event that is ten separate alerts
   for one incident, and a fraud queue measured in events rather than cases
   buries the analyst.

2. The opening move of a scam sequence is unclassifiable on its own. Every
   feature is computed from prior activity only (deliberately, so batch and
   streaming agree), which means the first sensitive action in a sequence has
   no prior context to match a typology against. The contact change that
   starts a phishing-enabled reset only looks like anything once the transfer
   that follows it exists. Classifying the episode rather than the row lets
   the sequence explain its own first event.

A typology assigned here describes the episode, not the single row that
matched it.
"""

from __future__ import annotations

import pandas as pd

from fraud_typology import TYPOLOGIES, classify_row, short_names

# activity more than this far apart is treated as a separate incident
EPISODE_GAP = pd.Timedelta(hours=2)


def build_episodes(df: pd.DataFrame, gap: pd.Timedelta = EPISODE_GAP) -> pd.DataFrame:
    """Assign every event an episode_id, unique per account and activity run."""
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["account_id", "timestamp"])

    elapsed = df.groupby("account_id")["timestamp"].diff()
    new_run = (elapsed.isna()) | (elapsed > gap)
    df["episode_id"] = (
        df["account_id"] + "#" + new_run.groupby(df["account_id"]).cumsum().astype(str)
    )

    return df.sort_index()


def summarize_episodes(df: pd.DataFrame) -> pd.DataFrame:
    """One row per episode containing at least one flagged event."""
    if "episode_id" not in df.columns:
        df = build_episodes(df)

    rows = []
    for episode_id, events in df.groupby("episode_id", sort=False):
        flagged = events[events["is_anomaly"] == 1]
        if flagged.empty:
            continue

        # the whole sequence explains itself, so classify across every event
        # in the episode, not only the ones the model happened to flag
        keys = []
        for _, event in events.iterrows():
            for key in classify_row(event):
                if key not in keys:
                    keys.append(key)

        transferred = float(
            events.loc[events["event_type"] == "transfer", "amount"].sum()
        )

        rows.append({
            "episode_id": episode_id,
            "account_id": events["account_id"].iloc[0],
            "start": events["timestamp"].min(),
            "end": events["timestamp"].max(),
            "n_events": len(events),
            "n_flagged": len(flagged),
            "worst_anomaly_score": float(flagged["anomaly_score"].min()),
            "amount_transferred": transferred,
            "event_types": ", ".join(dict.fromkeys(events["event_type"])),
            "fraud_typologies": ", ".join(TYPOLOGIES[k]["name"] for k in keys) or "Unclassified",
            "typology_codes": short_names(keys),
            "typology_keys": keys,
        })

    if not rows:
        return pd.DataFrame(columns=[
            "episode_id", "account_id", "start", "end", "n_events", "n_flagged",
            "worst_anomaly_score", "amount_transferred", "event_types",
            "fraud_typologies", "typology_codes", "typology_keys",
        ])

    return pd.DataFrame(rows).sort_values("worst_anomaly_score").reset_index(drop=True)
