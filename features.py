"""
features.py

Loads elder account activity logs and engineers the behavioral features the
detection model scores on. Every feature is computed from an account's *prior*
activity only, so the pipeline behaves the same on a historical batch as it
would on a live event stream.

Feature summary
---------------
new_device                  first time this device has been seen for the account
new_ip                      first time this source IP has been seen for the account
is_off_hours                event fell outside normal customer hours
is_sensitive_action         password reset, contact change, add payee or transfer
login_fail_rate_recent      share of the account's last hour of activity that failed login
                            (held to a minimum denominator so one typo is not a burst)
login_fail_burst            count of failed logins for the account in the last 10 minutes
rapid_sensitive_actions     sensitive actions for the account in the last 30 minutes
contact_change_then_transfer transfer within an hour of a contact information change
new_payee_then_transfer     transfer within an hour of a new payee being added
amount_vs_history_ratio     transfer amount over the account's typical transfer amount
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SENSITIVE_EVENTS = {"password_reset", "contact_change", "add_payee", "transfer"}

OFF_HOURS_START = 22  # 10pm
OFF_HOURS_END = 7     # 7am

RECENT_FAIL_WINDOW = pd.Timedelta(hours=1)
FAIL_BURST_WINDOW = pd.Timedelta(minutes=10)
RAPID_ACTION_WINDOW = pd.Timedelta(minutes=30)
PRECURSOR_WINDOW = pd.Timedelta(hours=1)

# an account needs a real transfer history before "unusually large" means
# anything; the median of one or two transfers is noise, and dividing by it
# turns an ordinary $268 transfer into a 6x outlier
MIN_TRANSFER_HISTORY = 5

# and a floor under the baseline, so an account whose history is a few small
# $20 transfers does not make every normal payment look enormous
MIN_BASELINE_AMOUNT = 100.0

# the same thin-denominator trap applies to the failure rate: one mistyped
# password in a quiet hour is 1/1 = 1.0, indistinguishable from a credential
# stuffing burst. Hold the denominator at a floor so a rate needs real volume
# behind it; login_fail_burst carries the raw count on its own.
MIN_RECENT_EVENTS_FOR_RATE = 4

REQUIRED_COLUMNS = [
    "timestamp",
    "account_id",
    "event_type",
    "device_id",
    "source_ip",
    "amount",
    "status",
]

FEATURE_COLUMNS = [
    "new_device",
    "new_ip",
    "is_off_hours",
    "is_sensitive_action",
    "login_fail_rate_recent",
    "login_fail_burst",
    "rapid_sensitive_actions",
    "contact_change_then_transfer",
    "new_payee_then_transfer",
    "amount_vs_history_ratio",
]


def load_data(path: str) -> pd.DataFrame:
    """Read an account activity log CSV and normalize it for feature engineering."""
    df = pd.read_csv(path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input log is missing required column(s): {', '.join(missing)}")

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["event_type"] = df["event_type"].astype(str).str.strip().str.lower()
    df["status"] = df["status"].astype(str).str.strip().str.lower()
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
    df["device_id"] = df["device_id"].fillna("unknown")
    df["source_ip"] = df["source_ip"].fillna("unknown")

    return df.sort_values("timestamp").reset_index(drop=True)


def _is_failed_login(event_type: str, status: str) -> bool:
    return event_type == "login_failed" or (event_type == "login" and status == "failure")


def _account_features(group: pd.DataFrame) -> pd.DataFrame:
    """Compute per-event features for a single account, using prior activity only."""
    group = group.sort_values("timestamp")

    seen_devices: set[str] = set()
    seen_ips: set[str] = set()
    history: list[tuple[pd.Timestamp, str, bool, float]] = []  # ts, event_type, failed_login, amount
    prior_transfer_amounts: list[float] = []

    rows = []
    for _, event in group.iterrows():
        ts = event["timestamp"]
        etype = event["event_type"]
        failed_login = _is_failed_login(etype, event["status"])
        amount = float(event["amount"])

        first_event = len(history) == 0
        new_device = 0 if first_event else int(event["device_id"] not in seen_devices)
        new_ip = 0 if first_event else int(event["source_ip"] not in seen_ips)

        recent_hour = [h for h in history if ts - h[0] <= RECENT_FAIL_WINDOW]
        recent_fail_count = sum(1 for h in recent_hour if h[2]) + int(failed_login)
        recent_total = max(len(recent_hour) + 1, MIN_RECENT_EVENTS_FOR_RATE)
        login_fail_rate_recent = recent_fail_count / recent_total

        login_fail_burst = sum(
            1 for h in history if h[2] and ts - h[0] <= FAIL_BURST_WINDOW
        ) + int(failed_login)

        rapid_sensitive_actions = sum(
            1 for h in history
            if h[1] in SENSITIVE_EVENTS and ts - h[0] <= RAPID_ACTION_WINDOW
        )

        is_transfer = etype == "transfer"
        contact_change_then_transfer = int(is_transfer and any(
            h[1] == "contact_change" and ts - h[0] <= PRECURSOR_WINDOW for h in history
        ))
        new_payee_then_transfer = int(is_transfer and any(
            h[1] == "add_payee" and ts - h[0] <= PRECURSOR_WINDOW for h in history
        ))

        if is_transfer and len(prior_transfer_amounts) >= MIN_TRANSFER_HISTORY:
            baseline = max(float(np.median(prior_transfer_amounts)), MIN_BASELINE_AMOUNT)
            amount_vs_history_ratio = amount / baseline
        elif is_transfer:
            # not enough history to judge; treat as typical rather than invent
            # an outlier out of a one-sample median
            amount_vs_history_ratio = 1.0
        else:
            amount_vs_history_ratio = 0.0

        rows.append({
            "new_device": new_device,
            "new_ip": new_ip,
            "is_off_hours": int(ts.hour >= OFF_HOURS_START or ts.hour < OFF_HOURS_END),
            "is_sensitive_action": int(etype in SENSITIVE_EVENTS),
            "login_fail_rate_recent": round(login_fail_rate_recent, 4),
            "login_fail_burst": login_fail_burst,
            "rapid_sensitive_actions": rapid_sensitive_actions,
            "contact_change_then_transfer": contact_change_then_transfer,
            "new_payee_then_transfer": new_payee_then_transfer,
            "amount_vs_history_ratio": round(float(amount_vs_history_ratio), 4),
        })

        seen_devices.add(event["device_id"])
        seen_ips.add(event["source_ip"])
        history.append((ts, etype, failed_login, amount))
        if is_transfer and amount > 0:
            prior_transfer_amounts.append(amount)

    return pd.DataFrame(rows, index=group.index)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the behavioral feature columns to a loaded activity log."""
    if df.empty:
        return df.assign(**{col: pd.Series(dtype="float64") for col in FEATURE_COLUMNS})

    df = df.sort_values("timestamp").reset_index(drop=True)
    features = pd.concat(
        [_account_features(g) for _, g in df.groupby("account_id", sort=False)]
    ).sort_index()

    return pd.concat([df, features], axis=1)


def get_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Return just the numeric feature columns the model is trained on."""
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Features not engineered yet; missing column(s): {', '.join(missing)}"
        )
    return df[FEATURE_COLUMNS].astype(float)
