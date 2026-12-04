"""End-to-end and unit tests for the elder fraud detection pipeline."""

import os
import subprocess
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from features import engineer_features, get_feature_matrix, load_data  # noqa: E402
from fraud_typology import classify_row  # noqa: E402
from detect_fraud import DEFAULT_CONTAMINATION, build_json_alerts, run_detection  # noqa: E402
from episodes import build_episodes, summarize_episodes  # noqa: E402

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def sample_log(tmp_path_factory):
    out = tmp_path_factory.mktemp("logs") / "sample.csv"
    subprocess.run(
        [sys.executable, "generate_sample_data.py", "--output", str(out)],
        cwd=REPO_ROOT, check=True, capture_output=True,
    )
    return str(out)


def _log(rows):
    return pd.DataFrame([
        {
            "timestamp": pd.Timestamp(ts), "account_id": "acct-001", "age_group": "65+",
            "event_type": etype, "device_id": device, "source_ip": ip,
            "amount": amount, "status": status,
        }
        for ts, etype, device, ip, amount, status in rows
    ])


def test_generator_injects_scam_patterns(sample_log):
    df = pd.read_csv(sample_log)
    assert len(df) > 100
    assert set(["login", "transfer", "add_payee", "contact_change", "login_failed"]) <= set(df["event_type"])


def test_load_data_rejects_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("timestamp,account_id\n2026-01-01,acct-001\n")
    with pytest.raises(ValueError, match="missing required column"):
        load_data(str(bad))


def test_first_event_is_not_flagged_as_new_device():
    df = _log([
        ("2026-06-01 10:00", "login", "device-a", "192.168.1.5", 0.0, "success"),
        ("2026-06-01 11:00", "login", "device-b", "192.168.1.9", 0.0, "success"),
    ])
    out = engineer_features(df)
    assert out.loc[0, "new_device"] == 0  # nothing to compare the first event against
    assert out.loc[1, "new_device"] == 1
    assert out.loc[1, "new_ip"] == 1


def test_new_payee_then_transfer_and_amount_ratio():
    rows = [
        (f"2026-06-0{i} 10:00", "transfer", "device-a", "192.168.1.5", 100.0, "success")
        for i in range(1, 7)
    ]
    rows += [
        ("2026-06-18 14:00", "add_payee", "device-a", "192.168.1.5", 0.0, "success"),
        ("2026-06-18 14:10", "transfer", "device-a", "192.168.1.5", 4800.0, "success"),
    ]
    out = engineer_features(_log(rows))
    last = out.iloc[-1]
    assert last["new_payee_then_transfer"] == 1
    assert last["amount_vs_history_ratio"] == pytest.approx(48.0)  # 4800 / max(median 100, floor 100)
    assert "ROMANCE_GRANDPARENT_SCAM" in classify_row(last)


def test_amount_ratio_needs_history_before_calling_a_transfer_unusual():
    """A thin history must not turn an ordinary transfer into an outlier."""
    rows = [
        ("2026-06-01 10:00", "transfer", "device-a", "192.168.1.5", 40.0, "success"),
        ("2026-06-02 10:00", "transfer", "device-a", "192.168.1.5", 45.0, "success"),
        ("2026-06-03 10:00", "transfer", "device-a", "192.168.1.5", 268.0, "success"),
    ]
    out = engineer_features(_log(rows))
    assert out.iloc[-1]["amount_vs_history_ratio"] == 1.0

    # with enough history, a small baseline is still floored so everyday
    # amounts stay ordinary
    rows = [
        (f"2026-06-0{i} 10:00", "transfer", "device-a", "192.168.1.5", 20.0, "success")
        for i in range(1, 7)
    ]
    rows.append(("2026-06-08 10:00", "transfer", "device-a", "192.168.1.5", 268.0, "success"))
    out = engineer_features(_log(rows))
    assert out.iloc[-1]["amount_vs_history_ratio"] == pytest.approx(2.68)


def test_generator_produces_benign_sensitive_activity(sample_log):
    """Sensitive events and off-hours activity must not belong only to scam accounts."""
    df = pd.read_csv(sample_log)
    scam_accounts = {"acct-000", "acct-001", "acct-002", "acct-003"}
    benign = df[~df["account_id"].isin(scam_accounts)]

    sensitive = benign[benign["event_type"].isin(["password_reset", "contact_change", "add_payee"])]
    assert len(sensitive) > 0, "benign accounts never do sensitive actions; the model would cheat"

    hours = pd.to_datetime(benign["timestamp"]).dt.hour
    assert ((hours >= 22) | (hours < 7)).sum() > 0, "off-hours would be a perfect scam tell"

    assert benign.groupby("account_id")["device_id"].nunique().max() > 1
    assert len(benign[benign["event_type"] == "login_failed"]) > 0


def test_contact_change_then_transfer():
    df = _log([
        ("2026-06-22 11:00", "contact_change", "device-x", "203.0.113.5", 0.0, "success"),
        ("2026-06-22 11:15", "transfer", "device-x", "203.0.113.5", 3500.0, "success"),
    ])
    out = engineer_features(df)
    assert out.iloc[-1]["contact_change_then_transfer"] == 1
    assert "PHISHING_CREDENTIAL_RESET" in classify_row(out.iloc[-1])


def test_login_failure_burst_then_new_device_login():
    rows = [
        (f"2026-06-15 03:0{i}", "login_failed", f"device-bad{i}", "203.0.113.9", 0.0, "failure")
        for i in range(8)
    ]
    rows.append(("2026-06-15 03:10", "login", "device-bad9", "203.0.113.9", 0.0, "success"))
    out = engineer_features(_log(rows))
    last = out.iloc[-1]
    assert last["login_fail_rate_recent"] > 0.3
    assert last["new_device"] == 1
    assert last["is_off_hours"] == 1
    assert "ACCOUNT_TAKEOVER" in classify_row(last)


def test_features_use_prior_activity_only():
    """Truncating the log must not change the features of the events that remain."""
    df = _log([
        ("2026-06-01 10:00", "login", "device-a", "192.168.1.5", 0.0, "success"),
        ("2026-06-01 10:30", "transfer", "device-a", "192.168.1.5", 100.0, "success"),
        ("2026-06-01 11:00", "transfer", "device-b", "203.0.113.1", 9000.0, "success"),
    ])
    full = engineer_features(df)
    truncated = engineer_features(df.iloc[:2].copy())
    cols = get_feature_matrix(full).columns
    pd.testing.assert_frame_equal(full.iloc[:2][cols], truncated[cols])


def test_end_to_end_flags_injected_scams(sample_log):
    result = run_detection(sample_log, contamination=0.05)

    assert {"anomaly_score", "is_anomaly", "fraud_typologies"} <= set(result.columns)
    flagged = result[result["is_anomaly"] == 1]
    assert len(flagged) > 0

    # the four seeded scam accounts should surface in the flagged set
    assert {"acct-000", "acct-001", "acct-002", "acct-003"} & set(flagged["account_id"])

    classified = flagged[flagged["fraud_typologies"] != "Unclassified"]
    assert len(classified) > 0

    # alerts are one per episode, not one per event
    alerts = build_json_alerts(result)
    assert 0 < len(alerts) <= len(flagged)
    assert all(a["severity"] in {"high", "medium", "low"} for a in alerts)
    assert all(a["recommended_action"] for a in alerts)


def test_visualization_writes_png(sample_log, tmp_path):
    from visualize import plot_activity

    result = run_detection(sample_log, contamination=0.05)
    out = tmp_path / "timeline.png"
    plot_activity(result, str(out))
    assert out.exists() and out.stat().st_size > 0


def test_one_typo_is_not_a_credential_stuffing_burst():
    """A lone failed login must not score the same failure rate as an attack."""
    df = _log([
        ("2026-06-03 06:23", "login_failed", "device-a", "192.168.1.5", 0.0, "failure"),
    ])
    out = engineer_features(df)
    assert out.iloc[-1]["login_fail_rate_recent"] <= 0.3
    assert "ACCOUNT_TAKEOVER" not in classify_row(out.iloc[-1])

    # a real burst still clears the threshold
    rows = [
        (f"2026-06-15 03:0{i}", "login_failed", f"device-bad{i}", "203.0.113.9", 0.0, "failure")
        for i in range(6)
    ]
    out = engineer_features(_log(rows))
    assert out.iloc[-1]["login_fail_rate_recent"] > 0.3


def test_episode_collapses_a_burst_into_one_case():
    """Ten events of one takeover must be one alert, not ten."""
    rows = [
        (f"2026-06-15 03:0{i}", "login_failed", f"device-bad{i}", "203.0.113.9", 0.0, "failure")
        for i in range(8)
    ]
    rows.append(("2026-06-15 03:10", "login", "device-bad9", "203.0.113.9", 0.0, "success"))
    df = engineer_features(_log(rows))
    df["is_anomaly"] = 1
    df["anomaly_score"] = -0.1
    df["fraud_typologies"] = "Account Takeover"

    episodes = summarize_episodes(build_episodes(df))
    assert len(episodes) == 1
    assert episodes.iloc[0]["n_flagged"] == 9


def test_episode_classifies_the_opening_move_of_a_sequence():
    """The contact change that starts a phishing reset is unclassifiable alone."""
    df = _log([
        ("2026-06-22 11:00", "contact_change", "device-x", "203.0.113.5", 0.0, "success"),
        ("2026-06-22 11:15", "transfer", "device-x", "203.0.113.5", 3500.0, "success"),
    ])
    featured = engineer_features(df)

    # on its own the first row matches nothing: it has no prior context
    assert classify_row(featured.iloc[0]) == []

    featured["is_anomaly"] = [1, 0]  # only the contact change was flagged
    featured["anomaly_score"] = -0.1
    episodes = summarize_episodes(build_episodes(featured))
    assert len(episodes) == 1
    assert "Phishing-Enabled Credential Reset" in episodes.iloc[0]["fraud_typologies"]


def test_default_contamination_catches_every_injected_scam(sample_log):
    """Guards the tuned default against regressions in features or the model."""
    from evaluate import score_at

    scored = score_at(sample_log, DEFAULT_CONTAMINATION)
    assert scored["recall"] == 1.0, "a seeded scam went undetected at the default setting"
    assert scored["episodes"] <= 15, "review queue has grown; re-run evaluate.py"
    assert scored["classified_episodes"] >= 4


def test_alerts_are_per_episode_and_ranked_by_evidence(sample_log):
    result = run_detection(sample_log, contamination=DEFAULT_CONTAMINATION)
    alerts = build_json_alerts(result)

    assert len(alerts) == len(summarize_episodes(result))
    assert all(a["severity"] in {"high", "medium", "low"} for a in alerts)

    # an episode with no matched typology must not be sold as a confirmed scam
    for alert in alerts:
        if alert["fraud_typologies"] == "Unclassified":
            assert alert["severity"] == "low"


def test_same_seed_reproduces_the_same_log(tmp_path):
    """--seed must cover every random field, device IDs included."""
    outs = []
    for name, seed in [("a", "42"), ("b", "42"), ("c", "7")]:
        out = tmp_path / f"{name}.csv"
        subprocess.run(
            [sys.executable, "generate_sample_data.py", "--output", str(out), "--seed", seed],
            cwd=REPO_ROOT, check=True, capture_output=True,
        )
        outs.append(out.read_text())

    assert outs[0] == outs[1], "same seed produced different data"
    assert outs[0] != outs[2], "different seeds produced identical data"


def test_empty_log_is_reported_not_crashed(tmp_path):
    """An empty log must not surface as an opaque sklearn error."""
    empty = tmp_path / "empty.csv"
    empty.write_text(
        "timestamp,account_id,event_type,device_id,source_ip,amount,status\n"
    )
    result = run_detection(str(empty))
    assert len(result) == 0
    assert build_json_alerts(result) == []


def test_evaluate_refuses_an_unlabelled_log(tmp_path, sample_log):
    """Metrics without ground truth are meaningless; refuse rather than invent."""
    from evaluate import score_at

    unlabelled = tmp_path / "unlabelled.csv"
    pd.read_csv(sample_log).drop(columns=["ground_truth"]).to_csv(unlabelled, index=False)

    with pytest.raises(ValueError, match="ground_truth"):
        score_at(str(unlabelled), DEFAULT_CONTAMINATION)
