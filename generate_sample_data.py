"""
generate_sample_data.py

Generates a synthetic elder account activity log for testing the fraud
detection pipeline. Produces mostly normal account activity, plus a handful
of injected scam patterns: account takeover, romance/grandparent scam,
tech support scam, and phishing-enabled credential reset.

Usage:
    python generate_sample_data.py --output logs/sample.csv --n-accounts 25
"""

import argparse
import os

import numpy as np
import pandas as pd


# Device IDs come from their own RNG stream rather than uuid4, which ignores
# --seed and made the generator only partly reproducible. Keeping it separate
# from np.random means seeding it does not shift the sequence that produces
# timestamps, amounts and IPs, so a given seed still yields the same activity.
_DEVICE_RNG = np.random.RandomState(0)


def _seed_device_ids(seed: int) -> None:
    global _DEVICE_RNG
    _DEVICE_RNG = np.random.RandomState(seed + 9973)


def _fake_device_id() -> str:
    return f"device-{int(_DEVICE_RNG.randint(0, 2 ** 32, dtype=np.uint32)):08x}"


def _fake_public_ip() -> str:
    return f"{np.random.randint(20, 223)}.{np.random.randint(0, 255)}.{np.random.randint(0, 255)}.{np.random.randint(1, 254)}"


def generate_normal_activity(accounts: list, n_events: int, start: pd.Timestamp) -> list:
    """Generate benign activity that still exercises every feature.

    Real customers use more than one device, occasionally bank at odd hours,
    and legitimately reset a password or add a payee. If benign activity never
    does those things, the model is not detecting behavior, it is detecting
    event types that only appear inside the injected scams.
    """
    rows = []

    # each account has a small set of its own devices and IPs (home laptop,
    # phone, maybe a tablet) rather than exactly one forever
    devices = {
        acct: [_fake_device_id() for _ in range(np.random.randint(1, 4))]
        for acct in accounts
    }
    ips = {
        acct: [f"192.168.{np.random.randint(0, 5)}.{np.random.randint(2, 50)}"
               for _ in range(np.random.randint(1, 4))]
        for acct in accounts
    }

    event_types = ["login", "transfer", "password_reset", "contact_change", "add_payee"]
    event_probs = [0.72, 0.20, 0.03, 0.02, 0.03]

    for _ in range(n_events):
        acct = np.random.choice(accounts)

        # most activity falls in normal customer hours, but a real population
        # has early risers and insomniacs, so off-hours alone is not a red flag
        if np.random.rand() < 0.06:
            hour = int(np.random.choice([0, 1, 2, 3, 4, 5, 6, 22, 23]))
        else:
            hour = int(np.random.randint(8, 21))

        ts = start + pd.Timedelta(
            days=int(np.random.randint(0, 30)),
            hours=hour,
            minutes=int(np.random.randint(0, 60)),
            seconds=int(np.random.randint(0, 60)),
        )

        event_type = str(np.random.choice(event_types, p=event_probs))

        if event_type == "transfer":
            # everyday amounts, with an occasional legitimate large one
            # (rent, a car repair, a grandchild's birthday)
            if np.random.rand() < 0.08:
                amount = round(float(np.random.uniform(600, 2000)), 2)
            else:
                amount = round(float(np.random.uniform(20, 300)), 2)
        else:
            amount = 0.0

        # a small share of benign logins fail: wrong password, caps lock
        status = "success"
        if event_type == "login" and np.random.rand() < 0.04:
            event_type, status = "login_failed", "failure"

        rows.append({
            "timestamp": ts,
            "account_id": acct,
            "age_group": "65+",
            "event_type": event_type,
            "device_id": str(np.random.choice(devices[acct])),
            "source_ip": str(np.random.choice(ips[acct])),
            "amount": amount,
            "status": status,
            "ground_truth": "",
        })
    return rows


def inject_account_takeover(account: str, start: pd.Timestamp) -> list:
    rows = []
    for i in range(8):
        rows.append({
            "timestamp": start + pd.Timedelta(seconds=i * 20),
            "account_id": account,
            "age_group": "65+",
            "event_type": "login_failed",
            "device_id": _fake_device_id(),
            "source_ip": _fake_public_ip(),
            "amount": 0.0,
            "status": "failure",
            "ground_truth": "ACCOUNT_TAKEOVER",
        })
    rows.append({
        "timestamp": start + pd.Timedelta(seconds=200),
        "account_id": account,
        "age_group": "65+",
        "event_type": "login",
        "device_id": _fake_device_id(),
        "source_ip": _fake_public_ip(),
        "amount": 0.0,
        "status": "success",
        "ground_truth": "ACCOUNT_TAKEOVER",
    })
    return rows


def inject_romance_scam(account: str, start: pd.Timestamp, device: str, ip: str) -> list:
    return [
        {
            "timestamp": start,
            "account_id": account, "age_group": "65+", "event_type": "add_payee",
            "device_id": device, "source_ip": ip,
            "amount": 0.0, "status": "success", "ground_truth": "ROMANCE_GRANDPARENT_SCAM",
        },
        {
            "timestamp": start + pd.Timedelta(minutes=10),
            "account_id": account, "age_group": "65+", "event_type": "transfer",
            "device_id": device, "source_ip": ip,
            "amount": 4800.00, "status": "success", "ground_truth": "ROMANCE_GRANDPARENT_SCAM",
        },
    ]


def inject_tech_support_scam(account: str, start: pd.Timestamp, device: str, ip: str) -> list:
    rows = []
    events = ["password_reset", "contact_change", "add_payee", "transfer"]
    for i, etype in enumerate(events):
        rows.append({
            "timestamp": start + pd.Timedelta(minutes=i * 5),
            "account_id": account, "age_group": "65+", "event_type": etype,
            "device_id": device, "source_ip": ip,
            "amount": 1200.00 if etype == "transfer" else 0.0,
            "status": "success",
            "ground_truth": "TECH_SUPPORT_SCAM",
        })
    return rows


def inject_phishing_reset(account: str, start: pd.Timestamp) -> list:
    return [
        {
            "timestamp": start,
            "account_id": account, "age_group": "65+", "event_type": "contact_change",
            "device_id": _fake_device_id(), "source_ip": _fake_public_ip(),
            "amount": 0.0, "status": "success", "ground_truth": "PHISHING_CREDENTIAL_RESET",
        },
        {
            "timestamp": start + pd.Timedelta(minutes=15),
            "account_id": account, "age_group": "65+", "event_type": "transfer",
            "device_id": _fake_device_id(), "source_ip": _fake_public_ip(),
            "amount": 3500.00, "status": "success", "ground_truth": "PHISHING_CREDENTIAL_RESET",
        },
    ]


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic elder account activity logs")
    parser.add_argument("--output", default="logs/sample.csv")
    parser.add_argument("--n-accounts", type=int, default=25)
    parser.add_argument("--n-events", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)
    _seed_device_ids(args.seed)

    accounts = [f"acct-{i:03d}" for i in range(args.n_accounts)]
    start = pd.Timestamp("2026-06-01")

    rows = generate_normal_activity(accounts, args.n_events, start)

    # the victim's own device/IP, so the scams that run through the victim
    # (romance, tech support) do not look like a new device by construction
    known = {}
    for row in rows:
        known.setdefault(row["account_id"], (row["device_id"], row["source_ip"]))

    rows += inject_account_takeover(accounts[0], pd.Timestamp("2026-06-15 03:00:00"))
    rows += inject_romance_scam(accounts[1], pd.Timestamp("2026-06-18 14:00:00"), *known[accounts[1]])
    rows += inject_tech_support_scam(accounts[2], pd.Timestamp("2026-06-20 23:30:00"), *known[accounts[2]])
    rows += inject_phishing_reset(accounts[3], pd.Timestamp("2026-06-22 11:00:00"))

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"Generated {len(df)} events across {args.n_accounts} accounts -> {args.output}")
    print("Injected scam patterns: account takeover, romance scam, tech support scam, phishing reset")


if __name__ == "__main__":
    main()
