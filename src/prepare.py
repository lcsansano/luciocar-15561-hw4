"""Turn the organizer's raw export into the public, safer ticket table.

Run only by the organizer (the raw file is private):
    .venv/bin/python -m src.prepare

What it does:
1. Validates the raw export (src/validate.py).
2. Adds the party number (1-8, by date) and the label y_noshow.
3. Makes the public copy safer than the raw pseudonymized export:
   - purchase time rounded down to the hour,
   - buyer and order numbers replaced by a fresh random numbering
     (the mapping is never saved, so it cannot be reversed from code),
   - check-in time dropped (also a leakage risk).
4. Writes data/processed/tickets.csv, which everything else reads, and
   prepare_report.json (counts only: how many tickets were excluded and why).
"""

import json

import numpy as np
import pandas as pd

from src.config import EXCLUDED_GROUPS, PROCESSED_CSV, RAW_CSV
from src.validate import validate_tickets

PUBLIC_COLUMNS = [
    "buyer_id", "order_no", "party", "event_date", "purchase_date", "purchase_hour",
    "ticket_group", "price_chf", "buyer_gender", "prior_events",
    "rain_23_01", "precip_23_01_mm", "temp_evening_c", "y_noshow",
]


def renumber(series, rng):
    """Replace IDs with a random numbering, consistent within the table.

    Args:
        series (pandas.Series): Original IDs (same ID = same buyer/order).
        rng (numpy.random.Generator): Random source for the new order.

    Returns:
        pandas.Series: New integer IDs 1..n, same index as ``series``.
    """
    uniques = series.unique()
    new_ids = rng.permutation(len(uniques)) + 1
    return series.map(dict(zip(uniques, new_ids)))


def prepare(raw):
    """Validate the raw export and build the public ticket table.

    Args:
        raw (pandas.DataFrame): The organizer's export, one row per ticket.

    Returns:
        tuple[pandas.DataFrame, list[str]]: The public table (columns in
            ``PUBLIC_COLUMNS``) and the validation warnings.
    """
    df, warnings = validate_tickets(raw)
    if df["checked_in"].isna().any() or not df["checked_in"].isin(["yes", "no"]).all():
        raise ValueError("checked_in must be 'yes' or 'no' for every ticket.")

    dates = sorted(df["event_date"].unique())
    df["party"] = df["event_date"].map({d: i + 1 for i, d in enumerate(dates)})
    df["y_noshow"] = (df["checked_in"] == "no").astype(int)

    # Fresh entropy on purpose: the numbering must not be reproducible.
    rng = np.random.default_rng()
    df["buyer_id"] = renumber(df["buyer_id"], rng)
    df["order_no"] = renumber(df["order_no"], rng)

    df["purchase_date"] = df["purchase_ts"].dt.strftime("%Y-%m-%d")
    df["purchase_hour"] = df["purchase_ts"].dt.hour
    df["event_date"] = df["event_date"].dt.strftime("%Y-%m-%d")
    df["rain_23_01"] = (df["regen_basel_23_01"] == "ja").astype(int)
    df["precip_23_01_mm"] = df["niederschlag_23_01_mm"]
    df["temp_evening_c"] = df["temp_abend_basel_c"]

    out = df[PUBLIC_COLUMNS].sort_values(["party", "purchase_date", "purchase_hour", "order_no"])
    return out.reset_index(drop=True), warnings


def main():
    """Read the raw export, build the public table and save it.

    Returns:
        None. Writes ``data/processed/tickets.csv`` and prints a summary.
    """
    raw = pd.read_csv(RAW_CSV)
    out, warnings = prepare(raw)
    report = {
        "raw_tickets": int(len(raw)),
        "raw_noshows": int((raw["checked_in"] == "no").sum()),
        "excluded_by_type": {g: int((raw["ticket_group"] == g).sum()) for g in sorted(EXCLUDED_GROUPS)},
        "public_tickets": int(len(out)),
        "public_noshows": int(out["y_noshow"].sum()),
        "warnings": warnings,
    }
    (PROCESSED_CSV.parent / "prepare_report.json").write_text(json.dumps(report, indent=2))
    for w in warnings:
        print("  warning:", w)
    PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(PROCESSED_CSV, index=False)
    print(f"Wrote {len(out):,} tickets from {out['party'].nunique()} parties to {PROCESSED_CSV.name}")


if __name__ == "__main__":
    main()
