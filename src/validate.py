"""Check and clean a ticket table before it reaches a model.

The same checks run on the training data and on any new ticket export
that is scored later, so odd input never crashes the model silently.

Rules:
- Missing required columns or an empty table: stop with a clear error.
- Guestlist tickets: removed (door scans are unreliable for them).
- Rows with unreadable or missing dates, or bought after the party
  night ended: dropped, with a warning saying how many and why.
- Unknown ticket type: kept, labelled "Unknown type" (the model then
  treats it like an average ticket), with a warning.
- Missing, non-numeric or negative price: set to missing and filled
  later from the ticket group's typical price, with a warning.
- Unknown gender values: set to "unknown", with a warning.
"""

import numpy as np
import pandas as pd

from src.config import EXCLUDED_GROUPS, GROUP_POOLING, KNOWN_GENDERS, KNOWN_GROUPS, UNKNOWN_GROUP

REQUIRED = [
    "buyer_id", "order_no", "buyer_gender", "purchase_date", "purchase_time",
    "event_date", "ticket_group", "price_chf", "prior_events",
]
# A ticket bought this many days after the party date is impossible:
# day +1 is allowed (bought after midnight during the party night).
MAX_DAYS_AFTER_PARTY = 1
MAX_PRICE_CHF = 200


class TicketDataError(ValueError):
    """Raised when a ticket table cannot be used at all."""


def validate_tickets(df):
    """Check a ticket table and return a cleaned copy plus warnings.

    Args:
        df (pandas.DataFrame): Ticket rows with at least the columns in
            ``REQUIRED``. Extra columns are kept unchanged.

    Returns:
        tuple[pandas.DataFrame, list[str]]: The cleaned table (bad rows
            removed, problem values fixed) and human-readable warnings.

    Raises:
        TicketDataError: If the table is empty, required columns are
            missing, or no valid rows remain after cleaning.
    """
    if df is None or len(df) == 0:
        raise TicketDataError("The ticket table is empty.")
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise TicketDataError(f"Missing required column(s): {', '.join(missing)}")

    out = df.copy()
    warnings = []

    # Dates: unreadable or missing -> drop the row.
    out["purchase_ts"] = pd.to_datetime(
        out["purchase_date"].astype(str) + " " + out["purchase_time"].astype(str),
        errors="coerce")
    out["event_date"] = pd.to_datetime(out["event_date"], errors="coerce")
    bad_date = out["purchase_ts"].isna() | out["event_date"].isna()
    if bad_date.any():
        warnings.append(f"Dropped {int(bad_date.sum())} row(s) with a missing or unreadable date.")
        out = out[~bad_date]

    # Bought after the party night ended -> impossible, drop.
    days_after = (out["purchase_ts"].dt.normalize() - out["event_date"]).dt.days
    too_late = days_after > MAX_DAYS_AFTER_PARTY
    if too_late.any():
        warnings.append(
            f"Dropped {int(too_late.sum())} ticket(s) bought more than "
            f"{MAX_DAYS_AFTER_PARTY} day after the party date (impossible).")
        out = out[~too_late]

    # Excluded ticket types (Guestlist): their scans are unreliable.
    excluded = out["ticket_group"].astype("string").str.strip().isin(EXCLUDED_GROUPS)
    if excluded.any():
        warnings.append(
            f"Removed {int(excluded.sum())} ticket(s) of excluded types "
            f"({', '.join(sorted(EXCLUDED_GROUPS))}): scans are unreliable for them.")
        out = out[~excluded]

    # Ticket type: pool rare organizer groups, flag unknown ones.
    group = out["ticket_group"].astype("string").str.strip()
    group = group.replace(GROUP_POOLING)
    unknown = ~group.isin(KNOWN_GROUPS) | group.isna()
    if unknown.any():
        names = sorted(set(out.loc[unknown, "ticket_group"].astype(str)))
        warnings.append(
            f"{int(unknown.sum())} ticket(s) with an unknown ticket type "
            f"({', '.join(names[:5])}) treated as '{UNKNOWN_GROUP}'.")
        group = group.where(~unknown, UNKNOWN_GROUP)
    out["tgroup"] = group.astype(str)

    # Price: must be a number between 0 and MAX_PRICE_CHF.
    price = pd.to_numeric(out["price_chf"], errors="coerce")
    bad_price = price.isna() | (price < 0) | (price > MAX_PRICE_CHF)
    if bad_price.any():
        warnings.append(
            f"{int(bad_price.sum())} ticket(s) with a missing or impossible price; "
            "it will be filled with the ticket group's typical price.")
    out["price_chf"] = price.where(~bad_price, np.nan)

    # Gender: anything unexpected becomes "unknown".
    gender = out["buyer_gender"].astype("string").str.strip().str.lower()
    bad_gender = ~gender.isin(KNOWN_GENDERS)
    if bad_gender.any():
        warnings.append(f"{int(bad_gender.sum())} unexpected gender value(s) set to 'unknown'.")
    out["buyer_gender"] = gender.where(~bad_gender, "unknown").astype(str)

    # Purchase history: must be a whole number >= 0.
    prior = pd.to_numeric(out["prior_events"], errors="coerce")
    bad_prior = prior.isna() | (prior < 0)
    if bad_prior.any():
        warnings.append(f"{int(bad_prior.sum())} missing or negative prior_events set to 0.")
    out["prior_events"] = prior.where(~bad_prior, 0).astype(int)

    if len(out) == 0:
        raise TicketDataError("No valid tickets left after cleaning.")
    return out.reset_index(drop=True), warnings
