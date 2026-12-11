"""Build model features from the public ticket table.

Every feature is known when the ticket is bought, or comes from
EARLIER parties only. Nothing from the party night's check-ins
(the outcome) is used.
"""

import numpy as np
import pandas as pd

from src.config import GROUP_POOLING, KNOWN_GROUPS, ORGANIZER_GUEST_GROUPS, UNKNOWN_GROUP

CAT_BASE = ["tgroup", "history"]
CAT_GENDER = ["gender"]
NUM_BASE = ["log_lead_days", "bought_on_party_day", "log_order_size", "price_chf", "prior_parties"]
NUM_WEATHER = ["rain_23_01", "precip_23_01_mm", "temp_evening_c"]
# Demand signal: how early the party sold out (student's idea: when a party
# sells out early, people who can't go resell their ticket in group chats,
# so the ticket still gets scanned).
NUM_SELLOUT_SHARE = ["late_sales_share"]
NUM_SELLOUT_DAYS = ["days_sold_out"]
# Demand is measured with the sales known at this time on the party day.
DEMAND_CUTOFF_HOUR = 18

# Columns that must never be model inputs (outcome or outcome-derived).
LEAKAGE_COLUMNS = {"y_noshow", "checked_in", "checkin_time"}


def feature_sets():
    """Name the feature sets compared in the evaluation.

    Returns:
        dict[str, tuple[list[str], list[str]]]: For each set name, the
            categorical and the numeric column names.
    """
    return {
        "all features": (CAT_BASE + CAT_GENDER, NUM_BASE + NUM_WEATHER),
        "without weather": (CAT_BASE + CAT_GENDER, NUM_BASE),
        "without gender": (CAT_BASE, NUM_BASE + NUM_WEATHER),
        "without weather and gender": (CAT_BASE, NUM_BASE),
        "+ sell-out (late-sales share)": (CAT_BASE, NUM_BASE + NUM_SELLOUT_SHARE),
        "+ sell-out (days sold out)": (CAT_BASE, NUM_BASE + NUM_SELLOUT_DAYS),
        "+ sell-out (days) + weather": (CAT_BASE, NUM_BASE + NUM_SELLOUT_DAYS + NUM_WEATHER),
    }


def party_demand(df):
    """Measure how early each party sold out, using only sales known in time.

    Only tickets bought before ``DEMAND_CUTOFF_HOUR`` on the party day count,
    so both values are known before doors open.

    Args:
        df (pandas.DataFrame): Tickets with ``party``, ``event_date``,
            ``purchase_date`` and ``purchase_hour``.

    Returns:
        pandas.DataFrame: One row per party with
            ``late_sales_share`` (share of those tickets bought from the day
            before the party until the cut-off; near 0 = sold out early) and
            ``days_sold_out`` (days between the moment 95% of them were sold
            and the cut-off; bigger = sold out earlier).
    """
    event = pd.to_datetime(df["event_date"])
    if "purchase_hour" in df.columns:          # public table (hour only)
        hour = df["purchase_hour"]
    else:                                      # raw export ("HH:MM")
        hour = pd.to_datetime(df["purchase_time"].astype(str), format="%H:%M", errors="coerce").dt.hour
    bought = pd.to_datetime(df["purchase_date"]) + pd.to_timedelta(hour.fillna(12), unit="h")
    cutoff = event + pd.Timedelta(hours=DEMAND_CUTOFF_HOUR)
    t = pd.DataFrame({"party": df["party"], "bought": bought, "cutoff": cutoff,
                      "late_start": event - pd.Timedelta(days=1)})
    t = t[t["bought"] < t["cutoff"]]
    rows = []
    for party, g in t.groupby("party"):
        t95 = g["bought"].quantile(0.95)
        rows.append({"party": party,
                     "late_sales_share": float((g["bought"] >= g["late_start"]).mean()),
                     "days_sold_out": float((g["cutoff"].iloc[0] - t95) / pd.Timedelta(days=1))})
    return pd.DataFrame(rows)


def buyer_history(df):
    """Summarize each buyer's behavior at earlier parties.

    Only regular tickets count (organizer-guest tickets are bought by the
    organizer, not the guest). For party k, only parties < k are used.

    Args:
        df (pandas.DataFrame): Public ticket table with ``buyer_id``,
            ``party``, ``y_noshow`` and ``is_guest_entry``.

    Returns:
        pandas.DataFrame: One row per (buyer_id, party) with
            ``prior_parties``, ``prior_tickets`` and ``prior_noshows``.
    """
    own = df[~df["is_guest_entry"]]
    per = (own.groupby(["buyer_id", "party"])
              .agg(n=("y_noshow", "size"), ns=("y_noshow", "sum"))
              .reset_index().sort_values(["buyer_id", "party"]))
    g = per.groupby("buyer_id")
    per["prior_parties"] = g.cumcount()
    per["prior_tickets"] = g["n"].cumsum() - per["n"]
    per["prior_noshows"] = g["ns"].cumsum() - per["ns"]
    return per[["buyer_id", "party", "prior_parties", "prior_tickets", "prior_noshows"]]


def history_label(prior_parties, prior_tickets, prior_noshows, is_guest_entry):
    """Put each ticket's buyer into a history category.

    Args:
        prior_parties (pandas.Series): Earlier parties the buyer bought for.
        prior_tickets (pandas.Series): Tickets the buyer held at them.
        prior_noshows (pandas.Series): How many of those were no-shows.
        is_guest_entry (pandas.Series): True for organizer-guest tickets.

    Returns:
        numpy.ndarray: One label per ticket, e.g. "new buyer".
    """
    rate = prior_noshows / prior_tickets.clip(lower=1)
    return np.select(
        [is_guest_entry, prior_parties == 0, prior_noshows == 0, rate < 0.5],
        ["organizer guest", "new buyer", "repeat, always came", "repeat, some no-shows"],
        "repeat, mostly no-shows")


def build_features(df):
    """Add all model features to a ticket table.

    Args:
        df (pandas.DataFrame): Public ticket table (as written by
            ``src.prepare``) or a validated new export with the same
            columns. ``y_noshow`` is needed for the buyer history of
            earlier parties; rows without it count as unknown history.

    Returns:
        pandas.DataFrame: A copy with the feature columns added.
    """
    out = df.copy()
    group = out["ticket_group"].astype(str).replace(GROUP_POOLING)
    out["tgroup"] = group.where(group.isin(KNOWN_GROUPS), UNKNOWN_GROUP)
    out["is_guest_entry"] = out["ticket_group"].isin(ORGANIZER_GUEST_GROUPS)

    # Gender describes the buyer; for organizer-guest tickets that is the
    # organizer or a promoter, not the guest, so it is replaced by "organizer entry".
    out["gender"] = np.where(out["is_guest_entry"], "organizer entry", out["buyer_gender"].astype(str))

    lead = (pd.to_datetime(out["event_date"]) - pd.to_datetime(out["purchase_date"])).dt.days
    out["lead_days"] = lead
    out["log_lead_days"] = np.log1p(lead.clip(lower=0))
    out["bought_on_party_day"] = (lead <= 0).astype(int)
    out["order_size"] = out.groupby(["party", "order_no"])["order_no"].transform("size")
    out["log_order_size"] = np.log(out["order_size"])

    out = out.merge(party_demand(out), on="party", how="left")

    if "y_noshow" in out.columns:
        hist = buyer_history(out)
        out = out.merge(hist, on=["buyer_id", "party"], how="left")
    for col in ["prior_parties", "prior_tickets", "prior_noshows"]:
        if col not in out.columns:
            out[col] = 0
        out[col] = out[col].fillna(0).astype(int)
    out.loc[out["is_guest_entry"], ["prior_parties", "prior_tickets", "prior_noshows"]] = 0
    out["prior_parties"] = out["prior_parties"].clip(upper=5)
    out["history"] = history_label(out["prior_parties"], out["prior_tickets"],
                                   out["prior_noshows"], out["is_guest_entry"])
    return out
