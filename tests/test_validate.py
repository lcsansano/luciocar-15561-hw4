"""Weird input must be handled with a clear message, never a crash or a silent error."""

import numpy as np
import pandas as pd
import pytest

from src.evaluate import TEST_PARTIES, TRAIN_PARTIES, split
from src.features import build_features
from src.models import TicketTypeRule, logistic_regression
from src.validate import TicketDataError, validate_tickets


def ticket(**overrides):
    """Build one valid ticket row, optionally changing some fields.

    Args:
        **overrides: Column values to replace.

    Returns:
        dict: A ticket row.
    """
    row = {"buyer_id": 1, "order_no": 1, "buyer_gender": "female",
           "purchase_date": "2026-10-01", "purchase_time": "14:05",
           "event_date": "2026-10-02", "ticket_group": "Regular",
           "price_chf": 18.9, "prior_events": 0}
    row.update(overrides)
    return row


def test_valid_ticket_passes_without_warnings():
    """A normal ticket is kept as is."""
    out, warnings = validate_tickets(pd.DataFrame([ticket()]))
    assert len(out) == 1 and warnings == []
    assert out.loc[0, "tgroup"] == "Regular"


def test_unknown_ticket_type_is_kept_and_flagged():
    """An unseen ticket type becomes 'Unknown type' with a warning."""
    out, warnings = validate_tickets(pd.DataFrame([ticket(ticket_group="VIP Table")])
                                     )
    assert out.loc[0, "tgroup"] == "Unknown type"
    assert any("unknown ticket type" in w for w in warnings)


@pytest.mark.parametrize("price", [None, np.nan, "", "abc", -5, 9999])
def test_missing_or_impossible_price_is_set_to_missing(price):
    """Bad prices become NaN (filled later by the model) with a warning.

    Args:
        price: A missing, non-numeric, negative or absurd price.
    """
    out, warnings = validate_tickets(pd.DataFrame([ticket(price_chf=price)]))
    assert np.isnan(out.loc[0, "price_chf"])
    assert any("price" in w for w in warnings)


def test_purchase_during_party_night_is_valid():
    """Bought at 00:40 after the party started (date + 1): kept."""
    out, warnings = validate_tickets(pd.DataFrame(
        [ticket(purchase_date="2026-10-03", purchase_time="00:40")]))
    assert len(out) == 1 and warnings == []


def test_purchase_after_the_party_is_dropped():
    """Bought days after the party: impossible, so dropped with a warning."""
    rows = [ticket(), ticket(purchase_date="2026-10-10", order_no=2)]
    out, warnings = validate_tickets(pd.DataFrame(rows))
    assert len(out) == 1
    assert any("after the party" in w for w in warnings)


def test_unreadable_date_is_dropped():
    """A garbage date is dropped with a warning."""
    rows = [ticket(), ticket(purchase_date="31/31/2026", order_no=2)]
    out, warnings = validate_tickets(pd.DataFrame(rows))
    assert len(out) == 1 and any("date" in w for w in warnings)


def test_odd_gender_becomes_unknown():
    """Unexpected gender values are mapped to 'unknown'."""
    out, warnings = validate_tickets(pd.DataFrame([ticket(buyer_gender="M ")]))
    assert out.loc[0, "buyer_gender"] == "unknown" and warnings


def test_missing_column_stops_with_clear_error():
    """A table without a required column is rejected by name."""
    with pytest.raises(TicketDataError, match="price_chf"):
        validate_tickets(pd.DataFrame([ticket()]).drop(columns="price_chf"))


def test_empty_table_is_rejected():
    """An empty export is rejected."""
    with pytest.raises(TicketDataError, match="empty"):
        validate_tickets(pd.DataFrame(columns=list(ticket())))


def test_all_rows_invalid_is_rejected():
    """If cleaning removes every row, stop instead of predicting nothing."""
    with pytest.raises(TicketDataError, match="No valid tickets"):
        validate_tickets(pd.DataFrame([ticket(purchase_date="2027-01-01")]))


def test_models_score_weird_tickets_without_crashing():
    """Unknown type and missing price still get a sensible probability."""
    train = pd.DataFrame([ticket(order_no=i, buyer_id=i,
                                 ticket_group=["Regular", "Early Bird"][i % 2],
                                 price_chf=[18.9, 14.9][i % 2])
                          for i in range(40)])
    train["party"] = 1
    train["y_noshow"] = [0, 0, 0, 1] * 10
    new = pd.DataFrame([ticket(ticket_group="VIP Table", price_chf=None, order_no=99)])
    new["party"] = 2

    train, _ = validate_tickets(train)
    new, _ = validate_tickets(new)
    train, new = build_features(train), build_features(new)

    rule_p = TicketTypeRule().fit(train, train["y_noshow"]).predict_proba(new)[0, 1]
    assert rule_p == pytest.approx(train["y_noshow"].mean())  # falls back to the average

    cat, num = ["tgroup", "history"], ["log_lead_days", "log_order_size", "price_chf"]
    model = logistic_regression(cat, num).fit(train[cat + num], train["y_noshow"])
    p = model.predict_proba(new[cat + num])[0, 1]
    assert 0 < p < 1


def test_split_never_mixes_parties():
    """Train and test parties are disjoint; overlapping lists are refused."""
    assert not set(TRAIN_PARTIES) & set(TEST_PARTIES)
    df = pd.DataFrame({"party": [1, 2, 7, 8]})
    with pytest.raises(ValueError):
        split(df, [1, 7], [7, 8])


@pytest.mark.parametrize("group", ["Guestlist", "Giveaway", "Special Guest Release", "Crew", "Other"])
def test_excluded_ticket_types_are_removed(group):
    """Guestlist and organizer-guest tickets are dropped (scans unreliable).

    Args:
        group (str): An excluded ticket type.
    """
    rows = [ticket(), ticket(ticket_group=group, order_no=2, price_chf=0)]
    out, warnings = validate_tickets(pd.DataFrame(rows))
    assert len(out) == 1 and (out["ticket_group"] != group).all()
    assert any(group in w for w in warnings)
