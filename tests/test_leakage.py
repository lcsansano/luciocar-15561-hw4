"""Features must use only purchase-time information and earlier parties."""

import pandas as pd
import pytest

from src.config import PROCESSED_CSV
from src.features import LEAKAGE_COLUMNS, build_features, feature_sets

needs_data = pytest.mark.skipif(not PROCESSED_CSV.exists(), reason="processed data not built")


def test_no_feature_set_uses_the_outcome():
    """checkin_time, checked_in and the label are never model inputs."""
    for cat, num in feature_sets().values():
        assert not LEAKAGE_COLUMNS & set(cat + num)


@needs_data
def test_public_table_has_no_checkin_time():
    """The published data has no check-in time (it reveals the label)."""
    df = pd.read_csv(PROCESSED_CSV)
    assert "checkin_time" not in df.columns and "checked_in" not in df.columns


@needs_data
def test_history_ignores_later_parties():
    """Changing the outcomes of party 8 must not change features of parties 1-7."""
    df = pd.read_csv(PROCESSED_CSV)
    before = build_features(df)
    flipped = df.copy()
    flipped.loc[flipped["party"] == 8, "y_noshow"] = 1 - flipped.loc[flipped["party"] == 8, "y_noshow"]
    after = build_features(flipped)
    cols = ["prior_parties", "prior_tickets", "prior_noshows", "history"]
    early = before["party"] < 8
    pd.testing.assert_frame_equal(before.loc[early, cols], after.loc[early, cols])


@needs_data
def test_history_count_matches_raw_prior_events():
    """Our 'earlier parties' count equals the export's prior_events (capped at 5)."""
    df = build_features(pd.read_csv(PROCESSED_CSV))
    own = df[~df["is_guest_entry"]]
    assert (own["prior_parties"] == own["prior_events"].clip(upper=5)).mean() > 0.99


@needs_data
def test_first_party_has_no_history():
    """At party 1 nobody can have a purchase history."""
    df = build_features(pd.read_csv(PROCESSED_CSV))
    assert (df.loc[df["party"] == 1, "prior_parties"] == 0).all()


@needs_data
def test_public_table_has_no_excluded_types():
    """The published data contains no Guestlist/Giveaway/Special Guest Release/Crew tickets."""
    from src.config import EXCLUDED_GROUPS
    df = pd.read_csv(PROCESSED_CSV)
    assert not df["ticket_group"].isin(EXCLUDED_GROUPS).any()


def test_sellout_ignores_sales_after_cutoff():
    """Tickets bought after 18:00 on the party day don't change the sell-out measure."""
    from src.features import party_demand
    base = pd.DataFrame({
        "party": [1] * 4, "event_date": ["2026-10-02"] * 4,
        "purchase_date": ["2026-09-20", "2026-09-25", "2026-09-30", "2026-10-01"],
        "purchase_hour": [12, 12, 12, 12]})
    late = pd.concat([base, pd.DataFrame({
        "party": [1] * 3, "event_date": ["2026-10-02"] * 3,
        "purchase_date": ["2026-10-02", "2026-10-02", "2026-10-03"],
        "purchase_hour": [20, 23, 1]})])
    pd.testing.assert_frame_equal(party_demand(base), party_demand(late))
    assert party_demand(base)["late_sales_share"].iloc[0] == 0.25
