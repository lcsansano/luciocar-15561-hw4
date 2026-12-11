"""Shared settings: paths, the train/test setups, and ticket-group rules.

The setup (which parties to learn from and which to test on) is picked
with the environment variable NOSHOW_SETUP ("A" or "B"); run_all.py
runs both. Results go to results/tables/<setup>/.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "party_tickets_anonymized_with_weather.csv"
PROCESSED_CSV = ROOT / "data" / "processed" / "tickets.csv"
FIGURES = ROOT / "results" / "figures"
DOCS = ROOT / "docs"

SEED = 561

# A: learn from parties 1-6, test on 7-8 (the student's first split).
# B: party 8 left out entirely (Halloween, Thursday, 5 competing parties):
#    learn from parties 1-5, test on 6-7.
SETUPS = {
    "A": {"train": [1, 2, 3, 4, 5, 6], "test": [7, 8],
          "label": "Learn from parties 1-6, test on 7-8"},
    "B": {"train": [1, 2, 3, 4, 5], "test": [6, 7],
          "label": "Party 8 left out: learn from 1-5, test on 6-7"},
    # C: parties 4 and 6 were at a different venue; learn without them,
    #    test on the same parties as A so the two compare directly.
    "C": {"train": [1, 2, 3, 5], "test": [7, 8],
          "label": "Other-venue parties 4 and 6 left out: learn from 1, 2, 3, 5, test on 7-8"},
}
SETUP = os.environ.get("NOSHOW_SETUP", "A")
TRAIN_PARTIES = SETUPS[SETUP]["train"]
TEST_PARTIES = SETUPS[SETUP]["test"]
TABLES = ROOT / "results" / "tables" / SETUP

# Ticket types removed from the whole analysis (student's decision).
# Guestlist guests are sometimes let in with the organizer without a scan,
# so "not scanned" does not reliably mean "did not come"; Giveaway, Special
# Guest Release, Crew and Other are organizer-guest tickets with the same problem.
EXCLUDED_GROUPS = {"Guestlist", "Giveaway", "Special Guest Release", "Crew", "Other"}

# Groups whose tickets are entered by the organizer or a promoter, so the
# "buyer" (gender, purchase history) is not the guest who holds the ticket.
ORGANIZER_GUEST_GROUPS = {
    "Guestlist", "Other", "Special Guest Release", "Giveaway", "Crew",
}

# Rare groups pooled into one category so the model sees enough examples.
GROUP_POOLING = {
    "Other": "Organizer guests",
    "Special Guest Release": "Organizer guests",
    "Giveaway": "Organizer guests",
    "Crew": "Organizer guests",
}
KNOWN_GROUPS = {
    "Early Bird", "Regular", "Restock / last tickets",
    "Organizer guests",
}
UNKNOWN_GROUP = "Unknown type"

KNOWN_GENDERS = {"female", "male", "unknown"}
