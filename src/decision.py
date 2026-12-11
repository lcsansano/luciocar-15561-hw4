"""Turn forecasts into a cautious number of door tickets.

Run:
    .venv/bin/python -m src.decision

The organizer will not risk overcrowding, so a forecast is never sold in
full. Instead, each method gets a safety factor learned from the learning
parties only: the LOWEST ratio of real to predicted no-shows seen there
(the worst over-prediction). On a test party the door sells
    door tickets = floor(safety factor x predicted no-shows)   (rounded down)
The "full forecast" policy sells the forecast rounded to the nearest whole
ticket, the same number shown in the results table.

Each policy is then checked on the test parties: tickets sold at the door,
extra revenue (CHF 20, the low end of the door price), and how many
people would have been over capacity.

Output: results/tables/<setup>/door_policy.csv and door_safety.csv
"""

import numpy as np
import pandas as pd

from src.config import TABLES, TEST_PARTIES, TRAIN_PARTIES
from src.evaluate import MAIN_FEATURES, MODELS, fit_predict, load
from src.explain import forward_chain
from src.features import feature_sets
from src.models import TicketTypeRule

DOOR_PRICE_CHF = 20


def predictors():
    """The forecasting methods compared, each as predict(train, test).

    Returns:
        dict[str, callable]: Method name -> function returning per-ticket
            no-show probabilities for ``test`` after learning on ``train``.
    """
    cat, num = feature_sets()[MAIN_FEATURES]
    lr = MODELS["Logistic regression"]
    return {
        "Assume 10% (organizer's rule)": lambda tr, te: np.full(len(te), 0.10),
        "Average rate per ticket type (non-AI)":
            lambda tr, te: TicketTypeRule().fit(tr, tr["y_noshow"]).predict_proba(te)[:, 1],
        "Logistic regression + days sold out": lambda tr, te: fit_predict(lr, cat, num, tr, te),
    }


def safety_factors(df):
    """Learn each method's safety factor on the learning parties only.

    Args:
        df (pandas.DataFrame): All tickets with features.

    Returns:
        pandas.DataFrame: Per method and learning party: predicted and real
            no-shows and their ratio, plus the method's safety factor
            (the smallest ratio).
    """
    dev = df[df["party"].isin(TRAIN_PARTIES)]
    rows = []
    for name, predict in predictors().items():
        scored = forward_chain(dev, predict)
        for party, g in scored.groupby("party"):
            rows.append({"method": name, "party": party, "predicted": g["p"].sum(),
                         "actual": int(g["y_noshow"].sum())})
    out = pd.DataFrame(rows)
    out["ratio"] = out["actual"] / out["predicted"]
    out["safety_factor"] = out.groupby("method")["ratio"].transform("min").clip(upper=1.0)
    return out


def door_policies(df, safety):
    """Apply each door-ticket policy to the test parties.

    Args:
        df (pandas.DataFrame): All tickets with features.
        safety (pandas.DataFrame): Output of ``safety_factors``.

    Returns:
        pandas.DataFrame: One row per (policy, test party) with door
            tickets, real no-shows, people over capacity, empty spots left
            and extra revenue in CHF.
    """
    train = df[df["party"].isin(TRAIN_PARTIES)]
    test = df[df["party"].isin(TEST_PARTIES)]
    factor = safety.groupby("method")["safety_factor"].first()
    rows = []
    for name, predict in predictors().items():
        scored = test.assign(p=predict(train, test))
        for party, g in scored.groupby("party"):
            pred = g["p"].sum()
            actual = int(g["y_noshow"].sum())
            for policy, door in [(f"{name}: sell the full forecast", int(round(pred))),
                                 (f"{name}: cautious", int(np.floor(factor[name] * pred)))]:
                rows.append({"policy": policy, "party": party, "predicted": pred,
                             "door_tickets": door, "actual_noshows": actual,
                             "over_capacity": max(0, door - actual),
                             "empty_spots_left": max(0, actual - door),
                             "extra_revenue_chf": door * DOOR_PRICE_CHF})
    for party, g in test.groupby("party"):
        actual = int(g["y_noshow"].sum())
        rows.insert(0, {"policy": "Today: sell nothing extra", "party": party, "predicted": np.nan,
                        "door_tickets": 0, "actual_noshows": actual, "over_capacity": 0,
                        "empty_spots_left": actual, "extra_revenue_chf": 0})
    return pd.DataFrame(rows)


def main():
    """Compute safety factors and door policies and save both tables.

    Returns:
        None.
    """
    df = load()
    safety = safety_factors(df)
    safety.to_csv(TABLES / "door_safety.csv", index=False)
    door_policies(df, safety).to_csv(TABLES / "door_policy.csv", index=False)


if __name__ == "__main__":
    main()
