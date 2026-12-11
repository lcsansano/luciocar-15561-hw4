"""Explanations that use ONLY the learning parties, plus a look at party-level swings.

Run:
    .venv/bin/python -m src.explain

Outputs (results/tables/):
    dev_selection.csv        every candidate scored on the learning parties from 3 on (each
                             predicted from the parties before it), and the
                             pick made by the pre-stated rule
    variable_importance.csv  how much worse the model gets without each variable
    variable_rates.csv       plain no-show rates by the top variables (learning parties)
    party_swings.csv         predicted vs actual per party, and the range that
                             ticket-level chance alone would explain
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.config import TABLES, TEST_PARTIES, TRAIN_PARTIES
from src.evaluate import MAIN_FEATURES, MODELS, fit_predict, load
from src.features import CAT_GENDER, NUM_WEATHER, feature_sets
from src.models import TicketTypeRule

DEV_TEST_PARTIES = [p for p in TRAIN_PARTIES if p >= 3]  # each predicted from earlier parties


def forward_chain(df, predict):
    """Predict each development party from the parties before it.

    Args:
        df (pandas.DataFrame): Tickets with features (learning parties used).
        predict (callable): Takes (train, test) and returns probabilities.

    Returns:
        pandas.DataFrame: Test tickets of the learning parties from 3 on with a ``p`` column.
    """
    parts = []
    for k in DEV_TEST_PARTIES:
        train = df[df["party"] < k]
        test = df[df["party"] == k]
        parts.append(test.assign(p=predict(train, test)))
    return pd.concat(parts)


def pooled(scored):
    """Score pooled out-of-sample predictions.

    Args:
        scored (pandas.DataFrame): Tickets with ``y_noshow`` and ``p``.

    Returns:
        dict[str, float]: Brier score, PR-AUC, ROC-AUC and the mean
            per-party error of the predicted no-show count.
    """
    g = scored.groupby("party")
    return {
        "brier": brier_score_loss(scored["y_noshow"], scored["p"]),
        "pr_auc": average_precision_score(scored["y_noshow"], scored["p"]),
        "roc_auc": roc_auc_score(scored["y_noshow"], scored["p"]),
        "party_count_error": float((g["p"].sum() - g["y_noshow"].sum()).abs().mean()),
    }


def dev_selection(dev):
    """Score all candidates on the learning parties and apply the pre-stated rule.

    Rule (written in notes/roadmap.md before the test parties were opened):
    lowest Brier score, then highest PR-AUC; the simpler model wins ties.
    Applied strictly, with no tolerance (none was written down).

    Args:
        dev (pandas.DataFrame): Tickets of the learning parties with features.

    Returns:
        pandas.DataFrame: One row per candidate, best first, with a
            ``picked`` column.
    """
    rows = [{"model": "Average rate per ticket type (non-AI)", "features": "ticket type", "complexity": 0,
             **pooled(forward_chain(dev, lambda tr, te: TicketTypeRule().fit(tr, tr["y_noshow"]).predict_proba(te)[:, 1]))}]
    for fs_name, (cat, num) in feature_sets().items():
        for complexity, (m_name, make) in enumerate(MODELS.items(), start=1):
            rows.append({"model": m_name, "features": fs_name, "complexity": complexity + len(cat + num) / 100,
                         **pooled(forward_chain(dev, lambda tr, te, m=make, c=cat, n=num: fit_predict(m, c, n, tr, te)))})
    res = pd.DataFrame(rows)
    order = res.assign(neg_pr=-res["pr_auc"]).sort_values(["brier", "neg_pr", "complexity"])
    res["picked"] = res.index == order.index[0]
    return res.sort_values(["brier", "pr_auc"], ascending=[True, False])


def single_variable(dev):
    """How much each variable predicts ON ITS OWN (the learning parties only).

    Args:
        dev (pandas.DataFrame): Tickets of the learning parties with features.

    Returns:
        pandas.DataFrame: One row per variable with pooled ROC-AUC and
            PR-AUC of a logistic regression using only that variable.
    """
    single = {
        "ticket type": (["tgroup"], []),
        "buyer history (came / skipped before)": (["history"], []),
        "days between purchase and party": ([], ["log_lead_days", "bought_on_party_day"]),
        "price": ([], ["price_chf"]),
        "tickets in the same order": ([], ["log_order_size"]),
        "how many earlier parties": ([], ["prior_parties"]),
        "gender (not in main model)": (CAT_GENDER, []),
        "weather (not in main model)": ([], NUM_WEATHER),
    }
    lr = MODELS["Logistic regression"]
    rows = []
    for name, (c, n) in single.items():
        s = pooled(forward_chain(dev, lambda tr, te, c=c, n=n: fit_predict(lr, c, n, tr, te)))
        rows.append({"variable": name, "roc_auc_alone": s["roc_auc"], "pr_auc_alone": s["pr_auc"]})
    return pd.DataFrame(rows).sort_values("roc_auc_alone", ascending=False)


def variable_importance(dev):
    """Drop one variable at a time and see how much the model suffers (the learning parties only).

    Starts from the main model's variables plus gender and weather, so their
    value can be judged too.

    Args:
        dev (pandas.DataFrame): Tickets of the learning parties with features.

    Returns:
        pandas.DataFrame: One row per removed variable with the drop in
            PR-AUC and ROC-AUC (bigger drop = more important).
    """
    cat, num = feature_sets()[MAIN_FEATURES]
    groups = {
        "ticket type": (["tgroup"], []),
        "buyer history (came / skipped before)": (["history"], []),
        "how many earlier parties": ([], ["prior_parties"]),
        "days between purchase and party": ([], ["log_lead_days", "bought_on_party_day"]),
        "tickets in the same order": ([], ["log_order_size"]),
        "price": ([], ["price_chf"]),
        "gender (not in main model)": (CAT_GENDER, []),
        "weather (not in main model)": ([], NUM_WEATHER),
    }
    full_cat, full_num = cat + CAT_GENDER, num + NUM_WEATHER
    lr = MODELS["Logistic regression"]
    full = pooled(forward_chain(dev, lambda tr, te: fit_predict(lr, full_cat, full_num, tr, te)))
    rows = []
    for name, (gc, gn) in groups.items():
        c = [x for x in full_cat if x not in gc]
        n = [x for x in full_num if x not in gn]
        s = pooled(forward_chain(dev, lambda tr, te, c=c, n=n: fit_predict(lr, c, n, tr, te)))
        rows.append({"variable": name, "pr_auc_drop": full["pr_auc"] - s["pr_auc"],
                     "roc_auc_drop": full["roc_auc"] - s["roc_auc"]})
    return pd.DataFrame(rows).sort_values("pr_auc_drop", ascending=False)


def variable_rates(dev):
    """Plain no-show rates for the main variables on the learning parties.

    Args:
        dev (pandas.DataFrame): Tickets of the learning parties with features.

    Returns:
        pandas.DataFrame: Variable, value, tickets and no-show rate.
    """
    lead = pd.cut(dev["lead_days"], [-2, 0, 2, 7, 14, 30, 400],
                  labels=["on party day/night", "1-2 days", "3-7 days", "8-14 days",
                          "15-30 days", "over 30 days"])
    frames = []
    for name, col in [("ticket type", dev["tgroup"]), ("buyer history", dev["history"]),
                      ("days before party", lead)]:
        t = dev.groupby(col, observed=True)["y_noshow"].agg(tickets="size", noshow_rate="mean").reset_index()
        t.columns = ["value", "tickets", "noshow_rate"]
        frames.append(t.assign(variable=name))
    return pd.concat(frames)[["variable", "value", "tickets", "noshow_rate"]]


def party_swings(df):
    """Predicted vs actual no-shows per party with the chance-only range.

    Learning parties from 3 on: predicted from earlier parties. Test parties:
    predicted from all learning parties. The range is +/- 2 standard
    deviations if every ticket were an independent coin flip with the
    model's probability.

    Args:
        df (pandas.DataFrame): All tickets with features.

    Returns:
        pandas.DataFrame: One row per party.
    """
    cat, num = feature_sets()[MAIN_FEATURES]
    lr = MODELS["Logistic regression"]
    dev = forward_chain(df[df["party"].isin(TRAIN_PARTIES)],
                        lambda tr, te: fit_predict(lr, cat, num, tr, te))
    train = df[df["party"].isin(TRAIN_PARTIES)]
    test = df[df["party"].isin(TEST_PARTIES)]
    test = test.assign(p=fit_predict(lr, cat, num, train, test))
    rows = []
    for party, g in pd.concat([dev, test]).groupby("party"):
        sd = float(np.sqrt((g["p"] * (1 - g["p"])).sum()))
        pred, actual = g["p"].sum(), int(g["y_noshow"].sum())
        whole_order = g[g["y_noshow"] == 1].groupby("order_no")["y_noshow"].size()
        order_sizes = g.groupby("order_no").size()
        all_missing = [o for o in whole_order.index if whole_order[o] == order_sizes[o] and order_sizes[o] > 1]
        rows.append({
            "party": party, "weekday": pd.to_datetime(g["event_date"].iloc[0]).day_name(),
            "tickets": len(g), "predicted": pred, "actual": actual, "error": actual - pred,
            "chance_low": pred - 2 * sd, "chance_high": pred + 2 * sd,
            "inside_chance_range": pred - 2 * sd <= actual <= pred + 2 * sd,
            "noshows_from_groups_where_nobody_came": int(sum(order_sizes[o] for o in all_missing)),
        })
    return pd.DataFrame(rows)


def weather_by_party(df):
    """Party-level view of weather: is a cold or wet night linked to more no-shows?

    Weather has one value per party, so this is a table of 8 rows (one per
    night), with correlations computed with and without party 8.

    Args:
        df (pandas.DataFrame): All tickets with features.

    Returns:
        pandas.DataFrame: One row per party plus correlation rows.
    """
    t = (df.groupby("party")
           .agg(noshow_rate=("y_noshow", "mean"), tickets=("y_noshow", "size"),
                temp_evening_c=("temp_evening_c", "first"), rain_23_01=("rain_23_01", "first"),
                precip_23_01_mm=("precip_23_01_mm", "first"))
           .reset_index())
    corr = []
    for label, sub in [("correlation, all parties", t), ("correlation, without party 8", t[t["party"] != 8])]:
        corr.append({"party": label,
                     "temp_evening_c": sub["noshow_rate"].corr(sub["temp_evening_c"]),
                     "rain_23_01": sub["noshow_rate"].corr(sub["rain_23_01"])})
    return pd.concat([t, pd.DataFrame(corr)], ignore_index=True)


def gender_rates(dev):
    """No-show rate by buyer gender within each ticket type (learning parties).

    Args:
        dev (pandas.DataFrame): Tickets of the learning parties with features.

    Returns:
        pandas.DataFrame: Ticket type x gender table of rates and counts.
    """
    t = dev.groupby(["tgroup", "gender"])["y_noshow"].agg(tickets="size", noshow_rate="mean")
    return t.reset_index()


def main():
    """Write all explanation tables.

    Returns:
        None.
    """
    df = load()
    dev = df[df["party"].isin(TRAIN_PARTIES)]
    weather_by_party(df).to_csv(TABLES / "weather_by_party.csv", index=False)
    gender_rates(dev).to_csv(TABLES / "gender_rates.csv", index=False)
    dev_selection(dev).to_csv(TABLES / "dev_selection.csv", index=False)
    variable_importance(dev).to_csv(TABLES / "variable_importance.csv", index=False)
    single_variable(dev).to_csv(TABLES / "variable_alone.csv", index=False)
    variable_rates(dev).to_csv(TABLES / "variable_rates.csv", index=False)
    party_swings(df).to_csv(TABLES / "party_swings.csv", index=False)


if __name__ == "__main__":
    main()
