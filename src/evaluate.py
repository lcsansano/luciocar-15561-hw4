"""Train on the setup's learning parties, test on its test parties, write all tables.

Run:
    .venv/bin/python -m src.evaluate

Outputs (results/tables/):
    test_metrics.csv        rule vs logistic regression vs random forest
    test_metrics_at_50.csv  the same at the default 0.5 cut-off (accuracy trap)
    party_counts.csv        predicted vs actual no-shows per test party
    ablation_test.csv       with/without weather and gender, test parties
    ablation_dev.csv        same comparison inside the learning parties (forward-chaining)
    missed_noshows.csv      10 no-shows the main model missed
    missed_profile.csv      how missed no-shows differ from caught ones
    test_predictions.csv    every test ticket with each model's probability
    summary.json            headline numbers used by the webpage
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, precision_score, recall_score, roc_auc_score)

from src.config import PROCESSED_CSV, SEED, SETUP, SETUPS, TABLES, TEST_PARTIES, TRAIN_PARTIES
from src.features import LEAKAGE_COLUMNS, build_features, feature_sets
from src.models import TicketTypeRule, logistic_regression, random_forest

# Weather dropped: it made party counts worse on parties 1-6 (ablation_dev.csv).
# Sell-out timing added: best logistic variant on the learning parties.
# Gender dropped: guessed from the buyer's first name, describes the buyer not
# the guest, and skews who gets flagged (fairness_gender.csv).
MAIN_FEATURES = "+ sell-out (days sold out)"  # best logistic on learning parties (dev_selection.csv)
MODELS = {
    "Logistic regression": logistic_regression,
    "Random forest": random_forest,
}


def load():
    """Load the public ticket table and add features.

    Returns:
        pandas.DataFrame: One row per ticket with features and ``y_noshow``.
    """
    return build_features(pd.read_csv(PROCESSED_CSV))


def split(df, train_parties, test_parties):
    """Split tickets by party (never randomly by ticket).

    Args:
        df (pandas.DataFrame): Tickets with a ``party`` column.
        train_parties (list[int]): Parties to learn from.
        test_parties (list[int]): Parties to evaluate on.

    Returns:
        tuple[pandas.DataFrame, pandas.DataFrame]: Train and test tickets.

    Raises:
        ValueError: If a party is in both lists.
    """
    if set(train_parties) & set(test_parties):
        raise ValueError("A party cannot be in both the training and the test set.")
    return df[df["party"].isin(train_parties)], df[df["party"].isin(test_parties)]


def scores(y, p, threshold):
    """Compute all metrics for one model's predictions.

    Args:
        y (array-like): True labels (1 = no-show).
        p (array-like): Predicted no-show probabilities.
        threshold (float): Probability at or above which a ticket is
            flagged as a likely no-show.

    Returns:
        dict[str, float]: Accuracy, precision, recall, F1, flagged share,
            ROC-AUC, PR-AUC, Brier score, predicted and actual counts.
    """
    y, p = np.asarray(y), np.asarray(p)
    flag = (p >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y, flag),
        "precision": precision_score(y, flag, zero_division=0),
        "recall": recall_score(y, flag, zero_division=0),
        "f1": f1_score(y, flag, zero_division=0),
        "flagged_share": flag.mean(),
        "roc_auc": roc_auc_score(y, p) if p.std() > 0 else 0.5,
        "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "predicted_noshows": p.sum(),
        "actual_noshows": int(y.sum()),
    }


def top_share_scores(y, p, share=0.10):
    """Precision and recall when every model may flag the same number of tickets.

    Ties (the rule gives whole ticket types the same score) are broken
    at random with a fixed seed.

    Args:
        y (array-like): True labels (1 = no-show).
        p (array-like): Predicted no-show probabilities.
        share (float): Fraction of tickets flagged, e.g. 0.10.

    Returns:
        dict[str, float]: Precision and recall within the flagged tickets.
    """
    y, p = np.asarray(y), np.asarray(p)
    jitter = np.random.default_rng(SEED).random(len(p)) * 1e-9
    k = int(round(share * len(p)))
    flagged = np.argsort(-(p + jitter))[:k]
    hits = y[flagged].sum()
    return {"precision_top10": hits / k, "recall_top10": hits / max(y.sum(), 1)}


def party_count_error(test, p):
    """Mean absolute error of the predicted no-show count, party by party.

    Args:
        test (pandas.DataFrame): Test tickets with ``party`` and ``y_noshow``.
        p (array-like): Predicted no-show probabilities, same order.

    Returns:
        float: Average over parties of |predicted count - actual count|.
    """
    g = test.assign(p=np.asarray(p)).groupby("party")
    return float((g["p"].sum() - g["y_noshow"].sum()).abs().mean())


def fit_predict(make, cat, num, train, test):
    """Fit one model on the training tickets and predict the test tickets.

    Args:
        make (callable): Model factory taking (cat, num).
        cat (list[str]): Categorical feature columns.
        num (list[str]): Numeric feature columns.
        train (pandas.DataFrame): Training tickets.
        test (pandas.DataFrame): Test tickets.

    Returns:
        numpy.ndarray: Predicted no-show probability per test ticket.
    """
    cols = cat + num
    assert not LEAKAGE_COLUMNS & set(cols), "leakage column used as a feature"
    model = make(cat, num).fit(train[cols], train["y_noshow"])
    return model.predict_proba(test[cols])[:, 1]


def ablation(df, train_parties, test_parties, threshold):
    """Compare both models on every feature set for one split.

    Args:
        df (pandas.DataFrame): Tickets with features.
        train_parties (list[int]): Parties to learn from.
        test_parties (list[int]): Parties to evaluate on.
        threshold (float): Flagging cut-off.

    Returns:
        list[dict]: One row per (model, feature set).
    """
    train, test = split(df, train_parties, test_parties)
    rows = []
    for fs_name, (cat, num) in feature_sets().items():
        for m_name, make in MODELS.items():
            p = fit_predict(make, cat, num, train, test)
            per_party = test.assign(p=p).groupby("party")["p"].sum()
            rows.append({"model": m_name, "features": fs_name,
                         **scores(test["y_noshow"], p, threshold),
                         **top_share_scores(test["y_noshow"], p),
                         "party_count_error": party_count_error(test, p),
                         **{f"predicted_party_{k}": v for k, v in per_party.items()}})
    return rows


def main():
    """Run the full evaluation and write all tables.

    Returns:
        None.
    """
    TABLES.mkdir(parents=True, exist_ok=True)
    df = load()
    train, test = split(df, TRAIN_PARTIES, TEST_PARTIES)
    base_rate = train["y_noshow"].mean()
    threshold = base_rate  # flag tickets with above-average risk
    y = test["y_noshow"]

    # --- 1. Development check on parties 1-6 only (forward-chaining) -----
    dev = []
    for k in [p for p in TRAIN_PARTIES if p >= 3]:
        earlier = [p for p in TRAIN_PARTIES if p < k]
        t = df[df["party"].isin(earlier)]["y_noshow"].mean()
        dev += [{"test_party": k, **r} for r in ablation(df, earlier, [k], t)]
    dev = pd.DataFrame(dev)
    dev_summary = (dev.groupby(["model", "features"], sort=False)
                      [["roc_auc", "pr_auc", "brier", "precision_top10", "recall_top10",
                        "party_count_error"]].mean().reset_index())
    dev_summary.to_csv(TABLES / "ablation_dev.csv", index=False)

    # --- 2. Final test: rule vs models on parties 7-8 --------------------
    cat, num = feature_sets()[MAIN_FEATURES]
    preds = {
        "Always 'shows up' (no model)": np.zeros(len(test)),  # top-10% = random pick
        # The organizer's own rule of thumb: about 10% of tickets don't come.
        "Assume 10% no-shows (organizer's rule)": np.full(len(test), 0.10),
        "Average rate per ticket type (non-AI)":
            TicketTypeRule().fit(train, train["y_noshow"]).predict_proba(test)[:, 1],
    }
    for name, make in MODELS.items():
        preds[name] = fit_predict(make, cat, num, train, test)

    metrics = pd.DataFrame([{"model": k, **scores(y, p, threshold), **top_share_scores(y, p),
                             "party_count_error": party_count_error(test, p)}
                            for k, p in preds.items()])
    metrics.to_csv(TABLES / "test_metrics.csv", index=False)
    at50 = pd.DataFrame([{"model": k, **scores(y, p, 0.5)} for k, p in preds.items()])
    at50.to_csv(TABLES / "test_metrics_at_50.csv", index=False)

    counts = []
    for party, g in test.groupby("party"):
        row = {"party": party, "tickets": len(g), "actual_noshows": int(g["y_noshow"].sum())}
        for k, p in preds.items():
            row[k] = float(p[test["party"].to_numpy() == party].sum())
        counts.append(row)
    pd.DataFrame(counts).to_csv(TABLES / "party_counts.csv", index=False)

    out = test[["party", "ticket_group", "tgroup", "gender", "history", "lead_days",
                "order_size", "price_chf", "y_noshow"]].copy()
    for k, p in preds.items():
        out[k] = p
    out.to_csv(TABLES / "test_predictions.csv", index=False)

    # --- 3. Ablation on the test parties --------------------------------
    abl = pd.DataFrame(ablation(df, TRAIN_PARTIES, TEST_PARTIES, threshold))
    abl.to_csv(TABLES / "ablation_test.csv", index=False)

    # --- 4. Does it work for everyone? Results by buyer gender ----------
    fair = []
    for fs_name in ["without weather", "without weather and gender"]:
        c, n = feature_sets()[fs_name]
        p = fit_predict(logistic_regression, c, n, train, test)
        tg = test.assign(p=p, flag=(p >= threshold).astype(int))
        for gender, g in tg.groupby("gender"):
            ns = g[g["y_noshow"] == 1]
            fair.append({"features": fs_name, "gender": gender, "tickets": len(g),
                         "actual_rate": g["y_noshow"].mean(), "mean_predicted": g["p"].mean(),
                         "flagged_share": g["flag"].mean(),
                         "recall": ns["flag"].mean() if len(ns) else np.nan})
    pd.DataFrame(fair).to_csv(TABLES / "fairness_gender.csv", index=False)

    # --- 5. No-shows the main model missed ------------------------------
    main_p = preds["Logistic regression"]
    t = test.assign(p=main_p)
    missed = t[(t["y_noshow"] == 1) & (t["p"] < threshold)]
    caught = t[(t["y_noshow"] == 1) & (t["p"] >= threshold)]
    show_cols = ["party", "ticket_group", "price_chf", "gender", "history",
                 "lead_days", "order_size", "p"]
    missed.sample(min(10, len(missed)), random_state=SEED)[show_cols].sort_values("p") \
          .to_csv(TABLES / "missed_noshows.csv", index=False)

    def profile(frame):
        return {
            "tickets": len(frame),
            f"share_party_{TEST_PARTIES[-1]}": (frame["party"] == TEST_PARTIES[-1]).mean(),
            "share_regular_or_restock": frame["tgroup"].isin(["Regular", "Restock / last tickets"]).mean(),
            "share_new_buyer": (frame["history"] == "new buyer").mean(),
            "share_female": (frame["gender"] == "female").mean(),
            "median_lead_days": frame["lead_days"].median(),
            "share_bought_last_7_days": (frame["lead_days"] <= 7).mean(),
            "share_single_ticket_order": (frame["order_size"] == 1).mean(),
            "mean_predicted_risk": frame["p"].mean(),
        }
    pd.DataFrame({"missed no-shows": profile(missed), "caught no-shows": profile(caught),
                  "all test tickets": profile(t)}).to_csv(TABLES / "missed_profile.csv")

    summary = {
        "setup": SETUP, "setup_label": SETUPS[SETUP]["label"],
        "train_parties": TRAIN_PARTIES, "test_parties": TEST_PARTIES,
        "train_tickets": len(train), "test_tickets": len(test),
        "train_noshow_rate": base_rate, "test_noshow_rate": float(y.mean()),
        "threshold": threshold, "main_features": MAIN_FEATURES,
    }
    (TABLES / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
