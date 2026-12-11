"""The non-AI rule and the two machine learning models."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import SEED


class TicketTypeRule:
    """Non-AI baseline: a ticket's risk = its ticket type's past no-show rate.

    This is what an organizer could do in a spreadsheet: look up how many
    Early Bird, Regular, ... tickets were no-shows at past parties. A ticket
    type never seen before gets the overall past rate.
    """

    def fit(self, X, y):
        """Learn the no-show rate of each ticket type.

        Args:
            X (pandas.DataFrame): Training tickets with a ``tgroup`` column.
            y (pandas.Series): 1 = no-show, 0 = showed up.

        Returns:
            TicketTypeRule: The fitted rule (self).
        """
        self.overall_ = float(np.mean(y))
        self.rates_ = y.groupby(X["tgroup"].values).mean().to_dict()
        return self

    def predict_proba(self, X):
        """Look up each ticket's no-show probability.

        Args:
            X (pandas.DataFrame): Tickets with a ``tgroup`` column.

        Returns:
            numpy.ndarray: Shape (n, 2): [P(show), P(no-show)] per ticket.
        """
        p = X["tgroup"].map(self.rates_).fillna(self.overall_).to_numpy(dtype=float)
        return np.column_stack([1 - p, p])


def _preprocess(cat, num, dense=False):
    """One-hot encode categories and clean numeric columns.

    Args:
        cat (list[str]): Categorical columns.
        num (list[str]): Numeric columns.
        dense (bool): Return a dense matrix (needed by the random forest).

    Returns:
        sklearn.compose.ColumnTransformer: The preprocessing step.
    """
    onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    return ColumnTransformer([("cat", onehot, cat), ("num", numeric, num)])


def logistic_regression(cat, num):
    """Regularized logistic regression (strength chosen on parties 1-6).

    ``alpha=10`` is the same as the older ``C=0.1`` setting: strong
    shrinkage, which kept the model stable on the small early parties.

    Args:
        cat (list[str]): Categorical feature columns.
        num (list[str]): Numeric feature columns.

    Returns:
        sklearn.pipeline.Pipeline: Unfitted model.
    """
    return make_pipeline(_preprocess(cat, num),
                         LogisticRegression(alpha=10.0, max_iter=2000))


def random_forest(cat, num):
    """Random forest of 500 trees, each leaf holding at least 25 tickets.

    Args:
        cat (list[str]): Categorical feature columns.
        num (list[str]): Numeric feature columns.

    Returns:
        sklearn.pipeline.Pipeline: Unfitted model.
    """
    forest = RandomForestClassifier(n_estimators=500, min_samples_leaf=25,
                                    max_features="sqrt", random_state=SEED, n_jobs=1)  # 1 thread: bit-identical reruns
    return make_pipeline(_preprocess(cat, num, dense=True), forest)
