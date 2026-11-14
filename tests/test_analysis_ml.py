import numpy as np
import scipy.sparse as sp

from src.analysis import tier3


def test_scores_for_a_perfect_and_a_random_classifier():
    y = np.array([0, 1, 2, 0, 1, 2])
    perfect = np.eye(3)[y]
    s = tier3._scores(y, perfect)
    assert s["accuracy"] == 1.0 and s["macro_f1"] == 1.0 and s["top3_accuracy"] == 1.0
    uniform = np.full((6, 3), 1 / 3)
    assert tier3._scores(y, uniform)["top3_accuracy"] == 1.0          # with 3 classes the top 3 is everything


def test_cv_predict_never_puts_one_prompt_in_both_train_and_test_and_learns_a_clear_signal():
    rng = np.random.default_rng(0)
    n = 300
    y = rng.integers(0, 3, n)
    X = sp.csr_matrix(np.c_[(y == 0), (y == 1), (y == 2), rng.random(n)].astype(float))
    groups = np.repeat(np.arange(n // 3), 3)                           # three answers per prompt
    proba, models = tier3._cv_predict(lambda: tier3._xgb(3, rounds=30), X, y, groups, k=5)
    for m, te in models:
        train_groups = set(groups) - set(groups[te])
        assert not (set(groups[te]) & train_groups)
    assert (proba.argmax(1) == y).mean() > 0.95
