import numpy as np

from src.analysis import tier1


def test_concentration_measures():
    assert abs(tier1.hhi([1, 1, 1, 1]) - 0.25) < 1e-9          # four equal brands: HHI 1/4
    assert abs(tier1.hhi([10]) - 1.0) < 1e-9                    # one brand takes everything
    assert abs(tier1.gini([5, 5, 5, 5])) < 1e-9                 # perfectly even
    assert tier1.gini([0, 0, 0, 100]) > 0.7                     # almost everything with one


def test_divergence_between_distributions():
    p = np.array([0.5, 0.5, 0, 0]); q = np.array([0, 0, 0.5, 0.5])
    assert tier1.jsd(p, p) < 1e-12
    assert abs(tier1.jsd(p, q) - 1.0) < 1e-9                    # nothing in common = 1


def test_adjusted_mutual_information_finds_a_real_link_and_ignores_noise():
    rng = np.random.default_rng(1)
    n = 4000
    factor = rng.integers(0, 4, n)
    target_linked = np.where(rng.random(n) < 0.8, factor, rng.integers(0, 4, n))     # the answer follows the factor 80% of the time
    target_noise = rng.integers(0, 4, n)
    linked, p1 = tier1.adjusted_nmi(factor, target_linked, reps=100)
    noise, p2 = tier1.adjusted_nmi(factor, target_noise, reps=100)
    assert linked > 0.3 and p1 < 0.05
    assert abs(noise) < 0.01 and p2 > 0.05                                              # chance is corrected to about zero


def test_log_odds_prefers_the_words_each_side_uses_more():
    from collections import Counter
    a = Counter({"free": 120, "budget": 80, "enterprise": 2})
    b = Counter({"free": 5, "budget": 80, "enterprise": 100})
    t = tier1._log_odds(a, b).set_index("word")
    assert t.loc["free", "z"] > 0 > t.loc["enterprise", "z"] and abs(t.loc["budget", "z"]) < 1
