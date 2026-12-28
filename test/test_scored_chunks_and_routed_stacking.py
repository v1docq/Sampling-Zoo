import numpy as np
import pandas as pd

from sampling_zoo.core.api.api_main import SamplingStrategyFactory
from sampling_zoo.core.utils.routed_stacking import RoutedStackingEnsemble


def _data(n=3000, clf=False, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=[f"f{i}" for i in range(5)])
    y = X["f0"] * 2 + np.where(X["f1"] > 0, 3.0, -1.0) + rng.normal(scale=0.3, size=n)
    if clf:
        y = (y > np.quantile(y, 0.85)).astype(int)
    return X, pd.Series(y)


def test_scored_chunks_sizes_and_routing():
    for clf in (False, True):
        X, y = _data(clf=clf)
        for base, score in (("random", "auto"), ("local_experts", "auto"), ("random", "balanced")):
            s, parts = SamplingStrategyFactory().fit_transform(
                "scored_chunks", X, y, return_strategy=True,
                strategy_kwargs=dict(base_strategy=base, n_partitions=3, rows_per_partition=300,
                                     score=score, proxy_rows=1000, random_state=0))
            assert len(parts) == 3
            idx = [np.asarray(v) for v in s.partitions.values()]
            assert all(0 < len(i) <= 300 for i in idx)
            R = s.predict_partition_proba(X.iloc[:50])
            assert R.shape == (50, 3) and np.allclose(R.sum(1), 1, atol=1e-5)
        if clf:
            s, _ = SamplingStrategyFactory().fit_transform(
                "scored_chunks", X, y, return_strategy=True,
                strategy_kwargs=dict(base_strategy="random", n_partitions=3, rows_per_partition=300,
                                     score="balanced", proxy_rows=1000, random_state=0))
            share = np.mean([y.to_numpy()[np.asarray(v)].mean() for v in s.partitions.values()])
            assert share > 0.3  # minority class (15 %) is up-weighted


def test_routed_stacking_regression_and_binary():
    rng = np.random.default_rng(0)
    n, K = 400, 3
    y = rng.normal(size=n)
    R = rng.dirichlet(np.ones(K), size=n)
    best = R.argmax(1)
    preds = np.stack([y + rng.normal(scale=np.where(best == k, 0.1, 1.0)) for k in range(K)])
    for method in ("route_temp", "fwls"):
        e = RoutedStackingEnsemble(method=method, task="regression").fit(preds, y, R)
        rmse = np.sqrt(np.mean((e.predict(preds, R) - y) ** 2))
        assert rmse < np.sqrt(np.mean((preds.mean(0) - y) ** 2))
    yb = (y > 0).astype(int)
    pb = np.stack([np.stack([1 - p, p], axis=1) for p in 1 / (1 + np.exp(-3 * preds))])
    out = RoutedStackingEnsemble(method="fwls", task="classification").fit(pb, yb, R).predict(pb, R)
    assert out.shape == (n, 2) and np.allclose(out.sum(1), 1)
    pm = np.concatenate([pb, np.full((K, n, 1), 0.1)], axis=2)
    e = RoutedStackingEnsemble(method="fwls", task="classification").fit(pm, yb, R)
    assert e.fallback_ and e.predict(pm, R).shape == (n, 3)


def test_leverage_subset_guards():
    from sampling_zoo.core.sampling_strategies.pool_samplers import LeverageSubsetSampler

    X, y = _data(n=4000)
    y = y.to_numpy().copy()
    y[:3] = 1e6  # gross target errors
    s = LeverageSubsetSampler(sample_size=500, random_state=0).fit(X, y)
    assert set(s.excluded_) >= {0, 1, 2} and not np.isin([0, 1, 2], s.indices_).any()
    assert len(s.indices_) == 500 and len(np.unique(s.indices_)) == 500
    yd = (np.arange(4000) % 3 == 0).astype(float) * 100  # discrete target: shares preserved in expectation
    s2 = LeverageSubsetSampler(sample_size=1000, random_state=0).fit(X, yd)
    assert abs(np.mean(yd[s2.indices_] > 0) - 1 / 3) < 0.06
    idx = SamplingStrategyFactory().fit_transform("leverage_subset", X, pd.Series(y),
                                                  strategy_kwargs={"sample_size": 300, "random_state": 1})
    assert len(idx) == 300
