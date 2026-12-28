from __future__ import annotations

import numpy as np
import pandas as pd

from sampling_zoo.core.sampling_strategies.diff_sampler import DifficultyBasedSampler
from sampling_zoo.core.sampling_strategies.feature_sampler import FeatureBasedClusteringSampler
from sampling_zoo.core.sampling_strategies.stratified_sampler import RegressionStratifiedSampler
from sampling_zoo.core.utils.sampling_ensemble import SamplingEnsemble


def _regression_data() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(17)
    features = pd.DataFrame(rng.normal(size=(180, 6)), columns=list("abcdef"))
    target = pd.Series(features["a"] * features["b"] + rng.normal(scale=0.2, size=180))
    return features, target


def test_feature_clustering_honors_requested_kmeans_partition_count() -> None:
    features, target = _regression_data()
    sampler = FeatureBasedClusteringSampler(n_partitions=3, method="kmeans", random_state=9)

    sampler.fit(features, target)

    assert len(sampler.partitions) == 3
    assert sampler.clusterer.n_clusters == 3
    assert sampler.clusterer.random_state == 9


def test_regression_difficulty_produces_requested_number_of_chunks() -> None:
    features, target = _regression_data()
    sampler = DifficultyBasedSampler(n_partitions=4, problem="regression", random_state=9)

    sampler.fit(features, target)

    assert len(sampler.partitions) == 4
    selected = np.concatenate(tuple(sampler.partitions.values()))
    assert len(selected) == len(features)
    assert np.unique(selected).size == len(features)


def test_stratified_integration_does_not_mutate_caller_features() -> None:
    features, target = _regression_data()
    original = features.copy(deep=True)
    ensemble = SamplingEnsemble(
        problem="regression",
        partitioner_config={
            "strategy": "regression_stratified",
            "n_partitions": 3,
            "n_bins": 5,
            "binning_strategy": "quantile",
            "validation_pruning": False,
        },
        model_factory=lambda: None,
        ensemble_method="voting",
        show_progress=False,
    )

    kwargs = ensemble._build_partitioner_kwargs("regression_stratified", random_state=9)
    partitioner = RegressionStratifiedSampler(**kwargs)
    partitions = ensemble._fit_stratified_partitioner(partitioner, features, target)

    pd.testing.assert_frame_equal(features, original)
    assert len(partitions) == 3
    assert all("target" not in chunk["feature"].columns for chunk in partitions.values())


def test_hdbscan_does_not_receive_injected_partition_count() -> None:
    ensemble = SamplingEnsemble(
        problem="regression",
        partitioner_config={
            "strategy": "hdbscan",
            "n_partitions": 7,
            "min_cluster_size": 30,
            "validation_pruning": False,
        },
        model_factory=lambda: None,
        ensemble_method="voting",
        show_progress=False,
    )

    kwargs = ensemble._build_partitioner_kwargs("hdbscan", random_state=11)

    assert "n_partitions" not in kwargs
    assert "validation_pruning" not in kwargs
    assert kwargs["min_cluster_size"] == 30
