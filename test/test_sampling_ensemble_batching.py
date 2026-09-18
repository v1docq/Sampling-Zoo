from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sampling_zoo.core.utils.sampling_ensemble import SamplingEnsemble


class _IdentityRegressor:
    def predict(self, features):
        return np.asarray(features.iloc[:, 0])


class _CountingRegressor:
    calls = 0

    def __init__(self, offset: float):
        self.offset = float(offset)

    def predict(self, features):
        type(self).calls += 1
        return np.asarray(features.iloc[:, 0], dtype=float) + self.offset


def test_conservative_pruning_keeps_full_ensemble_for_tiny_gain(monkeypatch) -> None:
    ensemble = SamplingEnsemble(
        problem="regression",
        partitioner_config={
            "strategy": "rmt_contraction",
            "validation_pruning_min_relative_improvement": 0.005,
        },
        model_factory=lambda: object(),
        ensemble_method="voting",
        show_progress=False,
    )
    full_models = [
        {"name": "chunk_0", "data_size": 10},
        {"name": "chunk_1", "data_size": 10},
    ]
    ensemble.models = full_models.copy()

    def evaluate(_X_val, _y_val):
        return {"rmse": 1.0 if len(ensemble.models) == 2 else 0.999}

    def select(**_kwargs):
        ensemble.models = [full_models[0]]
        return [0], 0.999

    monkeypatch.setattr(ensemble, "_evaluate_current_ensemble", evaluate)
    monkeypatch.setattr(ensemble, "select_best_models_forward", select)
    monkeypatch.setattr(
        ensemble,
        "_build_validation_diagnostics",
        lambda **kwargs: kwargs,
    )

    ensemble._finalize_partition_training(
        partitions={},
        X_val=None,
        y_val=None,
        metric_is_better=lambda current, best: current < best,
        validation_metric="rmse",
    )

    assert len(ensemble.models) == 2
    assert ensemble.validation_diagnostics_["selection_policy"] == (
        "forward_pruning_guard_kept_all_experts"
    )
    assert ensemble.validation_diagnostics_[
        "pruning_relative_improvement"
    ] == pytest.approx(0.001)


def test_internal_batch_inference_uses_requested_batch_size_without_dropping_rows() -> None:
    ensemble = SamplingEnsemble(
        problem="regression",
        model_factory=_IdentityRegressor,
        show_progress=False,
    )
    features = pd.DataFrame({"value": np.arange(25)})

    labels, predictions = ensemble._run_inference(
        _IdentityRegressor(),
        features,
        calculation_mode="batch",
        batch_size=10,
    )

    np.testing.assert_array_equal(labels, np.arange(25))
    np.testing.assert_array_equal(predictions, np.arange(25))


def test_regression_test_predictions_are_reused_across_aggregation_runs() -> None:
    SamplingEnsemble._INFERENCE_PREDICTION_CACHE.clear()
    SamplingEnsemble._INFERENCE_PREDICTION_CACHE_ORDER.clear()
    _CountingRegressor.calls = 0
    features = pd.DataFrame({"value": np.arange(25)})
    config = {"_inference_prediction_cache_key": "shared-test-predictions"}

    first = SamplingEnsemble(
        problem="regression",
        partitioner_config=config,
        model_factory=lambda: _CountingRegressor(0.0),
        ensemble_method="voting",
        show_progress=False,
    )
    first.models = [
        {"name": "chunk_0", "model": _CountingRegressor(1.0)},
        {"name": "chunk_1", "model": _CountingRegressor(3.0)},
    ]
    first_predictions = first.ensemble_predict_batch(features, batch_size=10)

    assert _CountingRegressor.calls == 6
    assert first.inference_prediction_cache_status_ == "miss"

    second = SamplingEnsemble(
        problem="regression",
        partitioner_config=config,
        model_factory=lambda: _CountingRegressor(0.0),
        ensemble_method="voting",
        show_progress=False,
    )
    second.models = [
        {"name": "chunk_0", "model": _CountingRegressor(1.0)},
        {"name": "chunk_1", "model": _CountingRegressor(3.0)},
    ]
    second_predictions = second.ensemble_predict_batch(features, batch_size=10)

    assert _CountingRegressor.calls == 6
    assert second.inference_prediction_cache_status_ == "hit"
    assert second.test_model_predict_calls_ == 0
    assert second.test_model_predict_calls_avoided_ == 6
    np.testing.assert_array_equal(second_predictions, first_predictions)


def test_selection_validation_never_reuses_test_prediction_cache() -> None:
    SamplingEnsemble._INFERENCE_PREDICTION_CACHE.clear()
    SamplingEnsemble._INFERENCE_PREDICTION_CACHE_ORDER.clear()
    _CountingRegressor.calls = 0
    features = pd.DataFrame({"value": np.arange(12)})
    ensemble = SamplingEnsemble(
        problem="regression",
        partitioner_config={"_inference_prediction_cache_key": "test-only"},
        model_factory=lambda: _CountingRegressor(0.0),
        ensemble_method="voting",
        show_progress=False,
    )
    ensemble.models = [
        {"name": "chunk_0", "model": _CountingRegressor(1.0)},
    ]

    test_predictions = ensemble.ensemble_predict_batch(features, batch_size=6)
    calls_after_test = _CountingRegressor.calls
    selection_predictions = ensemble.ensemble_predict_batch(
        features + 100,
        stage="selection_validation",
        batch_size=6,
    )

    assert calls_after_test == 2
    assert _CountingRegressor.calls == 4
    np.testing.assert_array_equal(test_predictions, np.arange(12) + 1)
    np.testing.assert_array_equal(selection_predictions, np.arange(12) + 101)


def test_selection_validation_predictions_have_their_own_reusable_cache() -> None:
    SamplingEnsemble._INFERENCE_PREDICTION_CACHE.clear()
    SamplingEnsemble._INFERENCE_PREDICTION_CACHE_ORDER.clear()
    _CountingRegressor.calls = 0
    features = pd.DataFrame({"value": np.arange(12)})
    config = {
        "_inference_prediction_cache_key": "shared-models-test",
        "_selection_prediction_cache_key": "shared-models-selection",
    }

    first = SamplingEnsemble(
        problem="regression",
        partitioner_config=config,
        model_factory=lambda: _CountingRegressor(0.0),
        ensemble_method="voting",
        show_progress=False,
    )
    first.models = [
        {"name": "chunk_0", "model": _CountingRegressor(1.0)},
        {"name": "chunk_1", "model": _CountingRegressor(3.0)},
    ]
    expected = first.ensemble_predict_batch(
        features,
        stage="selection_validation",
        batch_size=6,
    )
    assert _CountingRegressor.calls == 4
    assert first.selection_prediction_cache_status_ == "miss"

    second = SamplingEnsemble(
        problem="regression",
        partitioner_config=config,
        model_factory=lambda: _CountingRegressor(0.0),
        ensemble_method="voting",
        show_progress=False,
    )
    second.models = [
        {"name": "chunk_0", "model": _CountingRegressor(1.0)},
        {"name": "chunk_1", "model": _CountingRegressor(3.0)},
    ]
    actual = second.ensemble_predict_batch(
        features,
        stage="selection_validation",
        batch_size=6,
    )

    assert _CountingRegressor.calls == 4
    assert second.selection_prediction_cache_status_ == "hit"
    assert second.selection_model_predict_calls_ == 0
    assert second.selection_model_predict_calls_avoided_ == 4
    np.testing.assert_array_equal(actual, expected)
