"""Score-driven row selection inside the chunks of any chunking strategy.

``ScoredChunkSampler`` first builds partitions with a base chunking strategy (random, local_experts,
rmt_contraction, ...) on the full data, then keeps ``rows_per_partition`` rows inside every partition,
sampled with probability

    p_i ∝ λ / n_p + (1 - λ) · s_i / Σ s          (λ = ``uniform_mix``)

after dropping the hardest ``noise_quantile`` share of rows as probable label noise (per class for
classification).  Row scores ``s``:

* ``'leverage'``   — row leverage in the standardized geometry (= ``TensorEnergySampler`` mode-0
  probabilities); good for regression;
* ``'difficulty'`` — out-of-fold proxy difficulty (as in ``DifficultySubsetSampler``); good for
  classification with LightGBM;
* ``'balanced'``   — 1 / n_class(y_i), i.e. class-balanced chunks (balanced bagging when the base is
  ``'random'``); uniform for regression;
* ``'uniform'``    — plain random subsample of every chunk (control);
* ``'auto'``       — leverage (λ=0, no noise removal) for regression; difficulty (λ=0.6, 5 % noise,
  per class) for classification.  These are the settings that worked in the strategy-pool study.

Partitions are never dropped (a partition whose rows are all filtered keeps its first rows), so routing
columns from ``predict_partition_proba`` stay aligned with the experts.
"""
from __future__ import annotations

import inspect
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .base_sampler import BaseSampler
from .pool_samplers import (ArrayLike, DifficultySubsetSampler, _GeometryMixin, _RobustGeometry, _as_int_budget,
                            noise_keep_mask, row_leverage)

_AUTO = {
    "regression": {"score": "leverage", "uniform_mix": 0.0, "noise_quantile": 0.0},
    "classification": {"score": "difficulty", "uniform_mix": 0.6, "noise_quantile": 0.05},
}
_DEFAULTS = {  # used when uniform_mix / noise_quantile are not given explicitly
    "leverage": {"uniform_mix": 0.0, "noise_quantile": 0.0},
    "difficulty": {"uniform_mix": 0.6, "noise_quantile": 0.05},
    "balanced": {"uniform_mix": 0.0, "noise_quantile": 0.05},
    "uniform": {"uniform_mix": 1.0, "noise_quantile": 0.0},
}


def _is_classification(y: np.ndarray) -> bool:
    return not (y.dtype.kind in "fc" and len(np.unique(y[: min(len(y), 5000)])) > 20)


class ScoredChunkSampler(_GeometryMixin):
    """Chunking strategy + score-driven row selection inside every chunk (see module docstring).

    Args:
        base_strategy: name of a chunking strategy in ``SamplingStrategyFactory``.
        base_params: kwargs of the base strategy (``n_partitions`` and ``random_state`` are filled in
            when the base accepts them and they are not given).
        n_partitions: number of chunks requested from the base strategy.
        rows_per_partition: rows kept per chunk (int) or share of the chunk (float in (0, 1]);
            ``None`` keeps chunk sizes and only removes noise.
        score: ``'auto' | 'leverage' | 'difficulty' | 'balanced' | 'uniform'``.
        uniform_mix, noise_quantile: override the per-score defaults.
        noise_per_class: per-class noise threshold for classification.
        proxy_rows: training rows of the difficulty proxy (LightGBM).
        gross_outlier_factor: regression only — rows with |y − med| > k·|q0.001/0.999 − med| are never
            selected (gross target errors); ``None`` disables.
    """

    def __init__(self, base_strategy: str = "random", base_params: Optional[Dict[str, Any]] = None,
                 n_partitions: int = 4, rows_per_partition: Optional[Union[int, float]] = None,
                 score: str = "auto", uniform_mix: Optional[float] = None,
                 noise_quantile: Optional[float] = None, noise_per_class: bool = True,
                 proxy_rows: int = 20_000, gross_outlier_factor: Optional[float] = 3.0,
                 max_geometry_dim: Optional[int] = None, random_state: int = 42):
        BaseSampler.__init__(self, random_state=random_state)
        self._init_geometry(max_geometry_dim, 50_000)
        self.base_strategy = base_strategy
        self.base_params = dict(base_params or {})
        self.n_partitions = self._validate_positive_int("n_partitions", n_partitions)
        self.rows_per_partition = rows_per_partition
        self.score = self._validate_choice("score", score, ("auto", "leverage", "difficulty", "balanced", "uniform"))
        self.uniform_mix = uniform_mix
        self.noise_quantile = noise_quantile
        self.noise_per_class = bool(noise_per_class)
        self.proxy_rows = int(proxy_rows)
        self.gross_outlier_factor = gross_outlier_factor
        self.partitions: Dict[str, np.ndarray] = {}
        self.base_: Optional[BaseSampler] = None

    # ------------------------------------------------------------------ base partitions
    def _fit_base(self, data: pd.DataFrame, target: Optional[pd.Series]) -> List[np.ndarray]:
        from sampling_zoo.core.api.api_main import SamplingStrategyFactory

        factory = SamplingStrategyFactory()
        if not factory.is_chunking_strategy(self.base_strategy):
            raise ValueError(f"base_strategy must be a chunking strategy, got {self.base_strategy!r}")
        cls = factory.strategy_map[self.base_strategy]
        accepted = inspect.signature(cls.__init__).parameters
        kw = dict(self.base_params)
        if "n_partitions" in accepted:
            kw.setdefault("n_partitions", self.n_partitions)
        if "random_state" in accepted:
            kw.setdefault("random_state", self.random_state)
        self.base_ = factory.create_and_fit(self.base_strategy, data, target, strategy_kwargs=kw)
        raw = self.base_.partitions if getattr(self.base_, "partitions", None) else self.base_.get_partitions()
        self.base_names_ = list(raw.keys())
        parts = []
        for v in raw.values():
            if isinstance(v, dict) and "feature" in v:
                v = v["feature"].index.to_numpy()
            parts.append(np.asarray(v, dtype=np.int64))
        return parts

    # ------------------------------------------------------------------ scores
    def _difficulty(self, data: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        s = DifficultySubsetSampler(sample_size=1, proxy_rows=self.proxy_rows, random_state=self.random_state)
        return s.fit(data, pd.Series(y)).difficulty_

    @staticmethod
    def _leverage(data: pd.DataFrame) -> np.ndarray:
        # same robust geometry / leverage as LeverageSubsetSampler
        return row_leverage(_RobustGeometry().fit(data).transform(data))

    @staticmethod
    def _gross_outlier_keep(y: np.ndarray, k: float) -> np.ndarray:
        yf = y.astype(np.float64)
        med = np.median(yf)
        lo, hi = np.quantile(yf, [0.001, 0.999])
        return (yf - med <= k * max(hi - med, 1e-12)) & (med - yf <= k * max(med - lo, 1e-12))

    def _resolve(self, is_clf: bool) -> Dict[str, Any]:
        spec = dict(_AUTO["classification" if is_clf else "regression"]) if self.score == "auto" \
            else {"score": self.score, **_DEFAULTS[self.score]}
        if spec["score"] == "balanced" and not is_clf:  # regression: plain random rows (noise removal hurt: −4.5 %)
            spec.update(score="uniform", uniform_mix=1.0, noise_quantile=0.0)
        if self.uniform_mix is not None:
            spec["uniform_mix"] = float(self.uniform_mix)
        if self.noise_quantile is not None:
            spec["noise_quantile"] = float(self.noise_quantile)
        return spec

    # ------------------------------------------------------------------ fit
    def fit(self, data: ArrayLike, target=None, **kwargs) -> "ScoredChunkSampler":
        if target is None:
            raise ValueError("ScoredChunkSampler requires target")
        frame = self._frame(data)
        if isinstance(frame, pd.DataFrame):
            frame = frame.reset_index(drop=True)
        y = np.asarray(target)
        n = len(frame)
        parts = self._fit_base(frame, pd.Series(y))
        is_clf = _is_classification(y)
        spec = self._resolve(is_clf)
        self.spec_ = spec
        score = spec["score"]
        nq = spec["noise_quantile"]

        d_noise = self._difficulty(frame, y) if nq > 0 else None
        if score == "difficulty":
            s = d_noise if d_noise is not None else self._difficulty(frame, y)
        elif score == "leverage":
            s = self._leverage(frame)
        elif score == "balanced" and is_clf:
            _, inv, cnt = np.unique(y, return_inverse=True, return_counts=True)
            s = 1.0 / cnt[inv]
        else:
            s = np.ones(n)
        keep_all = (noise_keep_mask(d_noise, y if is_clf else None, nq, self.noise_per_class)
                    if d_noise is not None else np.ones(n, dtype=bool))
        if not is_clf and self.gross_outlier_factor is not None:  # gross target errors (see LeverageSubsetSampler)
            keep_all &= self._gross_outlier_keep(y, float(self.gross_outlier_factor))

        rng = self._rng(31)
        mix = float(spec["uniform_mix"])
        self.partitions = {}
        for name, p in zip(self.base_names_, parts):
            rows = _as_int_budget(self.rows_per_partition, len(p)) if self.rows_per_partition is not None else len(p)
            keep = keep_all[p]
            if keep.sum() == 0:
                chosen = p[: max(1, min(len(p), rows))]
            elif keep.sum() <= rows:
                chosen = p[keep]
            else:
                sc = np.where(keep, np.maximum(s[p], 0.0), 0.0)
                u = keep / keep.sum()
                pr = mix * u + (1 - mix) * (sc / sc.sum() if sc.sum() > 0 else u)
                chosen = rng.choice(p, size=rows, replace=False, p=pr / pr.sum())
            self.partitions[str(name)] = np.sort(chosen)
        return self

    # ------------------------------------------------------------------ routing (delegated to the base)
    def predict_partition_proba(self, X: ArrayLike) -> np.ndarray:
        if self.base_ is not None and hasattr(self.base_, "predict_partition_proba"):
            w = np.asarray(self.base_.predict_partition_proba(self._frame(X)), dtype=np.float32)
            if w.shape[1] == len(self.partitions):
                return w
        return np.full((len(X), len(self.partitions)), 1.0 / max(len(self.partitions), 1), dtype=np.float32)

    def predict_partitions(self, X: ArrayLike) -> np.ndarray:
        return self.predict_partition_proba(X).argmax(axis=1)

    def get_partitions(self, data: Optional[ArrayLike] = None, target=None) -> Dict[Any, Any]:
        return self._get_partitions_default(data=data, target=target)
