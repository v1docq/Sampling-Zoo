"""Scalable chunking and subset strategies added during the strategy-pool study.

All samplers share one cheap geometry: median-imputed, standardized numerics + one-hot categoricals
(≤128 levels), optionally projected to ``max_geometry_dim`` with PCA.  Clusterings are fitted on a
bounded subsample and then assigned to all rows, so cost is ~linear in the number of rows.

Chunking samplers (``fit`` → ``partitions`` dict of row indices):
  * ``ClusterStratifiedSampler`` — every chunk is a proportional stratified miniature of the data
    (strata = feature-space micro-clusters × target strata).  Lower variance than random chunks.
  * ``LocalExpertSampler`` — locality-based experts (k-means or shallow supervised tree leaves) with
    optional boundary overlap and a shared random *anchor* subset (GRBCM-style), plus soft routing
    via ``predict_partition_proba``.

Subset samplers (``fit`` → ``sample_indices()``):
  * ``StratifiedSubsetSampler`` — stratified subset with density flattening and class balancing.
  * ``DifficultySubsetSampler`` — out-of-fold proxy difficulty, mixed with uniform sampling.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .base_sampler import BaseSampler

ArrayLike = Union[np.ndarray, pd.DataFrame]


def _as_int_budget(value: Union[int, float, None], n: int) -> Optional[int]:
    """int → rows; float in (0, 1] → fraction of n; None → None."""
    if value is None:
        return None
    if isinstance(value, (float, np.floating)) and 0 < value <= 1:
        return max(1, int(round(float(value) * n)))
    return max(1, min(int(value), n))


class _GeometryMixin(BaseSampler):
    """Shared preprocessing + subsample-fitted clustering helpers."""

    def _init_geometry(self, max_geometry_dim: Optional[int], fit_sample_size: int,
                       max_one_hot_cardinality: int = 128) -> None:
        self.max_geometry_dim = max_geometry_dim
        self.fit_sample_size = int(fit_sample_size)
        self._configure_tabular_preprocessing(include_categorical=True,
                                              max_one_hot_cardinality=max_one_hot_cardinality,
                                              max_encoded_features=None)
        self.projector_ = None

    def _rng(self, salt: int = 0) -> np.random.Generator:
        return np.random.default_rng(None if self.random_state is None else int(self.random_state) + salt)

    @staticmethod
    def _frame(data: ArrayLike) -> ArrayLike:
        if isinstance(data, pd.DataFrame) and not all(isinstance(c, str) for c in data.columns):
            data = data.copy()
            data.columns = [str(c) for c in data.columns]
        return data

    def _fit_geometry(self, data: ArrayLike) -> np.ndarray:
        Z = self._fit_transform_features(self._frame(data)).astype(np.float32)
        if self.max_geometry_dim is not None and Z.shape[1] > self.max_geometry_dim:
            from sklearn.decomposition import PCA

            rng = self._rng(11)
            sub = rng.choice(len(Z), size=min(len(Z), self.fit_sample_size), replace=False)
            self.projector_ = PCA(n_components=self.max_geometry_dim, random_state=self.random_state).fit(Z[sub])
            Z = self.projector_.transform(Z).astype(np.float32)
        return Z

    def transform_embedding(self, X: ArrayLike) -> np.ndarray:
        Z = self._transform_features(self._frame(X)).astype(np.float32)
        if self.projector_ is not None:
            Z = self.projector_.transform(Z).astype(np.float32)
        return Z

    def _kmeans(self, Z: np.ndarray, k: int, salt: int = 0):
        from sklearn.cluster import MiniBatchKMeans

        rng = self._rng(salt)
        sub = rng.choice(len(Z), size=min(len(Z), self.fit_sample_size), replace=False)
        km = MiniBatchKMeans(n_clusters=int(k), random_state=self.random_state, n_init=3,
                             batch_size=4096, max_iter=200).fit(Z[sub])
        return km, km.predict(Z)

    @staticmethod
    def _target_strata(target: Optional[np.ndarray], n_bins: int) -> np.ndarray:
        if target is None:
            return None
        y = np.asarray(target)
        if y.dtype.kind in "fc" and len(np.unique(y[: min(len(y), 5000)])) > 20:
            qs = np.quantile(y, np.linspace(0, 1, n_bins + 1)[1:-1])
            return np.searchsorted(qs, y, side="right")
        _, inv = np.unique(y, return_inverse=True)
        return inv

    def get_partitions(self, data: Optional[ArrayLike] = None, target=None) -> Dict[Any, Any]:
        return self._get_partitions_default(data=data, target=target)


# ============================================================================ chunking

class ClusterStratifiedSampler(_GeometryMixin):
    """Chunks that are stratified miniatures of the full dataset.

    Rows are grouped into strata (``n_strata`` feature-space micro-clusters, optionally crossed with
    ``n_target_bins`` target quantile bins / classes).  Each stratum is shuffled and dealt round-robin
    across ``n_partitions`` chunks (random start offset per stratum to balance chunk sizes).  With
    ``max_partition_size`` each chunk keeps a stratified subsample of that size.

    Hyperparameters worth tuning: ``n_strata`` (8–256), ``use_target`` (bool).
    """

    def __init__(self, n_partitions: int = 4, n_strata: int = 64, use_target: bool = True,
                 n_target_bins: int = 8, max_partition_size: Optional[Union[int, float]] = None,
                 max_geometry_dim: Optional[int] = 32, fit_sample_size: int = 50_000,
                 random_state: int = 42):
        BaseSampler.__init__(self, random_state=random_state)
        self._init_geometry(max_geometry_dim, fit_sample_size)
        self.n_partitions = self._validate_positive_int("n_partitions", n_partitions)
        self.n_strata = self._validate_positive_int("n_strata", n_strata)
        self.use_target = bool(use_target)
        self.n_target_bins = int(n_target_bins)
        self.max_partition_size = max_partition_size
        self.partitions: Dict[str, np.ndarray] = {}

    def fit(self, data: ArrayLike, target=None, **kwargs) -> "ClusterStratifiedSampler":
        n = len(data)
        Z = self._fit_geometry(data)
        k = min(self.n_strata, max(1, n // 20))
        _, clusters = self._kmeans(Z, k) if k > 1 else (None, np.zeros(n, dtype=int))
        strata = clusters.astype(np.int64)
        if self.use_target and target is not None:
            t = self._target_strata(np.asarray(target), self.n_target_bins)
            strata = strata * (int(t.max()) + 1) + t
        self.strata_ = strata
        rng = self._rng(3)
        K = self.n_partitions
        buckets: List[List[np.ndarray]] = [[] for _ in range(K)]
        for s in np.unique(strata):
            rows = rng.permutation(np.where(strata == s)[0])
            offset = int(rng.integers(K))
            for j in range(K):
                buckets[(j + offset) % K].append(rows[j::K])
        cap = _as_int_budget(self.max_partition_size, n)
        self.partitions = {}
        for j in range(K):
            idx = np.concatenate(buckets[j]) if buckets[j] else np.array([], dtype=np.int64)
            if cap is not None and len(idx) > cap:
                idx = _stratified_take(idx, strata[idx], cap, rng)
            self.partitions[f"chunk_{j}"] = np.sort(idx)
        return self


class LocalExpertSampler(_GeometryMixin):
    """Locality-based experts with overlap, a shared anchor and soft routing.

    ``method='kmeans'``: k-means regions in the shared geometry; ``method='tree'``: leaves of a shallow
    decision tree fitted on the target (supervised regions, hard routing).

    * ``overlap`` — each region additionally takes the ``overlap·|region|`` closest outside rows
      (by distance-margin to its centroid), reducing boundary effects.
    * ``anchor_fraction`` — share of every chunk made of one common uniform random anchor set; keeps a
      global view in every expert (GRBCM idea) and makes averaging/routing safer.
    * ``routing_temperature`` — softmax temperature for ``predict_partition_proba`` (kmeans mode).
    """

    def __init__(self, n_partitions: int = 4, method: str = "kmeans", overlap: float = 0.0,
                 anchor_fraction: float = 0.0, routing_temperature: float = 1.0,
                 max_partition_size: Optional[Union[int, float]] = None,
                 min_leaf_fraction: float = 0.25, max_geometry_dim: Optional[int] = 32,
                 fit_sample_size: int = 50_000, random_state: int = 42):
        BaseSampler.__init__(self, random_state=random_state)
        self._init_geometry(max_geometry_dim, fit_sample_size)
        self.n_partitions = self._validate_positive_int("n_partitions", n_partitions)
        self.method = self._validate_choice("method", method, ("kmeans", "tree"))
        self.overlap = float(overlap)
        self.anchor_fraction = float(anchor_fraction)
        if not 0.0 <= self.anchor_fraction < 1.0:
            raise ValueError("anchor_fraction must be in [0, 1)")
        self.routing_temperature = float(routing_temperature)
        self.max_partition_size = max_partition_size
        self.min_leaf_fraction = float(min_leaf_fraction)
        self.partitions: Dict[str, np.ndarray] = {}

    # -- region construction
    def _regions_kmeans(self, Z: np.ndarray) -> np.ndarray:
        km, labels = self._kmeans(Z, self.n_partitions)
        self.centroids_ = km.cluster_centers_.astype(np.float32)
        d2 = self._sq_dist(Z, self.centroids_)
        own = d2[np.arange(len(Z)), labels]
        self.scale_ = float(np.mean(own)) or 1.0
        self._d2_train = d2
        return labels

    def _regions_tree(self, Z: np.ndarray, X_model: np.ndarray, target) -> np.ndarray:
        from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

        y = np.asarray(target)
        is_reg = y.dtype.kind in "fc" and len(np.unique(y[: min(len(y), 5000)])) > 20
        rng = self._rng(5)
        sub = rng.choice(len(Z), size=min(len(Z), self.fit_sample_size), replace=False)
        min_leaf = max(20, int(self.min_leaf_fraction * len(sub) / self.n_partitions))
        cls = DecisionTreeRegressor if is_reg else DecisionTreeClassifier
        self.tree_ = cls(max_leaf_nodes=self.n_partitions, min_samples_leaf=min_leaf,
                         random_state=self.random_state).fit(X_model[sub], y[sub])
        leaves = self.tree_.apply(X_model)
        self.leaf_ids_ = np.unique(self.tree_.apply(X_model[sub]))
        pos = {leaf: i for i, leaf in enumerate(self.leaf_ids_)}
        return np.array([pos.get(l, 0) for l in leaves])

    @staticmethod
    def _sq_dist(Z: np.ndarray, C: np.ndarray) -> np.ndarray:
        zz = (Z.astype(np.float64) ** 2).sum(axis=1, keepdims=True)
        cc = (C.astype(np.float64) ** 2).sum(axis=1)[None, :]
        return np.maximum(zz + cc - 2.0 * Z.astype(np.float64) @ C.T.astype(np.float64), 0.0)

    def fit(self, data: ArrayLike, target=None, **kwargs) -> "LocalExpertSampler":
        n = len(data)
        Z = self._fit_geometry(data)
        if self.method == "tree":
            if target is None:
                raise ValueError("method='tree' requires target")
            labels = self._regions_tree(Z, Z, target)
        else:
            labels = self._regions_kmeans(Z)
        rng = self._rng(7)
        cap = _as_int_budget(self.max_partition_size, n)
        n_regions = len(self.centroids_) if self.method == "kmeans" else len(self.leaf_ids_)
        self.partition_names_ = [f"region_{r}" for r in range(n_regions)]
        regions = [np.where(labels == r)[0] for r in range(n_regions)]
        if self.overlap > 0 and self.method == "kmeans":
            own = self._d2_train[np.arange(n), labels]
            grown = []
            for r, rows in enumerate(regions):
                if len(rows) == 0:
                    grown.append(rows)
                    continue
                extra_n = int(self.overlap * len(rows))
                margin = self._d2_train[:, r] - own
                margin[rows] = np.inf
                extra = np.argpartition(margin, min(extra_n, n - 1))[:extra_n] if extra_n > 0 else np.array([], int)
                grown.append(np.union1d(rows, extra))
            regions = grown
        anchor_n = 0
        if self.anchor_fraction > 0:
            base = cap if cap is not None else int(np.mean([len(r) for r in regions if len(r)]))
            anchor_n = int(round(self.anchor_fraction * base))
        anchor = rng.choice(n, size=min(anchor_n, n), replace=False) if anchor_n else np.array([], dtype=np.int64)
        self.anchor_ = np.sort(anchor)
        self.partitions = {}
        for r, rows in enumerate(regions):
            if len(rows) == 0:
                continue
            local_cap = None if cap is None else max(1, cap - len(anchor))
            if local_cap is not None and len(rows) > local_cap:
                rows = rng.choice(rows, size=local_cap, replace=False)
            self.partitions[f"region_{r}"] = np.sort(np.union1d(rows, anchor))
        self._d2_train = None
        return self

    def predict_partition_proba(self, X: ArrayLike) -> np.ndarray:
        Z = self.transform_embedding(X)
        if self.method == "tree":
            leaves = self.tree_.apply(Z)
            pos = {leaf: i for i, leaf in enumerate(self.leaf_ids_)}
            out = np.zeros((len(Z), len(self.leaf_ids_)), dtype=np.float32)
            out[np.arange(len(Z)), [pos.get(l, 0) for l in leaves]] = 1.0
            return out
        d2 = self._sq_dist(Z, self.centroids_)
        logits = -d2 / (self.scale_ * max(self.routing_temperature, 1e-6))
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(logits)
        return (w / w.sum(axis=1, keepdims=True)).astype(np.float32)

    def predict_partitions(self, X: ArrayLike) -> np.ndarray:
        return self.predict_partition_proba(X).argmax(axis=1)


# ============================================================================ subset

def _allocate(sizes: np.ndarray, budget: int, power: float) -> np.ndarray:
    """Allocate ``budget`` rows over strata ∝ size^(1-power), capped by stratum size.

    Largest-remainder (Hamilton) rounding inside water-filling, so small strata are not
    systematically starved by rounding (power=0 → proportional allocation).
    """
    sizes = np.asarray(sizes, dtype=np.int64)
    alloc = np.zeros_like(sizes)
    remaining = int(min(budget, sizes.sum()))
    while remaining > 0:
        active = alloc < sizes
        if not active.any():
            break
        w = np.where(active, sizes.astype(float) ** (1.0 - power), 0.0)
        quota = remaining * w / w.sum()
        share = np.floor(quota).astype(np.int64)
        leftover = remaining - int(share.sum())
        if leftover > 0:
            frac = np.where(active, quota - share, -1.0)
            share[np.argsort(-frac, kind="stable")[:leftover]] += 1
        share = np.minimum(share, sizes - alloc)
        alloc += share
        given = int(share.sum())
        remaining -= given
        if given == 0:
            break
    return alloc


def _stratified_take(idx: np.ndarray, strata: np.ndarray, budget: int, rng: np.random.Generator,
                     power: float = 0.0) -> np.ndarray:
    labs, inv = np.unique(strata, return_inverse=True)
    sizes = np.bincount(inv)
    alloc = _allocate(sizes, budget, power)
    out = []
    for s, a in enumerate(alloc):
        if a > 0:
            members = idx[inv == s]
            out.append(rng.choice(members, size=int(a), replace=False))
    return np.concatenate(out) if out else np.array([], dtype=np.int64)


class StratifiedSubsetSampler(_GeometryMixin):
    """Single subset with stratified allocation.

    * ``n_strata`` feature-space micro-clusters (1 = no clustering);
    * ``density_power`` β ∈ [0, 1]: allocation ∝ |stratum|^(1-β) (0 = proportional, 1 = equal per stratum);
    * ``class_power`` α ∈ [0, 1] (classification only): class allocation ∝ n_c^(1-α) (1 = balanced);
    * ``use_target`` — for regression, crosses clusters with target quantile bins.
    """

    def __init__(self, sample_size: Union[int, float] = 0.1, n_strata: int = 64, density_power: float = 0.0,
                 class_power: float = 0.0, use_target: bool = True, n_target_bins: int = 8,
                 max_geometry_dim: Optional[int] = 32, fit_sample_size: int = 50_000, random_state: int = 42):
        BaseSampler.__init__(self, random_state=random_state)
        self._init_geometry(max_geometry_dim, fit_sample_size)
        self.sample_size = sample_size
        self.n_strata = int(n_strata)
        self.density_power = float(density_power)
        self.class_power = float(class_power)
        self.use_target = bool(use_target)
        self.n_target_bins = int(n_target_bins)
        self.indices_: Optional[np.ndarray] = None

    def fit(self, data: ArrayLike, target=None, **kwargs) -> "StratifiedSubsetSampler":
        n = len(data)
        budget = _as_int_budget(self.sample_size, n)
        rng = self._rng(13)
        if self.n_strata > 1:
            Z = self._fit_geometry(data)
            _, clusters = self._kmeans(Z, min(self.n_strata, max(1, n // 20)))
        else:
            clusters = np.zeros(n, dtype=np.int64)
        y = None if target is None else np.asarray(target)
        is_clf = y is not None and not (y.dtype.kind in "fc" and len(np.unique(y[: min(n, 5000)])) > 20)
        all_idx = np.arange(n)
        if is_clf and self.class_power > 0:
            _, cls = np.unique(y, return_inverse=True)
            cls_alloc = _allocate(np.bincount(cls), budget, self.class_power)
            parts = []
            for c, a in enumerate(cls_alloc):
                members = all_idx[cls == c]
                if a > 0:
                    parts.append(_stratified_take(members, clusters[members], int(a), rng, self.density_power))
            idx = np.concatenate(parts)
        else:
            strata = clusters.astype(np.int64)
            if self.use_target and y is not None:
                t = self._target_strata(y, self.n_target_bins)
                strata = strata * (int(t.max()) + 1) + t
            idx = _stratified_take(all_idx, strata, budget, rng, self.density_power)
        self.indices_ = np.sort(idx)
        self.partitions = {"subset": self.indices_}
        return self

    def sample_indices(self, replace: bool = False) -> List[int]:
        if self.indices_ is None:
            raise ValueError("Sampler not fitted. Call fit() first.")
        return self.indices_.tolist()


def noise_keep_mask(d: np.ndarray, y: Optional[np.ndarray], noise_quantile: float, per_class: bool = True) -> np.ndarray:
    """Drop the hardest ``noise_quantile`` fraction as likely label noise.  For classification the
    threshold is taken within each class, so rare classes (whose rows are all "hard") are not wiped out."""
    keep = np.ones(len(d), dtype=bool)
    if noise_quantile <= 0:
        return keep
    if y is None or not per_class:
        return d <= np.quantile(d, 1.0 - noise_quantile)
    for c in np.unique(y):
        m = y == c
        keep[m] = d[m] <= np.quantile(d[m], 1.0 - noise_quantile)
    return keep


class DifficultySubsetSampler(_GeometryMixin):
    """Subset driven by out-of-fold proxy difficulty, mixed with uniform sampling.

    Difficulty d_i: classification 1 - p(true class); regression |residual|.  A small LightGBM proxy
    is trained on ``proxy_rows`` rows of one half and scores the other half (and vice versa).

    Sampling probability p_i ∝ λ/n + (1-λ)·s_i/Σs, with s = d (``mode='hard'``), s = 1 - d/max(d)
    (``mode='easy'``) or s = 1/n_class(y_i) (``mode='balanced'``, class-balanced; uniform for regression);
    λ = ``uniform_mix``.  ``noise_quantile`` removes the hardest q-fraction first
    (likely label noise); for classification the threshold is per class (``noise_per_class``).
    """

    def __init__(self, sample_size: Union[int, float] = 0.1, mode: str = "hard", uniform_mix: float = 0.5,
                 noise_quantile: float = 0.0, proxy_rows: int = 20_000, noise_per_class: bool = True,
                 random_state: int = 42):
        BaseSampler.__init__(self, random_state=random_state)
        self._init_geometry(None, 50_000)
        self.sample_size = sample_size
        self.mode = self._validate_choice("mode", mode, ("hard", "easy", "balanced"))
        self.uniform_mix = float(uniform_mix)
        self.noise_quantile = float(noise_quantile)
        self.proxy_rows = int(proxy_rows)
        self.noise_per_class = bool(noise_per_class)
        self.indices_: Optional[np.ndarray] = None

    def _proxy_difficulty(self, X: np.ndarray, y: np.ndarray, is_clf: bool) -> np.ndarray:
        import lightgbm as lgb

        rng = self._rng(17)
        n = len(X)
        halves = rng.permutation(n)
        halves = [halves[: n // 2], halves[n // 2:]]
        d = np.zeros(n, dtype=np.float64)
        params = dict(n_estimators=150, learning_rate=0.1, num_leaves=31, min_child_samples=20,
                      subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
                      random_state=self.random_state, n_jobs=4)
        for a, b in ((0, 1), (1, 0)):
            tr = halves[a]
            if len(tr) > self.proxy_rows:
                tr = rng.choice(tr, size=self.proxy_rows, replace=False)
            if is_clf:
                classes, y_enc = np.unique(y, return_inverse=True)
                m = lgb.LGBMClassifier(**params).fit(X[tr], y_enc[tr])
                proba = m.predict_proba(X[halves[b]])
                col = {c: i for i, c in enumerate(m.classes_)}
                yb = y_enc[halves[b]]
                p_true = np.array([proba[i, col[v]] if v in col else 0.0 for i, v in enumerate(yb)])
                d[halves[b]] = 1.0 - p_true
            else:
                m = lgb.LGBMRegressor(**params).fit(X[tr], y[tr])
                d[halves[b]] = np.abs(m.predict(X[halves[b]]) - y[halves[b]])
        return d

    def fit(self, data: ArrayLike, target=None, **kwargs) -> "DifficultySubsetSampler":
        if target is None:
            raise ValueError("DifficultySubsetSampler requires target")
        n = len(data)
        budget = _as_int_budget(self.sample_size, n)
        X = self._fit_transform_features(self._frame(data)).astype(np.float32)
        y = np.asarray(target)
        is_clf = not (y.dtype.kind in "fc" and len(np.unique(y[: min(n, 5000)])) > 20)
        d = self._proxy_difficulty(X, y, is_clf)
        self.difficulty_ = d
        keep = noise_keep_mask(d, y if is_clf else None, self.noise_quantile, self.noise_per_class)
        if self.mode == "balanced":  # class-balanced (p ∝ 1/n_class); uniform for regression
            if is_clf:
                _, inv, cnt = np.unique(y, return_inverse=True, return_counts=True)
                s = 1.0 / cnt[inv]
            else:
                s = np.ones(n)
        else:
            s = d if self.mode == "hard" else 1.0 - d / (d.max() + 1e-12)
        s = np.where(keep, np.maximum(s, 0.0), 0.0)
        u = keep / keep.sum()
        p = self.uniform_mix * u + (1 - self.uniform_mix) * (s / s.sum() if s.sum() > 0 else u)
        rng = self._rng(19)
        budget = min(budget, int((p > 0).sum()))
        self.indices_ = np.sort(rng.choice(n, size=budget, replace=False, p=p / p.sum()))
        self.partitions = {"subset": self.indices_}
        return self

    def sample_indices(self, replace: bool = False) -> List[int]:
        if self.indices_ is None:
            raise ValueError("Sampler not fitted. Call fit() first.")
        return self.indices_.tolist()


class _RobustGeometry:
    """numerics: median impute → clip to [0.5 %, 99.5 %] quantiles → z-score; categoricals: one-hot
    (scaled 1/sqrt(levels)) if ≤ ``max_onehot`` levels, else standardized frequency encoding."""

    def __init__(self, max_onehot: int = 16):
        self.max_onehot = max_onehot

    def fit(self, frame: pd.DataFrame) -> "_RobustGeometry":
        self.num_cols, self.cat_cols, self.num_stats, self.cat_info = [], [], {}, {}
        for c in frame.columns:
            s = frame[c]
            if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
                self.cat_cols.append(c)
                vc = s.astype("string").fillna("__nan__").value_counts(normalize=True)
                if len(vc) <= self.max_onehot:
                    self.cat_info[c] = ("onehot", list(vc.index))
                else:
                    f = s.astype("string").fillna("__nan__").map(vc.to_dict()).astype(float).to_numpy()
                    self.cat_info[c] = ("freq", (vc.to_dict(), f.mean(), f.std() or 1.0))
            else:
                self.num_cols.append(c)
                v = s.to_numpy(dtype=np.float64, na_value=np.nan)
                fin = np.isfinite(v)
                med = float(np.median(v[fin])) if fin.any() else 0.0
                lo, hi = np.quantile(v[fin], [0.005, 0.995]) if fin.any() else (0.0, 0.0)
                vv = np.clip(np.where(fin, v, med), lo, hi)
                self.num_stats[c] = (med, lo, hi, vv.mean(), vv.std() or 1.0)
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        cols = []
        for c in self.num_cols:
            med, lo, hi, mu, sd = self.num_stats[c]
            v = frame[c].to_numpy(dtype=np.float64, na_value=np.nan)
            v = np.clip(np.where(np.isfinite(v), v, med), lo, hi)
            cols.append(((v - mu) / sd)[:, None])
        for c in self.cat_cols:
            kind, info = self.cat_info[c]
            s = frame[c].astype("string").fillna("__nan__")
            if kind == "onehot":
                m = np.zeros((len(s), len(info)))
                pos = {lv: i for i, lv in enumerate(info)}
                idx = s.map(pos).to_numpy()
                ok = ~pd.isna(idx)
                m[np.where(ok)[0], idx[ok].astype(int)] = 1.0 / np.sqrt(len(info))
                cols.append(m)
            else:
                mapping, f_mu, f_sd = info
                cols.append(((s.map(mapping).astype(float).fillna(0.0).to_numpy() - f_mu) / f_sd)[:, None])
        return np.hstack(cols) if cols else np.zeros((len(frame), 1))


def row_leverage(Z: np.ndarray, variance_kept: Optional[float] = None) -> np.ndarray:
    """Normalized row leverage of ``Z`` (diag of the hat matrix / its sum).  ``variance_kept`` in (0, 1)
    truncates to the leading components explaining that share of variance (``None`` = full rank,
    the ``TensorEnergySampler`` default).  Uses the d×d Gram matrix, so cost is O(n·d²)."""
    Z = np.asarray(Z, dtype=np.float64)
    ev, V = np.linalg.eigh(Z.T @ Z)
    ev, V = ev[::-1].clip(min=0), V[:, ::-1]
    keep = ev > max(ev.max(), 1e-300) * 1e-10
    if variance_kept is not None:
        r = int(np.searchsorted(np.cumsum(ev) / max(ev.sum(), 1e-300), float(variance_kept)) + 1)
        keep &= np.arange(len(ev)) < r
    U = (Z @ V[:, keep]) / np.sqrt(ev[keep])
    h = (U ** 2).sum(axis=1)
    return h / h.sum() if h.sum() > 0 else np.full(len(Z), 1.0 / len(Z))


class LeverageSubsetSampler(BaseSampler):
    """Leverage-score subset (spectral importance sampling, = ``TensorEnergySampler(modes=[0])`` on a robust
    standardized geometry) with two target-aware guards that remove its failure modes in the study:

    * ``gross_outlier_factor`` k — rows with |y − med| > k·|q − med| (q = 0.1 % / 99.9 % target quantile on
      that side) are excluded: leverage over-samples gross target errors (e.g. 1 row with y = 1.12 M among
      rents ≤ 33 k broke the downstream model).  Typically removes 0–0.05 % of rows.
    * ``stratify_discrete_target`` — for targets with ≤ 20 distinct values (or classification) the sampling
      mass of every target value is kept equal to its share in the data; otherwise leverage can almost
      drop a target value (pol: 97 % of top-leverage rows had y = 0 vs 62 % overall).

    p_i ∝ λ/n + (1−λ)·h_i/Σh over the kept rows (λ = ``uniform_mix``), sampled without replacement.
    Mainly useful for regression; without ``target`` the guards are skipped.
    """

    def __init__(self, sample_size: Union[int, float] = 0.1, uniform_mix: float = 0.0,
                 variance_kept: Optional[float] = None, gross_outlier_factor: Optional[float] = 3.0,
                 stratify_discrete_target: bool = True, max_onehot: int = 16, random_state: int = 42):
        BaseSampler.__init__(self, random_state=random_state)
        self.sample_size = sample_size
        self.uniform_mix = float(uniform_mix)
        if not 0.0 <= self.uniform_mix <= 1.0:
            raise ValueError("uniform_mix must be in [0, 1]")
        self.variance_kept = variance_kept
        self.gross_outlier_factor = gross_outlier_factor
        self.stratify_discrete_target = bool(stratify_discrete_target)
        self.max_onehot = int(max_onehot)
        self.indices_: Optional[np.ndarray] = None

    def fit(self, data: ArrayLike, target=None, **kwargs) -> "LeverageSubsetSampler":
        frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(np.asarray(data))
        frame = frame.reset_index(drop=True)
        n = len(frame)
        budget = _as_int_budget(self.sample_size, n)
        self.geometry_ = _RobustGeometry(self.max_onehot).fit(frame)
        h = row_leverage(self.geometry_.transform(frame), self.variance_kept)
        keep = np.ones(n, dtype=bool)
        if target is not None:
            y = np.asarray(target)
            discrete = y.dtype.kind not in "fc" or len(np.unique(y[: min(n, 20000)])) <= 20
            if self.gross_outlier_factor is not None and not discrete:
                yf = y.astype(np.float64)
                med = np.median(yf)
                lo, hi = np.quantile(yf, [0.001, 0.999])
                k = float(self.gross_outlier_factor)
                keep = (yf - med <= k * max(hi - med, 1e-12)) & (med - yf <= k * max(med - lo, 1e-12))
            if self.stratify_discrete_target and discrete:
                _, b = np.unique(y, return_inverse=True)
                tot, cnt = np.bincount(b, weights=h), np.bincount(b)
                h = h / np.maximum(tot[b], 1e-300) * cnt[b]
        self.leverage_ = h
        self.excluded_ = np.where(~keep)[0]
        s = np.where(keep, h, 0.0)
        u = keep / keep.sum()
        p = self.uniform_mix * u + (1 - self.uniform_mix) * (s / s.sum() if s.sum() > 0 else u)
        budget = min(budget, int((p > 0).sum()))
        rng = np.random.default_rng(self.random_state)
        self.indices_ = np.sort(rng.choice(n, size=budget, replace=False, p=p / p.sum()))
        self.partitions = {"subset": self.indices_}
        return self

    def get_partitions(self, data: Optional[ArrayLike] = None, target=None) -> Dict[Any, Any]:
        return self._get_partitions_default(data=data, target=target)

    def sample_indices(self, replace: bool = False) -> List[int]:
        if self.indices_ is None:
            raise ValueError("Sampler not fitted. Call fit() first.")
        return self.indices_.tolist()


# ============================================================================ transductive (query-adaptive)

class QueryContextSampler(_GeometryMixin):
    """Query-adaptive context construction (CRUMB-style, transductive).

    ``fit(train)`` prepares the geometry and a random-Fourier-feature (RFF) map of the RBF kernel.
    ``build_query_contexts(X_query)`` clusters the *query* rows into ``n_partitions`` groups and, for
    each group, greedily selects ``context_size`` training rows whose kernel mean embedding matches the
    group (batched kernel herding: relevance to the group minus redundancy with already chosen rows).
    Experts are then fitted per group and every query row is answered by its own group's expert.

    Intended for in-context models (TabICL/TabPFN) where "fitting" at prediction time is cheap.
    Hyperparameters: ``n_partitions`` (query clusters), ``context_size``, ``rff_dim``,
    ``bandwidth_scale`` (× median heuristic), ``candidate_factor`` (pre-filter size / context_size).
    """

    def __init__(self, n_partitions: int = 4, context_size: Union[int, float] = 10_000, rff_dim: int = 256,
                 bandwidth_scale: float = 1.0, candidate_factor: float = 8.0, herding_steps: int = 40,
                 max_geometry_dim: Optional[int] = 32, fit_sample_size: int = 50_000, random_state: int = 42):
        BaseSampler.__init__(self, random_state=random_state)
        self._init_geometry(max_geometry_dim, fit_sample_size)
        self.n_partitions = self._validate_positive_int("n_partitions", n_partitions)
        self.context_size = context_size
        self.rff_dim = int(rff_dim)
        self.bandwidth_scale = float(bandwidth_scale)
        self.candidate_factor = float(candidate_factor)
        self.herding_steps = int(herding_steps)
        self.partitions: Dict[str, np.ndarray] = {}

    def fit(self, data: ArrayLike, target=None, **kwargs) -> "QueryContextSampler":
        self.Z_train_ = self._fit_geometry(data)
        n, d = self.Z_train_.shape
        rng = self._rng(23)
        sub = self.Z_train_[rng.choice(n, size=min(n, 2000), replace=False)]
        dists = np.sqrt(np.maximum(self._pairwise_sq(sub[:1000], sub[1000:]), 0)).ravel()
        sigma = float(np.median(dists[dists > 0])) * self.bandwidth_scale if np.any(dists > 0) else 1.0
        self.W_ = rng.normal(scale=1.0 / sigma, size=(d, self.rff_dim)).astype(np.float32)
        self.b_ = rng.uniform(0, 2 * np.pi, size=self.rff_dim).astype(np.float32)
        self.Phi_train_ = self._rff(self.Z_train_)
        self.partitions = {}
        return self

    @staticmethod
    def _pairwise_sq(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T

    def _rff(self, Z: np.ndarray) -> np.ndarray:
        return (np.sqrt(2.0 / self.rff_dim) * np.cos(Z @ self.W_ + self.b_)).astype(np.float32)

    def _herd(self, mu: np.ndarray, budget: int) -> np.ndarray:
        Phi = self.Phi_train_
        n = len(Phi)
        relevance = Phi @ mu
        n_cand = int(min(n, max(budget, self.candidate_factor * budget)))
        cand = np.argpartition(-relevance, n_cand - 1)[:n_cand] if n_cand < n else np.arange(n)
        Pc, rc = Phi[cand], relevance[cand]
        chosen = np.zeros(len(cand), dtype=bool)
        acc = np.zeros(Phi.shape[1], dtype=np.float32)
        step = max(1, int(np.ceil(budget / self.herding_steps)))
        taken = 0
        while taken < budget:
            score = rc - (Pc @ acc) / (taken + 1)
            score[chosen] = -np.inf
            b = min(step, budget - taken)
            pick = np.argpartition(-score, b - 1)[:b]
            chosen[pick] = True
            acc += Pc[pick].sum(axis=0)
            taken += b
        return np.sort(cand[chosen])

    def build_query_contexts(self, X_query: ArrayLike):
        """Returns (contexts: list of train-row index arrays, assignment: (n_query,) group id)."""
        Zq = self.transform_embedding(X_query)
        n = len(self.Z_train_)
        budget = _as_int_budget(self.context_size, n)
        k = min(self.n_partitions, max(1, len(Zq) // 50))
        if k > 1:
            from sklearn.cluster import MiniBatchKMeans

            km = MiniBatchKMeans(n_clusters=k, random_state=self.random_state, n_init=3, batch_size=4096).fit(Zq)
            assign = km.labels_
        else:
            assign = np.zeros(len(Zq), dtype=int)
        Phi_q = self._rff(Zq)
        contexts = []
        for c in range(k):
            mu = Phi_q[assign == c].mean(axis=0)
            contexts.append(self._herd(mu, budget))
        self.partitions = {f"query_group_{c}": ctx for c, ctx in enumerate(contexts)}
        return contexts, assign
