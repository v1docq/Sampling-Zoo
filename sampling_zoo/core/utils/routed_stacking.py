"""Validation-fitted aggregation of chunk experts with routing weights.

Two aggregators that worked best in the strategy-pool study (research/strategy_pool):

* ``route_temp`` — per-row weights w ∝ R^(1/τ), where R are the routing probabilities of the chunking
  sampler (``predict_partition_proba``) and 1/τ ∈ {0 (plain mean), 0.25, …, 8} is chosen on validation.
  Mean over cluster experts is often catastrophic; routing is required for cluster-based chunks.
* ``fwls`` — feature-weighted linear stacking on top of ``route_temp``: the correction
  Σ_jk b_jk · W_j(x) · (e_k(x) − o(x)) + Σ_j c_j W_j(x) is fitted by ridge (regression) or regularised
  logistic regression on logits (binary classification), λ chosen by 5-fold CV on validation, λ=∞ is
  exactly ``route_temp``.  Multiclass classification falls back to ``route_temp``.

Inputs are plain arrays so the class can be used from any training loop (e.g. FEDOT):
``preds`` is (K, n) for regression and (K, n, C) class probabilities for classification; ``routing``
is (n, K).  ``routing=None`` means uniform routing (random chunks).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

_INV_TAUS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0)
_LAMBDAS = (1e-2, 1e-1, 1.0, 10.0, 100.0, np.inf)


def _combine(preds: np.ndarray, w: np.ndarray) -> np.ndarray:
    w = w / np.clip(w.sum(axis=1, keepdims=True), 1e-12, None)
    return np.einsum("nk,kn->n", w, preds) if preds.ndim == 2 else np.einsum("nk,knc->nc", w, preds)


def _gate(R: np.ndarray, inv_tau: float) -> np.ndarray:
    W = np.power(np.clip(R, 1e-12, None), inv_tau)
    return W / np.clip(W.sum(axis=1, keepdims=True), 1e-12, None)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _design(E, o, W):
    n, K = E.shape
    D = (E - o[:, None])[:, :, None] * W[:, None, :]
    return np.concatenate([D.reshape(n, K * K), W[:, 1:]], axis=1)


def _ridge(X, r, lam):
    A = X.T @ X
    A[np.diag_indices_from(A)] += lam * (np.trace(A) / max(A.shape[0], 1) + 1e-12)
    return np.linalg.solve(A, X.T @ r)


def _logreg(X, off, y, lam):
    from scipy.optimize import minimize

    scale = np.trace(X.T @ X) / max(X.shape[1], 1) / max(len(y), 1)

    def f(b):
        z = off + X @ b
        pz = 1 / (1 + np.exp(-z))
        loss = np.mean(np.logaddexp(0, z) - y * z) + 0.5 * lam * scale * b @ b
        return loss, X.T @ (pz - y) / len(y) + lam * scale * b

    return minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 200}).x


class RoutedStackingEnsemble:
    """Aggregates K chunk experts using routing weights; fitted on a validation set.

    Args:
        method: ``'fwls'`` (default) or ``'route_temp'``.
        task: ``'regression'`` or ``'classification'``.
        metric: validation metric used for choosing τ and λ (higher-is-better internally):
            ``'rmse'`` (regression), ``'roc_auc'``, ``'logloss'`` or ``'f1_macro'`` (classification).
        n_folds: CV folds on validation for λ (fwls).
    """

    def __init__(self, method: str = "fwls", task: str = "regression", metric: Optional[str] = None,
                 n_folds: int = 5, random_state: int = 0):
        if method not in ("fwls", "route_temp"):
            raise ValueError("method must be 'fwls' or 'route_temp'")
        if task not in ("regression", "classification"):
            raise ValueError("task must be 'regression' or 'classification'")
        self.method, self.task = method, task
        self.metric = metric or ("rmse" if task == "regression" else "roc_auc")
        self.n_folds, self.random_state = int(n_folds), random_state

    # ----------------------------------------------------------------- scoring
    def _score(self, y, pred) -> float:
        if self.metric == "rmse":
            return -float(np.sqrt(np.mean((pred - y) ** 2)))
        P = np.clip(pred, 1e-12, None)
        P = P / P.sum(axis=1, keepdims=True)
        if self.metric == "logloss":
            return float(np.mean(np.log(P[np.arange(len(y)), y])))
        if self.metric == "f1_macro":
            from sklearn.metrics import f1_score
            return float(f1_score(y, P.argmax(1), average="macro"))
        from sklearn.metrics import roc_auc_score
        try:
            if P.shape[1] == 2:
                return float(roc_auc_score(y, P[:, 1]))
            return float(roc_auc_score(y, P, multi_class="ovr", labels=np.arange(P.shape[1])))
        except ValueError:
            return float(np.mean(np.log(P[np.arange(len(y)), y])))

    @staticmethod
    def _routing(R, preds):
        return np.ones((preds.shape[1], preds.shape[0])) if R is None else np.asarray(R, dtype=np.float64)

    def _encode_y(self, y):
        if self.task == "regression":
            return np.asarray(y, dtype=np.float64)
        y = np.asarray(y)
        if y.dtype.kind not in "iu":
            raise ValueError("classification targets must be integer class indices 0..C-1")
        return y

    # ----------------------------------------------------------------- fit / predict
    def fit(self, preds_val: np.ndarray, y_val, routing_val: Optional[np.ndarray] = None) -> "RoutedStackingEnsemble":
        V = np.asarray(preds_val, dtype=np.float64)
        y = self._encode_y(y_val)
        R = self._routing(routing_val, V)
        self.n_experts_ = V.shape[0]
        best, best_s = 0.0, None
        for inv_tau in _INV_TAUS:
            s = self._score(y, _combine(V, _gate(R, inv_tau)))
            if best_s is None or s > best_s:
                best, best_s = inv_tau, s
        self.inv_tau_ = best
        self.lam_ = np.inf
        self.coef_ = None
        self.binary_ = self.task == "classification" and V.ndim == 3 and V.shape[2] == 2
        use_fwls = self.method == "fwls" and (self.task == "regression" or self.binary_) and V.shape[0] > 1
        self.fallback_ = self.method == "fwls" and not use_fwls
        if not use_fwls:
            return self
        X, o = self._features(V, R)
        yy = y.astype(float)
        idx = np.random.default_rng(self.random_state).permutation(len(y))
        folds = [idx[i::self.n_folds] for i in range(self.n_folds)]
        best_s = None
        for lam in _LAMBDAS:
            cv = np.zeros((len(y), 2)) if self.binary_ else np.zeros(len(y))
            for f in folds:
                tr = np.setdiff1d(np.arange(len(y)), f)
                cv[f] = self._out(X[f], o[f], self._solve(X[tr], o[tr], yy[tr], lam))
            s = self._score(y, cv)
            if best_s is None or s > best_s + 1e-12:
                self.lam_, best_s = lam, s
        self.coef_ = self._solve(X, o, yy, self.lam_)
        return self

    def _features(self, P, R):
        W = _gate(R, self.inv_tau_)
        if self.binary_:
            E = _logit(P[:, :, 1].T)
            o = _logit(np.einsum("nk,kn->n", W, P[:, :, 1]))
        else:
            E = P.T
            o = np.einsum("nk,kn->n", W, P)
        return _design(E, o, W), o

    def _solve(self, X, o, y, lam):
        if np.isinf(lam):
            return np.zeros(X.shape[1])
        return _logreg(X, o, y, lam) if self.binary_ else _ridge(X, y - o, lam)

    def _out(self, X, o, b):
        z = o + X @ b
        if self.binary_:
            p1 = 1 / (1 + np.exp(-z))
            return np.stack([1 - p1, p1], axis=1)
        return z

    def predict(self, preds: np.ndarray, routing: Optional[np.ndarray] = None) -> np.ndarray:
        """Regression values (n,) or class probabilities (n, C)."""
        P = np.asarray(preds, dtype=np.float64)
        if P.shape[0] != self.n_experts_:
            raise ValueError(f"expected {self.n_experts_} experts, got {P.shape[0]}")
        R = self._routing(routing, P)
        if self.coef_ is None:
            return _combine(P, _gate(R, self.inv_tau_))
        X, o = self._features(P, R)
        return self._out(X, o, self.coef_)
