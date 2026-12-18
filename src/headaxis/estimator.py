"""HeadAxis with group-disjoint out-of-fold logits for the sparse reader."""
from time import perf_counter

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler


class HeadAxis:
    """Fit L2 head probes and a balanced L1 reader on cross-fitted logits.

    Pass source/question identifiers as ``groups`` when responses share a source.
    Without groups, each row is treated as independent. ``inner_folds=1`` retains
    the previous in-sample reader solely for controlled comparisons.
    """

    def __init__(self, n_jobs=1, device='cpu', regularization_mass=9.0,
                 inner_folds=3, random_state=0):
        self.n_jobs = n_jobs
        self.device = device
        self.regularization_mass = regularization_mass
        self.inner_folds = inner_folds
        self.random_state = random_state

    def _unit(self, x):
        x = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        if x.ndim not in (3, 4) or not torch.isfinite(x).all():
            raise ValueError('Expected finite (examples, [layers,] heads, dimensions) vectors.')
        return x / torch.linalg.vector_norm(x, dim=-1, keepdim=True).clamp_min(1e-6)

    def _fit_heads(self, state, y):
        mean = state.mean(0, keepdim=True)
        scale = state.std(0, keepdim=True).clamp_min(1e-6)
        flat = ((state - mean) / scale).cpu().numpy().reshape(len(y), -1, state.shape[-1])

        def fit_head(h):
            return LogisticRegression(penalty='l2', solver='lbfgs', C=1.0,
                max_iter=1000, random_state=0, class_weight=None).fit(flat[:, h], y)

        probes = Parallel(n_jobs=self.n_jobs, prefer='threads')(
            delayed(fit_head)(h) for h in range(flat.shape[1]))
        return mean, scale, probes

    @staticmethod
    def _head_scores(state, mean, scale, probes):
        flat = ((state - mean) / scale).cpu().numpy().reshape(len(state), -1, state.shape[-1])
        return np.column_stack([p.decision_function(flat[:, h]) for h, p in enumerate(probes)])

    def fit(self, x, y, groups=None):
        start = perf_counter()
        y = np.asarray(y)
        if y.ndim != 1 or set(np.unique(y)) != {0, 1} or len(y) < 2:
            raise ValueError('Training labels must contain both 0 and 1.')
        if not isinstance(self.inner_folds, int) or self.inner_folds < 1:
            raise ValueError('inner_folds must be a positive integer.')
        state = self._unit(x)
        if len(state) != len(y):
            raise ValueError('Vectors and labels have different lengths.')
        self.input_shape_ = tuple(state.shape[1:])
        groups = np.arange(len(y)) if groups is None else np.asarray(groups)
        if groups.ndim != 1 or len(groups) != len(y):
            raise ValueError('Supply one source/question group per training row.')
        self.fit_runtime_ = {'normalization_s': perf_counter() - start}
        self.inner_fold_ = np.full(len(y), -1, dtype=int)
        self.fold_details_ = []
        start = perf_counter()
        if self.inner_folds > 1:
            if len(np.unique(groups)) < self.inner_folds:
                raise ValueError('Not enough distinct groups for the requested inner folds.')
            splitter = StratifiedGroupKFold(n_splits=self.inner_folds, shuffle=True,
                                           random_state=self.random_state)
            scores = np.full((len(y), int(np.prod(state.shape[1:-1]))), np.nan)
            for fold, (train, heldout) in enumerate(splitter.split(np.zeros(len(y)), y, groups)):
                if len(np.unique(y[train])) != 2:
                    raise ValueError('An inner training fold lacks one class; revise the declared folds.')
                assert not set(groups[train]).intersection(groups[heldout])
                mean, scale, probes = self._fit_heads(state[train], y[train])
                scores[heldout] = self._head_scores(state[heldout], mean, scale, probes)
                self.inner_fold_[heldout] = fold
                self.fold_details_.append(dict(fold=fold, n_fit=len(train), n_heldout=len(heldout),
                    n_fit_groups=len(np.unique(groups[train])), n_heldout_groups=len(np.unique(groups[heldout]))))
                del mean, scale, probes
            assert np.isfinite(scores).all() and np.all(self.inner_fold_ >= 0)
        self.fit_runtime_['cross_fitted_head_logits_s'] = perf_counter() - start
        start = perf_counter()
        # Deployment probes and their coordinate scalers see all training rows.
        # The outer score scaler/reader will still be fitted only on OOF logits.
        self.mean_, self.scale_, self.probes_ = self._fit_heads(state, y)
        self.in_sample_scores_ = self._head_scores(state, self.mean_, self.scale_, self.probes_)
        self.fit_runtime_['full_training_head_refit_s'] = perf_counter() - start
        if self.inner_folds == 1:
            scores = self.in_sample_scores_.copy()
        self.reader_training_scores_ = scores
        start = perf_counter()
        self.score_scaler_ = StandardScaler().fit(scores)
        self.reader_ = LogisticRegression(penalty='l1', solver='liblinear',
            C=self.regularization_mass / len(y), class_weight='balanced',
            max_iter=5000, random_state=0).fit(self.score_scaler_.transform(scores), y)
        self.fit_runtime_['reader_fitting_s'] = perf_counter() - start
        self.active_heads_ = int(np.count_nonzero(self.reader_.coef_))
        return self

    def decision_function(self, x):
        if not hasattr(self, 'reader_'):
            raise RuntimeError('Fit HeadAxis before scoring examples.')
        state = self._unit(x)
        if tuple(state.shape[1:]) != self.input_shape_:
            raise ValueError('Head representation shape differs from training.')
        scores = self._head_scores(state, self.mean_, self.scale_, self.probes_)
        return self.reader_.decision_function(self.score_scaler_.transform(scores))
