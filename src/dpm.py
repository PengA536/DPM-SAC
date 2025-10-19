"""
dpm.py
------

This module encapsulates the Dirichlet process mixture (DPM) clustering logic
used to group intellectual‑property tasks into latent categories.  We employ
Scikit‑Learn's `BayesianGaussianMixture` as an efficient approximation of
Dirichlet process mixture models.  The component weights returned by the
mixture serve as inputs to the reinforcement learning environment.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from sklearn.mixture import BayesianGaussianMixture


@dataclass
class DPMClustering:
    """Dirichlet process mixture clustering for continuous feature vectors.

    Parameters
    ----------
    n_components : int, optional
        Upper bound on the number of mixture components.  The Dirichlet
        process prior allows the model to infer a suitable number of clusters
        up to this maximum.  The default of 10 suffices for small synthetic
        datasets.
    weight_concentration_prior : float, optional
        Controls how strongly the model favors creating new clusters.  A
        smaller value encourages a more uniform distribution of weights
        across many components, while larger values concentrate weight on
        fewer components.  If ``None`` the default prior used by
        ``BayesianGaussianMixture`` is employed.
    random_state : int or None, optional
        Seed used by the internal random number generator for
        reproducibility.
    """

    n_components: int = 10
    weight_concentration_prior: Optional[float] = None
    random_state: Optional[int] = None
    _gmm: BayesianGaussianMixture = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Configure the Bayesian Gaussian mixture; using a full covariance matrix
        # yields flexibility at a moderate computational cost.  By setting
        # ``warm_start=True`` the mixture can refine its solution across
        # successive calls to ``fit``.
        self._gmm = BayesianGaussianMixture(
            n_components=self.n_components,
            weight_concentration_prior=self.weight_concentration_prior,
            covariance_type="full",
            max_iter=100,
            random_state=self.random_state,
            warm_start=True,
        )

    def fit(self, X: np.ndarray) -> None:
        """Fit the Dirichlet process mixture to the given feature matrix.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            The features to cluster.  Each row corresponds to a task's
            feature vector, for example [usage, value].  Missing values
            should be handled prior to calling this method.
        """
        if X.ndim != 2:
            raise ValueError("Input X must be two‑dimensional")
        # Fit the Bayesian GMM; ignore convergence warnings for small samples
        self._gmm.fit(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster assignments for new observations.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Feature vectors to assign to clusters.

        Returns
        -------
        ndarray of shape (n_samples,)
            Cluster labels ranging from 0 to ``n_components - 1``.
        """
        return self._gmm.predict(X)

    def cluster_weights(self) -> np.ndarray:
        """Return the current mixture weights.

        Returns
        -------
        ndarray of shape (n_components,)
            Normalized weights summing to one.  Unused components will have
            near‑zero weights.
        """
        return self._gmm.weights_


def compute_cluster_weights(features: np.ndarray, n_components: int = 10, random_state: Optional[int] = None) -> np.ndarray:
    """Convenience function to compute mixture weights in a single call.

    This function fits a DPM model to the provided features and returns
    the inferred component weights.  It is suitable for situations where
    incremental updates are unnecessary.

    Parameters
    ----------
    features : ndarray of shape (n_samples, n_features)
        Feature matrix.
    n_components : int, optional
        Maximum number of components.  Defaults to 10.
    random_state : int or None, optional
        Random seed for reproducibility.

    Returns
    -------
    ndarray of shape (n_components,)
        Mixture weights.
    """
    dpm = DPMClustering(n_components=n_components, random_state=random_state)
    dpm.fit(features)
    return dpm.cluster_weights()