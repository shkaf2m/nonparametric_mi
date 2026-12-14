import numpy as np
from mutinfo.estimators.base import InformationEstimator
from mutinfo.estimators.knn import WKL


class KL(WKL):
    """Kozachenko-Leonenko entropy estimator using the k-th neighbor."""

    def get_optimal_weights(self, dimensionality, **kwargs):
        weights = np.zeros(self.k_neighbors)
        weights[-1] = 1.0
        return weights

    @InformationEstimator.check_arguments_named("x", "y")
    def __call__(self, x: np.ndarray, y: np.ndarray, std: bool = False):
        n_samples = x.shape[0]
        if n_samples <= self.k_neighbors:
            raise ValueError("The number of samples must exceed k_neighbors")

        x = x.reshape(n_samples, -1)
        y = y.reshape(n_samples, -1)
        xy = np.concatenate((x, y), axis=1)

        # Keep the signed entropy difference; negative finite-sample estimates
        # are useful when diagnosing bias.
        values = (
            self.log_density(xy)[:, -1]
            - self.log_density(x)[:, -1]
            - self.log_density(y)[:, -1]
        )
        estimate = float(values.mean())
        if std:
            return estimate, float(values.std() / np.sqrt(n_samples))
        return estimate
