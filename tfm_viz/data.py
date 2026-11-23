"""Small real tasks for sample inputs, reference fixtures and tests (numpy sampling): classification
(iris, breast_cancer, wine) and regression (diabetes). The web app's datasets are spec files, see
tfm_viz.datasets."""
import numpy as np
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris, load_wine

DATASETS = {"iris": load_iris, "breast_cancer": load_breast_cancer, "wine": load_wine, "diabetes": load_diabetes}
REGRESSION = {"diabetes"}


def sample_task(dataset: str, rows: int, batch: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Draw `batch` random row subsets of a dataset.

    Returns raw x (rows, batch, features) and y (rows, batch) as float32: class labels in 0..k-1, or
    the raw target for a regression dataset. Which rows count as train is decided by the caller
    (train rows come first).
    """
    X, y = DATASETS[dataset](return_X_y=True)
    if dataset not in REGRESSION:
        y = np.unique(y, return_inverse=True)[1]
    rng = np.random.default_rng(seed)
    idx = np.stack([rng.choice(len(X), rows, replace=False) for _ in range(batch)], axis=1)
    return X[idx].astype(np.float32), y[idx].astype(np.float32)
