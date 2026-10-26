"""Small real classification tasks: sample inputs, reference fixtures and the web dataset presets."""
import numpy as np
from sklearn.datasets import load_breast_cancer, load_iris, load_wine

DATASETS = {"iris": load_iris, "breast_cancer": load_breast_cancer, "wine": load_wine}

# Datasets offered in the web frontend: name -> (dataset, rows, default train_size, first seed,
# number of samples). "Resample" in the frontend steps through the samples.
PRESETS = {
    "iris": ("iris", 60, 50, 0, 20),
}


def sample_task(dataset: str, rows: int, batch: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Draw `batch` random row subsets of a dataset.

    Returns raw x (rows, batch, features) and y (rows, batch) as float32, labels in 0..k-1.
    Which rows count as train is decided by the caller (train rows come first).
    """
    X, y = DATASETS[dataset](return_X_y=True)
    y = np.unique(y, return_inverse=True)[1]
    rng = np.random.default_rng(seed)
    idx = np.stack([rng.choice(len(X), rows, replace=False) for _ in range(batch)], axis=1)
    return X[idx].astype(np.float32), y[idx].astype(np.float32)


def preset(name: str) -> dict:
    """A web dataset preset: feature and class names plus pre-drawn row subsets, one per seed
    (JSON-serializable)."""
    dataset, rows, train_size, seed, count = PRESETS[name]
    bunch = DATASETS[dataset]()
    samples = []
    for s in range(seed, seed + count):
        x, y = sample_task(dataset, rows, 1, s)
        samples.append({"seed": s, "rows": x[:, 0].astype(np.float64).round(4).tolist(),
                        "labels": y[:, 0].astype(int).tolist()})
    return {
        "name": name,
        "feature_names": [str(f) for f in bunch.feature_names],
        "class_names": [str(c) for c in bunch.target_names],
        "train_size": train_size,
        "samples": samples,
    }
