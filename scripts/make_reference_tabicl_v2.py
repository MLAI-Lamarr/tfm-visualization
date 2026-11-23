"""Write tests/fixtures/tabicl_v2_reference.npz from the upstream TabICLv2 code (https://github.com/soda-inria/tabicl, pinned in
pyproject.toml's `reference` dependency group).

    uv run python scripts/make_reference_tabicl_v2.py

Upstream runs unmodified through its public API, with these runtime additions: TODO (e.g. a recipe
without random augmentations, the weights loaded from weights/tabicl_v2/, attention wrapped to record
per-head maps, forward hooks that clone module outputs: inference paths often write in place).
Keys: "<run>__<name>"; TODO: list them with their layouts. Keep the file small (a few MB to ~20):
store per-head tensors only for the first layer, the residual stream for every layer.
"""
import numpy as np
import torch

from tfm_viz import FIXTURES_DIR
from tfm_viz.data import sample_task

# name -> (dataset, rows, train_size, batch, seed); include missing values and a dropped feature
TASKS = {
    "iris": ("iris", 40, 25, 1, 0),
    "wine": ("wine", 30, 18, 1, 1),
}


def main() -> None:
    torch.manual_seed(0)
    fixture = {}
    for run, (dataset, rows, train_size, batch, seed) in TASKS.items():
        x_raw, y = sample_task(dataset, rows, batch, seed)
        raise NotImplementedError("TODO: run upstream, record the intermediates")
    path = FIXTURES_DIR / "tabicl_v2_reference.npz"
    np.savez_compressed(path, runs=np.array(list(TASKS)), **fixture)
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
