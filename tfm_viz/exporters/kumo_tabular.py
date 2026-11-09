"""Kumo Tabular (small classifier) export. Step 1 of the port: paths only; the graph and its
structure spec follow."""
from tfm_viz import WEIGHTS_DIR

CHECKPOINT = WEIGHTS_DIR / "kumo_tabular" / "classifier.pt"
