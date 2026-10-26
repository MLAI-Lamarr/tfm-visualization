"""Download a model's base checkpoint into weights/<model>/.

    uv run python scripts/download_weights.py tabpfn_v1
"""
import argparse

from tfm_tabpfn_v1.loader import CHECKPOINT_URL as TABPFN_V1_URL
from tfm_tabpfn_v1.loader import download_checkpoint

from tfm_viz.exporters import tabpfn_v1

# model -> (url, local path)
CHECKPOINTS = {
    "tabpfn_v1": (TABPFN_V1_URL, tabpfn_v1.CHECKPOINT),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=sorted(CHECKPOINTS))
    url, path = CHECKPOINTS[parser.parse_args().model]
    print(download_checkpoint(path, url))


if __name__ == "__main__":
    main()
