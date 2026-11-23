"""Download a model's base checkpoint into weights/<model>/.

    uv run python scripts/download_weights.py tabpfn_v1
    uv run python scripts/download_weights.py kumo_tabular
    uv run python scripts/download_weights.py tabicl_v2_classifier   # or tabicl_v2_regressor
"""
import argparse

from tfm_kumo_tabular import loader as kumo_loader
from tfm_tabicl_v2 import loader as tabicl_v2_loader
from tfm_tabpfn_v1 import loader as tabpfn_v1_loader

from tfm_viz.exporters import kumo_tabular, tabicl_v2, tabpfn_v1

# model -> (download function, url, local path, sha256)
CHECKPOINTS = {
    "tabpfn_v1": (tabpfn_v1_loader.download_checkpoint, tabpfn_v1_loader.CHECKPOINT_URL, tabpfn_v1.CHECKPOINT,
                  tabpfn_v1_loader.CHECKPOINT_SHA256),
    "kumo_tabular": (kumo_loader.download_checkpoint, kumo_loader.checkpoint_url("small"), kumo_tabular.CHECKPOINT,
                     kumo_loader.CHECKPOINTS["small"][1]),
    **{f"tabicl_v2_{variant}": (tabicl_v2_loader.download_checkpoint, tabicl_v2_loader.checkpoint_url(variant),
                                tabicl_v2.CHECKPOINTS[variant], tabicl_v2_loader.CHECKPOINTS[variant][1])
       for variant in tabicl_v2_loader.CHECKPOINTS},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=sorted(CHECKPOINTS))
    download, url, path, sha256 = CHECKPOINTS[parser.parse_args().model]
    print(download(path, url, sha256))


if __name__ == "__main__":
    main()
