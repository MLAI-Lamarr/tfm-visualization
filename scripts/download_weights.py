"""Download a model's base checkpoint into weights/<model>/ (TabPFN v1: also its trained probes).

    uv run python scripts/download_weights.py tabpfn_v1
    uv run python scripts/download_weights.py kumo_tabular
    uv run python scripts/download_weights.py tabicl_v2_classifier   # or tabicl_v2_regressor
"""
import argparse
import tempfile
import urllib.request
import zipfile

from tfm_kumo_tabular import loader as kumo_loader
from tfm_tabicl_v2 import loader as tabicl_v2_loader
from tfm_tabpfn_v1 import loader as tabpfn_v1_loader

from tfm_viz.exporters import kumo_tabular, tabicl_v2, tabpfn_v1
from tfm_viz.exporters.tabpfn_v1 import PROBE_LAYERS, probe_path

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


# TabPFN v1's per-layer probes (is_one_layer_enough, MIT): decoder/decoder_layer_{0..11}.pth in a zip,
# a release asset of this repository (they are in no upstream download)
PROBES_URL = "https://github.com/MLAI-Lamarr/tfm-visualization/releases/download/probes-tabpfn-v1/tabpfn_v1_probes.zip"
PROBES_SHA256 = "fdc95fca2ceefc12e28b933a1315ce190a95960e398b0412819d25fd9c8e962f"


def download_probes() -> None:
    """Fetch the probes unless they are all there; the zip is used only when its sha256 matches."""
    paths = [probe_path(l) for l in PROBE_LAYERS]
    if all(p.exists() for p in paths):
        return
    with tempfile.TemporaryDirectory() as tmp:
        archive = f"{tmp}/probes.zip"
        urllib.request.urlretrieve(PROBES_URL, archive)
        got = tabpfn_v1_loader.sha256_file(archive)
        if got != PROBES_SHA256:
            raise RuntimeError(f"{PROBES_URL}: sha256 {got}, expected {PROBES_SHA256}")
        paths[0].parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            for p in paths:
                p.write_bytes(z.read(f"decoder/{p.name}"))
    print(paths[0].parent)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=sorted(CHECKPOINTS))
    model = parser.parse_args().model
    download, url, path, sha256 = CHECKPOINTS[model]
    print(download(path, url, sha256))
    if model == "tabpfn_v1":
        download_probes()


if __name__ == "__main__":
    main()
