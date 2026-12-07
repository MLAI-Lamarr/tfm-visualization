"""Copy exports and dataset presets into the web app's static folder.

    uv run python scripts/publish_web.py [--model tabpfn_v1 ...]

Writes web/static/data/ (gitignored):
  index.json                      {"models": [{name, title, task, summary, credits}, ...],
                                   "datasets": [{name, title, group}, ...]}
  models/<model>/manifest.json    the export manifest plus "chunks" (the ONNX file's parts in
                                  order), "onnx_bytes" and "onnx_sha256" (the browser cache key)
  models/<model>/<model>.onnx.partN
  models/<model>/LICENSE, NOTICE  the model package's license files (tfm_viz.credits; WEIGHTS_LICENSE too
                                  when the weights have their own license): the site redistributes the weights
  datasets/<name>.json            see tfm_viz.datasets.preset (specs from datasets/ and datasets/local/)
The ONNX file is split so no single file is too large to fetch and cache.
"""
import argparse
import hashlib
import json
import shutil

from tfm_viz import EXPORTS_DIR, ROOT
from tfm_viz.credits import credits, license_files
from tfm_viz.datasets import catalog, index_entry, preset
from tfm_viz.exporters import REGISTRY

DATA_DIR = ROOT / "web" / "static" / "data"
CHUNK_BYTES = 16 * 1024 * 1024


def publish_model(model: str) -> None:
    manifest = json.loads((EXPORTS_DIR / model / "manifest.json").read_text())
    out_dir = DATA_DIR / "models" / model
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)

    data = (EXPORTS_DIR / model / manifest["onnx"]).read_bytes()
    chunks = []
    for i, start in enumerate(range(0, len(data), CHUNK_BYTES)):
        chunks.append(f"{manifest['onnx']}.part{i}")
        (out_dir / chunks[-1]).write_bytes(data[start:start + CHUNK_BYTES])
    manifest["chunks"] = chunks
    manifest["onnx_bytes"] = len(data)
    manifest["onnx_sha256"] = hashlib.sha256(data).hexdigest()
    (out_dir / "manifest.json").write_text(json.dumps(manifest))
    for path in license_files(model):
        shutil.copyfile(path, out_dir / path.name)
    print(f"{model}: {len(chunks)} chunks, {len(data) / 1e6:.0f} MB")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", nargs="*", choices=sorted(REGISTRY),
                        help="models to publish (default: every model that has an export)")
    args = parser.parse_args()
    models = args.model or [m for m in sorted(REGISTRY) if (EXPORTS_DIR / m / "manifest.json").exists()]
    if not models:
        raise SystemExit("no exports found; run scripts/export_onnx.py first")

    for model in models:
        publish_model(model)
    specs, warnings = catalog()
    for warning in warnings:
        print(f"warning: {warning}")
    datasets_dir = DATA_DIR / "datasets"
    shutil.rmtree(datasets_dir, ignore_errors=True)
    datasets_dir.mkdir(parents=True)
    for name, spec in specs.items():
        (datasets_dir / f"{name}.json").write_text(json.dumps(preset(spec), ensure_ascii=False, allow_nan=False))
    # REGISTRY order: the web app opens the first model (unless the URL names one)
    published = [m for m in REGISTRY if (DATA_DIR / "models" / m / "manifest.json").exists()]
    manifests = {m: json.loads((DATA_DIR / "models" / m / "manifest.json").read_text()) for m in published}
    models = [{"name": m, "title": manifests[m].get("title", m),
               "task": manifests[m]["structure"].get("task", "classification"),
               "summary": manifests[m]["structure"].get("summary", ""), "credits": credits(m)} for m in published]
    index = {"models": models, "datasets": [index_entry(s) for s in specs.values()]}
    (DATA_DIR / "index.json").write_text(json.dumps(index, ensure_ascii=False))
    print(f"datasets: {', '.join(specs)}")
    print(f"wrote {DATA_DIR}")


if __name__ == "__main__":
    main()
