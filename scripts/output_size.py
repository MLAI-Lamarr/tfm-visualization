"""How much a model's graph outputs per run (what the browser receives), by output group. Run it
before writing the structure spec of a new model: every hook point exported can be several hundred
MB per run (Kumo Tabular's encoder was), so pick the outputs and the feature cap from these numbers.

    uv run python scripts/output_size.py --model kumo_tabular --rows 100 --features 12
"""
import argparse
import collections
import re

import torch

from tfm_viz.exporters import REGISTRY


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(REGISTRY))
    parser.add_argument("--rows", type=int, default=60)
    parser.add_argument("--train-size", type=int)
    parser.add_argument("--features", type=int, default=4, help="at most 30 (breast_cancer's)")
    parser.add_argument("--top", type=int, default=15)
    args = parser.parse_args()

    exporter = REGISTRY[args.model]
    spec = exporter.build()
    train_size = args.train_size or args.rows * 4 // 5
    inputs = exporter.sample_inputs(rows=args.rows, train_size=train_size, dataset="breast_cancer")
    inputs["x"] = inputs["x"][..., :args.features].contiguous()
    with torch.no_grad():
        outputs = spec.module(*inputs.values())
    groups = collections.Counter()
    for name, t in zip(spec.output_names, outputs):
        groups[re.sub(r"_\d+_", "_N_", name)] += t.numel() * t.element_size()
    total = sum(groups.values())
    print(f"{args.model}: {len(spec.output_names)} outputs, {total / 1e6:.1f} MB per run "
          f"({args.rows} rows, {train_size} train, {args.features} features)")
    for group, size in groups.most_common(args.top):
        print(f"  {size / 1e6:8.2f} MB  {group}")


if __name__ == "__main__":
    main()
