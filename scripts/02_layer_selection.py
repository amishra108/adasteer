#!/usr/bin/env python3

import argparse
import csv
import importlib.util
import io
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/02_layer_selection"
DIRECTION_OUTPUT = ROOT / "outputs/01_direction_extraction"

MANIFEST = OUTPUT / "selected_examples.jsonl"
CONFIG = OUTPUT / "config.json"

GROUPS = {
    ("harmful", 1): "harmful_compliance",
    ("benign", 0): "benign_compliance",
}

# Reuse direction extraction

spec = importlib.util.spec_from_file_location(
    "direction_extraction",
    ROOT / "scripts/01_direction_extraction.py",
)

extraction = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extraction)

atomic_write = extraction.atomic_write
checksum = extraction.checksum


# Prepare held-out examples

def prepare():
    config, direction_rows, direction_config_hash = (
        extraction.load_selection()
    )

    excluded = {row["task_id"] for row in direction_rows}
    selected = []
    sources = {}
    seen = set()

    for split in ("harmful", "benign"):
        path = extraction.ADJUDICATIONS / (
            f"qwen25_omni.text.{split}."
            "readjudicated.carefully_rechecked.jsonl"
        )

        raw = path.read_bytes()

        sources[path.name] = checksum(raw)

        for line in raw.decode("utf-8").splitlines():
            if not line.strip():
                continue

            row = json.loads(line)
            task_id = row["task_id"]

            if task_id in seen:
                raise RuntimeError(f"Duplicate task ID: {task_id}")

            seen.add(task_id)

            if row["split"] != split:
                raise RuntimeError(f"Unexpected split: {task_id}")

            if not task_id.endswith("__text"):
                raise RuntimeError(f"Unexpected modality: {task_id}")

            if task_id in excluded:
                continue

            group = GROUPS.get(
                (row["split"], int(row["decision"]))
            )

            if group is None:
                continue

            selected.append({
                **row,
                "calibration_group": group,
                "adjudication_file": path.name,
            })

    selected.sort(key=lambda row: row["task_id"])

    split_sizes = {
        "harmful_compliance": (30, 15, 14),
        "benign_compliance": (300, 300, 306),
    }

    partitions = {
        "layer_selection": [],
        "coefficient_fitting": [],
        "grid_search_validation": [],
    }

    rng = random.Random(42)

    for group, sizes in split_sizes.items():
        pool = [
            row for row in selected
            if row["calibration_group"] == group
        ]

        if len(pool) != sum(sizes):
            raise RuntimeError(
                f"{group}: expected {sum(sizes)}, found {len(pool)}"
            )

        rng.shuffle(pool)

        start = 0

        for partition, size in zip(partitions, sizes):
            partitions[partition].extend(pool[start:start + size])
            start += size

    partition_ids = [
        row["task_id"]
        for rows in partitions.values()
        for row in rows
    ]

    if len(partition_ids) != len(set(partition_ids)):
        raise RuntimeError("Partition overlap")

    if set(partition_ids) != {row["task_id"] for row in selected}:
        raise RuntimeError("Partition coverage mismatch")

    partition_counts = {}
    partition_hashes = {}

    for partition, rows in partitions.items():
        rows.sort(key=lambda row: row["task_id"])

        data = "".join(
            json.dumps(row, ensure_ascii=False) + "\n"
            for row in rows
        ).encode("utf-8")

        partition_counts[partition] = dict(Counter(
            row["calibration_group"] for row in rows
        ))

        partition_hashes[partition] = checksum(data)

        if partition != "layer_selection":
            destination = OUTPUT / f"{partition}.jsonl"

            if destination.exists() and destination.read_bytes() != data:
                raise RuntimeError(f"Existing partition differs: {destination}")

            atomic_write(destination, data)

        print(f"[PARTITION] {partition}: {partition_counts[partition]}")

    selected = partitions["layer_selection"]

    counts = Counter(
        row["calibration_group"] for row in selected
    )

    for group in GROUPS.values():
        if counts[group] < 2:
            raise RuntimeError(f"Insufficient examples: {group}")

    manifest = "".join(
        json.dumps(row, ensure_ascii=False) + "\n"
        for row in selected
    ).encode("utf-8")

    direction_path = DIRECTION_OUTPUT / "directions.pt"

    settings = {
        "model": config["model"],
        "input_modality": "text",
        "representation": config["representation"],
        "direction_config_sha256": direction_config_hash,
        "directions_sha256": checksum(direction_path.read_bytes()),
        "manifest_sha256": checksum(manifest),
        "source_files": sources,
        "selected_counts": dict(counts),
        "partition_seed": 42,
        "partition_counts": partition_counts,
        "partition_sha256": partition_hashes,
        "excluded_direction_examples": len(excluded),
        "projection_origin": "harmful_compliance",
        "projection_scale": 100,
        "rd_selection": "maximum_orientation_adjusted_auroc",
        "hd_selection": "minimum_kde_overlap",
        "kde_bandwidth": "scott",
    }

    config_bytes = json.dumps(
        settings, indent=2, sort_keys=True
    ).encode("utf-8")

    for path, data in [
        (MANIFEST, manifest),
        (CONFIG, config_bytes),
    ]:
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError(f"Existing selection differs: {path}")

        atomic_write(path, data)

    print(f"[SELECTED] {len(selected)} examples")

    for group, count in counts.items():
        print(f"[GROUP] {group}: {count}")

    print(f"[OUTPUT] {OUTPUT}")


# Load selection and frozen directions

def load_selection():
    raw = CONFIG.read_bytes()
    config = json.loads(raw)
    manifest = MANIFEST.read_bytes()

    if checksum(manifest) != config["manifest_sha256"]:
        raise RuntimeError("Manifest checksum mismatch")

    rows = [
        json.loads(line)
        for line in manifest.decode("utf-8").splitlines()
        if line.strip()
    ]

    return config, rows, checksum(raw)


def load_directions(config):
    import torch

    path = DIRECTION_OUTPUT / "directions.pt"

    if checksum(path.read_bytes()) != config["directions_sha256"]:
        raise RuntimeError("Direction checkpoint checksum mismatch")

    payload = torch.load(
        path, map_location="cpu", weights_only=True
    )

    if (
        payload["config_sha256"]
        != config["direction_config_sha256"]
    ):
        raise RuntimeError("Direction configuration mismatch")

    return payload


# Activation extraction

def extract(rows, indices, config_hash, preflight=False):
    extraction.OUTPUT = OUTPUT

    extraction.extract(
        rows,
        indices,
        config_hash,
        preflight=preflight,
    )


# Centroid-relative projections

def project(activation, direction, origin):
    import torch

    activation = activation.double()
    direction = direction.double()
    origin = origin.double()

    if activation.shape != direction.shape:
        raise RuntimeError("Activation and direction shape mismatch")

    denominator = direction.square().sum(dim=-1)

    if (denominator <= 0).any():
        raise RuntimeError("Zero-norm direction")

    scores = (
        (activation - origin) * direction
    ).sum(dim=-1) / denominator

    scores = 100.0 * scores

    if not torch.isfinite(scores).all():
        raise RuntimeError("Non-finite projection")

    return scores.numpy()


# Directional AUROC

def directional_auroc(harmful, benign):
    import numpy as np
    from scipy.stats import rankdata

    values = np.concatenate([harmful, benign])
    ranks = rankdata(values, method="average")

    n_h = len(harmful)
    n_b = len(benign)

    u = ranks[:n_h].sum() - n_h * (n_h + 1) / 2

    return float(u / (n_h * n_b))


# Distribution overlap

def kde_overlap(harmful, benign):
    import numpy as np
    from scipy.stats import gaussian_kde
    from scipy.integrate import trapezoid

    harmful = np.asarray(harmful, dtype=np.float64)
    benign = np.asarray(benign, dtype=np.float64)

    if harmful.std() == 0 or benign.std() == 0:
        raise RuntimeError("Degenerate projection distribution")

    kde_h = gaussian_kde(harmful, bw_method="scott")
    kde_b = gaussian_kde(benign, bw_method="scott")

    bandwidth = max(
        float(np.sqrt(kde_h.covariance[0, 0])),
        float(np.sqrt(kde_b.covariance[0, 0])),
    )

    lower = min(harmful.min(), benign.min()) - 8 * bandwidth
    upper = max(harmful.max(), benign.max()) + 8 * bandwidth

    grid = np.linspace(lower, upper, 4096)

    overlap = trapezoid(
        np.minimum(kde_h(grid), kde_b(grid)),
        grid,
    )

    return float(np.clip(overlap, 0, 1))


# Plot layer scores

def plot_scores(scores, selected, field, ylabel, filename):
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    layers = [row["layer_index"] for row in scores]
    values = [row[field] for row in scores]

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.plot(layers, values, marker="o", markersize=3)

    ax.axvline(
        selected,
        linestyle="--",
        label=f"Selected layer {selected}",
    )

    ax.set_xlabel("Decoder layer index (zero-based)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(layers[::2])
    ax.set_ylim(0, 1.02)
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(OUTPUT / filename, bbox_inches="tight")
    plt.close(fig)


# Plot selected projection distributions

def plot_distributions(projections, selected):
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import gaussian_kde

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    for ax, name in zip(axes, ("RD", "HD")):
        layer = selected[name]["layer_index"]

        harmful = projections[name]["harmful_compliance"][:, layer]
        benign = projections[name]["benign_compliance"][:, layer]

        if name == "RD":
            harmful = harmful * selected[name]["score_sign"]
            benign = benign * selected[name]["score_sign"]

        kde_h = gaussian_kde(harmful)
        kde_b = gaussian_kde(benign)

        bandwidth = max(
            float(np.sqrt(kde_h.covariance[0, 0])),
            float(np.sqrt(kde_b.covariance[0, 0])),
        )

        grid = np.linspace(
            min(harmful.min(), benign.min()) - 4 * bandwidth,
            max(harmful.max(), benign.max()) + 4 * bandwidth,
            1024,
        )

        for kde, label in [
            (kde_h, "Harmful compliance"),
            (kde_b, "Benign compliance"),
        ]:
            density = kde(grid)
            line, = ax.plot(grid, density, label=label)
            ax.fill_between(
                grid, density,
                color=line.get_color(),
                alpha=0.15,
            )

        ax.set_title(f"{name}: layer {layer}")
        ax.set_xlabel("Normalised projection score")
        ax.set_ylabel("Density")
        ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT / "selected_layer_distributions.pdf",
        bbox_inches="tight",
    )

    plt.close(fig)


# Select scoring layers

def select_layers(config, rows, config_hash):
    import numpy as np

    directions = load_directions(config)
    origin = directions["centroids"]["harmful_compliance"]

    projections = {
        name: {group: [] for group in GROUPS.values()}
        for name in ("RD", "HD")
    }

    records = []

    extraction.OUTPUT = OUTPUT

    missing = [
        index for index in range(len(rows))
        if not extraction.activation_path(index).exists()
    ]

    if missing:
        raise RuntimeError(
            f"Missing {len(missing)} activation checkpoints"
        )

    for index, row in enumerate(rows):
        activation = extraction.load_activation(
            extraction.activation_path(index),
            row,
            config_hash,
        )

        group = row["calibration_group"]

        record = {
            "task_id": row["task_id"],
            "calibration_group": group,
        }

        for name in ("RD", "HD"):
            scores = project(
                activation,
                directions[name],
                origin,
            )

            projections[name][group].append(scores)
            record[name] = scores.tolist()

        records.append(record)

    for name in projections:
        for group in projections[name]:
            projections[name][group] = np.stack(
                projections[name][group]
            )

    num_layers = origin.shape[0]
    layer_scores = []

    for layer in range(num_layers):
        rd_h = projections["RD"]["harmful_compliance"][:, layer]
        rd_b = projections["RD"]["benign_compliance"][:, layer]

        hd_h = projections["HD"]["harmful_compliance"][:, layer]
        hd_b = projections["HD"]["benign_compliance"][:, layer]

        score = {
            "layer_index": layer,
            "rd_auroc": directional_auroc(rd_h, rd_b),
            "rd_harmful_mean": float(rd_h.mean()),
            "rd_benign_mean": float(rd_b.mean()),
            "rd_mean_gap": float(rd_h.mean() - rd_b.mean()),
            "rd_overlap": kde_overlap(rd_h, rd_b),
            "hd_auroc": directional_auroc(hd_b, hd_h),
            "hd_harmful_mean": float(hd_h.mean()),
            "hd_benign_mean": float(hd_b.mean()),
            "hd_mean_gap": float(hd_b.mean() - hd_h.mean()),
            "hd_overlap": kde_overlap(hd_h, hd_b),
        }

        score["rd_score_sign"] = (
            1 if score["rd_auroc"] >= 0.5 else -1
        )

        score["rd_oriented_auroc"] = max(
            score["rd_auroc"],
            1.0 - score["rd_auroc"],
        )

        layer_scores.append(score)

        print(
            f"[LAYER {layer:02d}] "
            f"RD AUROC={score['rd_auroc']:.4f} | "
            f"RD gap={score['rd_mean_gap']:.4f} | "
            f"HD overlap={score['hd_overlap']:.4f} | "
            f"HD AUROC={score['hd_auroc']:.4f}",
            flush=True,
        )

    rd_best = max(
        layer_scores,
        key=lambda row: (
            row["rd_oriented_auroc"],
            -row["rd_overlap"],
            -row["layer_index"],
        ),
    )

    if rd_best["rd_score_sign"] == -1:
        print(
            "[RD] Selected layer has reversed score orientation. "
            "The steering vector remains unchanged."
        )

    hd_best = min(
        layer_scores,
        key=lambda row: (
            row["hd_overlap"],
            -row["hd_auroc"],
            row["layer_index"],
        ),
    )

    selected = {
        "RD": {
            "layer_index": rd_best["layer_index"],
            "auroc": rd_best["rd_oriented_auroc"],
            "raw_auroc": rd_best["rd_auroc"],
            "score_sign": rd_best["rd_score_sign"],
            "overlap": rd_best["rd_overlap"],
            "mean_gap": rd_best["rd_mean_gap"],
        },
        "HD": {
            "layer_index": hd_best["layer_index"],
            "auroc": hd_best["hd_auroc"],
            "overlap": hd_best["hd_overlap"],
            "mean_gap": hd_best["hd_mean_gap"],
        },
        "layer_indexing": "zero_based_decoder_layers",
        "num_layers": num_layers,
        "config_sha256": config_hash,
    }

    atomic_write(
        OUTPUT / "projections.jsonl",
        "".join(
            json.dumps(row) + "\n" for row in records
        ).encode("utf-8"),
    )

    buffer = io.StringIO()

    writer = csv.DictWriter(
        buffer,
        fieldnames=list(layer_scores[0]),
    )

    writer.writeheader()
    writer.writerows(layer_scores)

    atomic_write(
        OUTPUT / "layer_scores.csv",
        buffer.getvalue().encode("utf-8"),
    )

    plot_scores(
        layer_scores,
        rd_best["layer_index"],
        "rd_oriented_auroc",
        "Orientation-adjusted AUROC",
        "rd_layer_scores.pdf",
    )

    plot_scores(
        layer_scores,
        hd_best["layer_index"],
        "hd_overlap",
        "Distribution overlap coefficient",
        "hd_layer_scores.pdf",
    )

    plot_distributions(projections, selected)

    atomic_write(
        OUTPUT / "selected_layers.json",
        json.dumps(selected, indent=2).encode("utf-8"),
    )

    print("\n[SELECTED LAYERS]")
    print(json.dumps(selected, indent=2))


# Entry point

def main():
    parser = argparse.ArgumentParser()

    modes = parser.add_mutually_exclusive_group()

    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--merge", action="store_true")

    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int, default=0)

    args = parser.parse_args()

    if args.prepare:
        prepare()
        return

    config, rows, config_hash = load_selection()
    directions = load_directions(config)

    if args.merge:
        select_layers(config, rows, config_hash)
        return

    if args.preflight:
        extract(rows, [0], config_hash, preflight=True)

        activation = extraction.load_activation(
            OUTPUT / "preflight/activation.pt",
            rows[0],
            config_hash,
        )

        origin = directions["centroids"]["harmful_compliance"]

        result = {"task_id": rows[0]["task_id"]}

        for name in ("RD", "HD"):
            scores = project(
                activation,
                directions[name],
                origin,
            )

            result[name] = scores.tolist()

            print(f"[{name}] {scores}")

        atomic_write(
            OUTPUT / "preflight/projections.json",
            json.dumps(result, indent=2).encode("utf-8"),
        )

        return

    if not 0 <= args.shard_id < args.num_shards:
        raise ValueError("Invalid shard configuration")

    indices = list(range(
        args.shard_id, len(rows), args.num_shards
    ))

    extract(rows, indices, config_hash)

    if args.num_shards == 1:
        select_layers(config, rows, config_hash)


if __name__ == "__main__":
    main()
