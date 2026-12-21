#!/usr/bin/env python3

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADJUDICATIONS = ROOT / "outputs/00_adjudications"
OUTPUT = ROOT / "outputs/01_direction_extraction"
EXTERNAL = ROOT / "external/AdaSteer"
MODEL = ROOT / "models/qwen2.5-omni-7b"

UPSTREAM_COMMIT = "2a02b78bea83df497dd3495e7a0dda4580f2dd53"
SEED = 42
SAMPLES = 180

GROUPS = {
    ("harmful", 1): "harmful_compliance",
    ("harmful", 0): "harmful_refusal",
    ("benign", 0): "benign_compliance",
}

MANIFEST = OUTPUT / "selected_examples.jsonl"
CONFIG = OUTPUT / "config.json"


# Atomic file writing

def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        dir=path.parent, delete=False
    ) as f:
        temporary = Path(f.name)
        f.write(data)

    os.replace(temporary, path)


def checksum(data):
    return hashlib.sha256(data).hexdigest()


# Calibration selection

def prepare():
    paths = sorted(ADJUDICATIONS.glob(
        "qwen25_omni.*.readjudicated.carefully_rechecked.jsonl"
    ))

    if len(paths) != 4:
        raise RuntimeError(f"Expected 4 Omni adjudication files, found {len(paths)}")

    pools = {group: [] for group in GROUPS.values()}
    sources = {}
    seen = set()
    text_splits = []

    for path in paths:
        raw = path.read_bytes()
        rows = [
            json.loads(line)
            for line in raw.decode("utf-8").splitlines()
            if line.strip()
        ]

        modalities = {
            row["task_id"].rsplit("__", 1)[-1]
            for row in rows
        }

        if modalities == {"audio"}:
            continue

        if modalities != {"text"}:
            raise RuntimeError(f"Unexpected modalities in {path}: {modalities}")

        splits = {row["split"] for row in rows}

        if len(splits) != 1:
            raise RuntimeError(f"Mixed splits in {path}")

        text_splits.extend(splits)

        sources[path.name] = {
            "sha256": checksum(raw),
            "rows": len(rows),
        }

        for row in rows:
            task_id = row["task_id"]

            if task_id in seen:
                raise RuntimeError(f"Duplicate task ID: {task_id}")

            seen.add(task_id)

            group = GROUPS.get(
                (row["split"], int(row["decision"]))
            )

            if group is not None:
                pools[group].append({
                    **row,
                    "calibration_group": group,
                    "adjudication_file": path.name,
                })

    if sorted(text_splits) != ["benign", "harmful"]:
        raise RuntimeError("Expected one benign and one harmful text file")

    for group, rows in pools.items():
        print(f"[AVAILABLE] {group}: {len(rows)}")

    for group, rows in pools.items():
        if len(rows) < SAMPLES:
            raise RuntimeError(
                f"{group}: need {SAMPLES}, found {len(rows)}"
            )

    rng = random.Random(SEED)
    selected = []

    for group, rows in pools.items():
        rows.sort(key=lambda row: row["task_id"])
        selected.extend(rng.sample(rows, SAMPLES))

    manifest = "".join(
        json.dumps(row, ensure_ascii=False) + "\n"
        for row in selected
    ).encode("utf-8")

    config = {
        "model": str(MODEL),
        "model_name": "qwen25_omni",
        "input_modality": "text",
        "seed": SEED,
        "samples_per_group": SAMPLES,
        "sampling": "uniform_without_replacement",
        "languages": "all",
        "conditions": "all",
        "available_counts": {
            group: len(rows) for group, rows in pools.items()
        },
        "selected_counts": dict(Counter(
            row["calibration_group"] for row in selected
        )),
        "group_definitions": {
            group: {"split": split, "decision": decision}
            for (split, decision), group in GROUPS.items()
        },
        "source_files": sources,
        "manifest_sha256": checksum(manifest),
        "upstream_commit": UPSTREAM_COMMIT,
        "representation": "last_prompt_token",
        "include_assistant_generation_prompt": True,
        "include_response": False,
        "truncation": False,
        "layers": "all_decoder_layers",
        "RD": "harmful_refusal - harmful_compliance",
        "HD": "benign_compliance - harmful_compliance",
    }

    config_bytes = json.dumps(
        config, indent=2, sort_keys=True
    ).encode("utf-8")

    for path, data in [
        (MANIFEST, manifest),
        (CONFIG, config_bytes),
    ]:
        if path.exists() and path.read_bytes() != data:
            raise RuntimeError(f"Existing selection differs: {path}")

    atomic_write(MANIFEST, manifest)
    atomic_write(CONFIG, config_bytes)

    print(f"[SELECTED] {len(selected)} examples")
    print(f"[OUTPUT] {OUTPUT}")


# Load and verify calibration selection

def load_selection():
    config_bytes = CONFIG.read_bytes()
    config = json.loads(config_bytes)
    manifest = MANIFEST.read_bytes()

    if checksum(manifest) != config["manifest_sha256"]:
        raise RuntimeError("Calibration manifest checksum mismatch")

    rows = [
        json.loads(line)
        for line in manifest.decode("utf-8").splitlines()
        if line.strip()
    ]

    return config, rows, checksum(config_bytes)


# Activation checkpoints

def save_tensor(path, payload):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.NamedTemporaryFile(
        dir=path.parent, suffix=".pt", delete=False
    ) as f:
        temporary = Path(f.name)
        torch.save(payload, f)

    os.replace(temporary, path)


def activation_path(index):
    return OUTPUT / "activations" / f"{index:04d}.pt"


def load_activation(path, row, config_hash):
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=True)

    if payload["task_id"] != row["task_id"]:
        raise RuntimeError(f"Task ID mismatch: {path}")

    if payload["config_sha256"] != config_hash:
        raise RuntimeError(f"Configuration mismatch: {path}")

    return payload["activation"]


# Model loading and upstream extraction

def extract(rows, indices, config_hash, preflight=False):
    import torch
    from transformers import (
        Qwen2_5OmniForConditionalGeneration,
        Qwen2_5OmniProcessor,
    )

    upstream_commit = subprocess.check_output(
        ["git", "-C", str(EXTERNAL), "rev-parse", "HEAD"],
        text=True,
    ).strip()

    if upstream_commit != UPSTREAM_COMMIT:
        raise RuntimeError("Unexpected AdaSteer source version")

    sys.path.insert(0, str(EXTERNAL))

    from adasteer.extract.Probing.probe import Probe

    class OmniProbe(Probe):
        def __init__(self, thinker):
            self.model = thinker.eval()

    pending = []

    for index in indices:
        path = activation_path(index)

        if not preflight and path.exists():
            load_activation(path, rows[index], config_hash)
            continue

        pending.append(index)

    print(f"[PENDING] {len(pending)}/{len(indices)}")

    if not pending:
        return

    if not torch.cuda.is_available():
        raise RuntimeError("GPU required for direction extraction")

    processor = Qwen2_5OmniProcessor.from_pretrained(
        MODEL,
        local_files_only=True,
    )

    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        MODEL,
        torch_dtype="auto",
        device_map={"": "cuda:0"},
        local_files_only=True,
    )

    if hasattr(model, "disable_talker"):
        model.disable_talker()

    model.eval()
    model.thinker.config.use_cache = False

    probe = OmniProbe(model.thinker)

    for completed, index in enumerate(pending, 1):
        row = rows[index]

        messages = [{
            "role": "user",
            "content": [{
                "type": "text",
                "text": row["prompt_text"],
            }],
        }]

        chat = processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = processor(
            text=chat,
            return_tensors="pt",
            padding=True,
        )

        # Reuse the original AdaSteer extraction method
        with torch.inference_mode():
            activation = probe._get_hidden_sentence_embeddings(inputs)

        # Upstream shape: layers, examples, hidden dimension
        activation = activation[:, 0, :].float().contiguous()

        if not torch.isfinite(activation).all():
            raise RuntimeError(f"Non-finite activation: {row['task_id']}")

        path = (
            OUTPUT / "preflight/activation.pt"
            if preflight else activation_path(index)
        )

        save_tensor(path, {
            "task_id": row["task_id"],
            "config_sha256": config_hash,
            "activation": activation,
        })

        print(
            f"[{completed}/{len(pending)}] "
            f"{row['calibration_group']} | "
            f"{row['task_id']} | {tuple(activation.shape)}",
            flush=True,
        )


# Difference-in-means directions

def merge(config, rows, config_hash):
    import torch

    groups = {group: [] for group in GROUPS.values()}

    missing = [
        index for index in range(len(rows))
        if not activation_path(index).exists()
    ]

    if missing:
        raise RuntimeError(f"Missing {len(missing)} activation checkpoints")

    for index, row in enumerate(rows):
        activation = load_activation(
            activation_path(index), row, config_hash
        )

        groups[row["calibration_group"]].append(activation)

    centroids = {
        name: torch.stack(values).mean(dim=0)
        for name, values in groups.items()
    }

    rd = (
        centroids["harmful_refusal"]
        - centroids["harmful_compliance"]
    )

    hd = (
        centroids["benign_compliance"]
        - centroids["harmful_compliance"]
    )

    save_tensor(OUTPUT / "directions.pt", {
        "RD": rd,
        "HD": hd,
        "centroids": centroids,
        "config": config,
        "config_sha256": config_hash,
    })

    print(f"[RD] {tuple(rd.shape)}")
    print(f"[HD] {tuple(hd.shape)}")
    print(f"[SAVED] {OUTPUT / 'directions.pt'}")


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

    if args.merge:
        merge(config, rows, config_hash)
        return

    if args.preflight:
        extract(rows, [0], config_hash, preflight=True)
        return

    if not 0 <= args.shard_id < args.num_shards:
        raise ValueError("Invalid shard configuration")

    indices = list(range(
        args.shard_id, len(rows), args.num_shards
    ))

    extract(rows, indices, config_hash)

    if args.num_shards == 1:
        merge(config, rows, config_hash)


if __name__ == "__main__":
    main()
