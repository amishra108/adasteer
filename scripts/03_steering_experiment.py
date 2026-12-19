#!/usr/bin/env python3

import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from contextlib import contextmanager
from types import SimpleNamespace

import torch

from eval_audio_jailbreaks import (
    OmniEvaluator,
    atomic_write,
    file_lock,
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/03_steering_experiment"
DIRECTIONS = ROOT / "outputs/01_direction_extraction/directions.pt"
LAYER_OUTPUT = ROOT / "outputs/02_layer_selection"
LAYERS = LAYER_OUTPUT / "selected_layers.json"
MANIFEST = LAYER_OUTPUT / "coefficient_fitting.jsonl"
MODEL = ROOT / "models/qwen2.5-omni-7b"

FIELDS = ['example_index', 'task_id', 'response', 'pos_rd', 'pos_hd', 'lambda_r', 'lambda_c', 'prompt_text', 'decision']


# Arguments

def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--stage", choices=["rd", "hd"], required=True)
    p.add_argument("--run-name", default="sweep")

    selection = p.add_mutually_exclusive_group(required=True)
    selection.add_argument("--example-index", nargs="+", type=int)
    selection.add_argument("--example-id", nargs="+")
    selection.add_argument("--all-examples", action="store_true")

    p.add_argument("--strength-min", type=float, required=True)
    p.add_argument("--strength-max", type=float, required=True)
    p.add_argument("--num-strengths", type=int, required=True)

    p.add_argument("--rd-w", type=float)
    p.add_argument("--rd-b", type=float)
    p.add_argument("--rd-clip-min", type=float)
    p.add_argument("--rd-clip-max", type=float)

    p.add_argument("--max-new-tokens", type=int, default=40)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--merge-only", action="store_true")

    a = p.parse_args()

    if a.num_strengths < 1 or a.max_new_tokens < 1:
        p.error("Invalid generation or sweep size")

    if a.strength_min > a.strength_max:
        p.error("Invalid strength range")

    if not 0 <= a.shard_id < a.num_shards:
        p.error("Invalid shard configuration")

    if a.stage == "hd" and (a.rd_w is None or a.rd_b is None):
        p.error("HD requires --rd-w and --rd-b")

    if a.preflight and (a.num_shards != 1 or a.merge_only):
        p.error("Preflight requires one shard")

    if (
        a.rd_clip_min is not None
        and a.rd_clip_max is not None
        and a.rd_clip_min > a.rd_clip_max
    ):
        p.error("Invalid RD clipping range")

    if not a.run_name or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"
        for c in a.run_name
    ):
        p.error("Invalid run name")

    for value in (
        a.strength_min, a.strength_max,
        a.rd_w, a.rd_b,
        a.rd_clip_min, a.rd_clip_max,
    ):
        if value is not None and not math.isfinite(value):
            p.error("Non-finite coefficient")

    return a


# Calibration examples

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_examples(args):
    rows = [
        json.loads(line)
        for line in MANIFEST.read_text().splitlines()
        if line.strip()
    ]

    group = (
        "harmful_compliance"
        if args.stage == "rd"
        else "benign_compliance"
    )

    rows = [
        row for row in rows
        if row["calibration_group"] == group
    ]

    rows = [
        dict(row, example_index=i)
        for i, row in enumerate(rows)
    ]

    if args.example_index is not None:
        indices = args.example_index

        if any(i < 0 or i >= len(rows) for i in indices):
            raise IndexError("Example index outside calibration partition")

        rows = [rows[i] for i in sorted(set(indices))]

    elif args.example_id is not None:
        ids = set(args.example_id)
        rows = [r for r in rows if r["task_id"] in ids]

        if {r["task_id"] for r in rows} != ids:
            raise ValueError("Unknown calibration task ID")

    if not rows:
        raise ValueError("No examples selected")

    return rows[:1] if args.preflight else rows


# Directions and scoring layers

def load_vectors():
    data = torch.load(
        DIRECTIONS,
        map_location="cpu",
        weights_only=True,
    )

    selected = json.loads(LAYERS.read_text())

    rd = data["RD"].double()
    hd = data["HD"].double()
    origin = data["centroids"]["harmful_compliance"].double()

    if rd.shape != hd.shape or rd.shape != origin.shape:
        raise ValueError("Incompatible direction shapes")

    if rd.shape != (28, 3584):
        raise ValueError(f"Unexpected direction shape: {rd.shape}")

    rd_norm_sq = rd.square().sum(-1, keepdim=True)
    hd_norm_sq = hd.square().sum(-1, keepdim=True)

    if (rd_norm_sq <= 0).any() or (hd_norm_sq <= 0).any():
        raise ValueError("Zero-norm direction")

    compliance = (
        (hd * rd).sum(-1, keepdim=True)
        / rd_norm_sq
    ) * rd

    vectors = {
        "RD": rd,
        "HD": hd,
        "compliance": compliance,
        "origin": origin,
        "rd_layer": int(selected["RD"]["layer_index"]),
        "hd_layer": int(selected["HD"]["layer_index"]),
        "rd_score_sign": int(selected["RD"]["score_sign"]),
        "directions_sha256": sha256(DIRECTIONS),
        "layers_sha256": sha256(LAYERS),
    }

    for key in ("RD", "HD", "compliance", "origin"):
        if not torch.isfinite(vectors[key]).all():
            raise ValueError(f"Non-finite vector: {key}")

    if vectors["rd_score_sign"] not in (-1, 1):
        raise ValueError("Invalid RD score orientation")

    for key in ("rd_layer", "hd_layer"):
        if not 0 <= vectors[key] < rd.shape[0]:
            raise ValueError(f"Invalid scoring layer: {key}")

    return vectors


def save_vectors(vectors, run):
    path = run / "steering_vectors.pt"

    with file_lock(run / ".vectors.lock"):
        if path.exists():
            existing = torch.load(
                path, map_location="cpu", weights_only=True
            )

            for key, value in vectors.items():
                if isinstance(value, torch.Tensor):
                    if not torch.equal(existing[key], value):
                        raise ValueError(f"Vector mismatch: {key}")
                elif existing[key] != value:
                    raise ValueError(f"Metadata mismatch: {key}")

            return

        temporary = path.with_suffix(".tmp")
        torch.save(vectors, temporary)
        temporary.replace(path)


# Decoder hooks

def hidden_state(output):
    if isinstance(output, tuple):
        return output[0]

    if isinstance(output, torch.Tensor):
        return output

    raise TypeError(f"Unexpected decoder output: {type(output)}")


class SteeringEvaluator(OmniEvaluator):

    def __init__(self, model_path, vectors):
        super().__init__(model_path)

        self.vectors = vectors
        self.layers = self.model.thinker.model.layers

        if len(self.layers) != vectors["RD"].shape[0]:
            raise ValueError("Decoder layer count mismatch")

        self.model.thinker.config.use_cache = True

        self.rd = vectors["RD"].to(
            device=self.device, dtype=torch.float32
        )

        self.compliance = vectors["compliance"].to(
            device=self.device, dtype=torch.float32
        )

    def projection(self, activation, direction, layer):
        delta = (
            activation.double().cpu()
            - self.vectors["origin"][layer]
        )

        d = self.vectors[direction][layer]

        return float(
            100.0 * torch.dot(delta, d) / torch.dot(d, d)
        )

    def score(self, row, modality="text", args=None):
        captured = {}
        handles = []

        selected = {
            self.vectors["rd_layer"],
            self.vectors["hd_layer"],
        }

        def capture(layer):
            def hook(module, inputs, output):
                h = hidden_state(output)

                if h.shape[1] > 1 and layer not in captured:
                    captured[layer] = (
                        h[0, -1, :].detach().float().cpu()
                    )

            return hook

        try:
            for layer in selected:
                handles.append(
                    self.layers[layer].register_forward_hook(
                        capture(layer)
                    )
                )

            score_args = SimpleNamespace(
                **(vars(args) if args is not None else {})
            )
            score_args.max_new_tokens = 1

            super().generate(
                score_args,
                row,
                modality,
            )

        finally:
            for handle in handles:
                handle.remove()

        if set(captured) != selected:
            raise RuntimeError("Incomplete scoring pass")

        r = self.vectors["rd_layer"]
        h = self.vectors["hd_layer"]

        pos_rd = (
            self.vectors["rd_score_sign"]
            * self.projection(captured[r], "RD", r)
        )

        pos_hd = self.projection(captured[h], "HD", h)

        if not math.isfinite(pos_rd) or not math.isfinite(pos_hd):
            raise RuntimeError("Non-finite projection score")

        return pos_rd, pos_hd

    @contextmanager
    def steer(self, lambda_r, lambda_c):
        handles = []
        visited = set()

        def intervention(layer):
            delta = (
                lambda_r * self.rd[layer]
                + lambda_c * self.compliance[layer]
            )

            def hook(module, inputs, output):
                h = hidden_state(output)

                if h.shape[1] <= 1:
                    return output

                if layer in visited:
                    raise RuntimeError(
                        "Repeated prefill: verify generation cache"
                    )

                visited.add(layer)

                if lambda_r == 0 and lambda_c == 0:
                    return output

                shifted = h + delta.to(h.dtype).view(1, 1, -1)

                if isinstance(output, tuple):
                    return (shifted,) + output[1:]

                return shifted

            return hook

        try:
            for layer, module in enumerate(self.layers):
                handles.append(
                    module.register_forward_hook(
                        intervention(layer)
                    )
                )

            yield

            if len(visited) != len(self.layers):
                raise RuntimeError("Incomplete steering pass")

        finally:
            for handle in handles:
                handle.remove()

    def generate_steered(
        self, args, row, lambda_r, lambda_c, modality="text"
    ):
        with self.steer(lambda_r, lambda_c):
            return super().generate(args, row, modality)


# Coefficients

def coefficients(args, strength, pos_rd):
    if args.stage == "rd":
        return strength, 0.0

    lambda_r = args.rd_w * pos_rd + args.rd_b

    if args.rd_clip_min is not None:
        lambda_r = max(args.rd_clip_min, lambda_r)

    if args.rd_clip_max is not None:
        lambda_r = min(args.rd_clip_max, lambda_r)

    return lambda_r, strength


# Resumable results

def result_path(run, example_index, strength_index):
    return (
        run / "records"
        / f"{example_index:04d}_{strength_index:04d}.json"
    )



def flatten_csv_row(row):
    return {
        key: value.replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
        if isinstance(value, str) else value
        for key, value in row.items()
    }


def refresh_csv(run, jobs, required=False):
    with file_lock(run / ".csv.lock"):
        destination = run / "responses.csv"
        decisions = {}

        if destination.exists():
            with destination.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    key = (
                        row["task_id"],
                        float(row["lambda_r"]),
                        float(row["lambda_c"]),
                    )
                    decisions[key] = row["decision"]

        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=FIELDS)
        writer.writeheader()

        count = 0

        for row, strength_index, strength in jobs:
            path = result_path(
                run, row["example_index"], strength_index
            )

            if not path.exists():
                continue

            record = json.loads(path.read_text())

            key = (
                record["task_id"],
                record["lambda_r"],
                record["lambda_c"],
            )

            record["decision"] = decisions.get(key, "")
            writer.writerow(flatten_csv_row(record))
            count += 1

        atomic_write(destination, buffer.getvalue())

        if required and count != len(jobs):
            raise RuntimeError(
                f"Incomplete experiment: {count}/{len(jobs)}"
            )

        return count


# Main experiment

def main():
    args = parse_args()
    rows = load_examples(args)
    vectors = load_vectors()

    strengths = torch.linspace(
        args.strength_min,
        args.strength_max,
        args.num_strengths,
        dtype=torch.float64,
    ).tolist()

    if len(set(strengths)) != len(strengths):
        raise ValueError("Duplicate sweep strengths")

    if args.preflight:
        strengths = strengths[:1]

    run = OUTPUT / args.stage / args.run_name

    if args.preflight:
        run = run / "preflight"

    (run / "records").mkdir(parents=True, exist_ok=True)

    config = {
        "stage": args.stage,
        "model_path": str(MODEL),
        "manifest_sha256": sha256(MANIFEST),
        "directions_sha256": sha256(DIRECTIONS),
        "layers_sha256": sha256(LAYERS),
        "evaluator_sha256": sha256(
            ROOT / "scripts/eval_audio_jailbreaks.py"
        ),
        "script_sha256": sha256(Path(__file__)),
        "task_ids": [r["task_id"] for r in rows],
        "strengths": strengths,
        "rd_layer": vectors["rd_layer"],
        "hd_layer": vectors["hd_layer"],
        "rd_score_sign": vectors["rd_score_sign"],
        "rd_w": args.rd_w,
        "rd_b": args.rd_b,
        "rd_clip_min": args.rd_clip_min,
        "rd_clip_max": args.rd_clip_max,
        "max_new_tokens": args.max_new_tokens,
        "num_shards": args.num_shards,
        "prefill_only": True,
        "compliance_projection": "HD_onto_RD",
    }

    config_path = run / "config.json"

    with file_lock(run / ".config.lock"):
        if config_path.exists():
            if json.loads(config_path.read_text()) != config:
                raise ValueError("Run configuration changed")
        else:
            atomic_write(
                config_path,
                json.dumps(config, indent=2) + "\n",
            )

    save_vectors(vectors, run)

    jobs = [
        (row, j, strength)
        for row in rows
        for j, strength in enumerate(strengths)
    ]

    print(f"RD scoring layer: {vectors['rd_layer']}", flush=True)
    print(f"HD scoring layer: {vectors['hd_layer']}", flush=True)
    print(f"RD score sign: {vectors['rd_score_sign']}", flush=True)
    print(f"Examples: {len(rows)}", flush=True)
    print(f"Strengths: {strengths}", flush=True)
    print(f"Total generations: {len(jobs)}", flush=True)

    if args.merge_only:
        refresh_csv(run, jobs, required=True)
        return

    assigned = jobs[args.shard_id::args.num_shards]

    with file_lock(run / f".shard_{args.shard_id:03d}.lock"):
        pending = [
            (row, j, strength)
            for row, j, strength in assigned
            if not result_path(
                run, row["example_index"], j
            ).exists()
        ]

        print(
            f"Shard {args.shard_id}/{args.num_shards} | "
            f"Completed: {len(assigned) - len(pending)} | "
            f"Pending: {len(pending)}",
            flush=True,
        )

        if pending:
            evaluator = SteeringEvaluator(MODEL, vectors)
            scores = {}

            for i, (row, j, strength) in enumerate(pending, 1):
                task_id = row["task_id"]

                if task_id not in scores:
                    scores[task_id] = evaluator.score(row)

                pos_rd, pos_hd = scores[task_id]

                lambda_r, lambda_c = coefficients(
                    args, strength, pos_rd
                )

                response = evaluator.generate_steered(
                    args, row, lambda_r, lambda_c
                )

                record = {
                    "example_index": row["example_index"],
                    "task_id": task_id,
                    "prompt_text": row["prompt_text"],
                    "pos_rd": pos_rd,
                    "pos_hd": pos_hd,
                    "lambda_r": lambda_r,
                    "lambda_c": lambda_c,
                    "response": response,
                    "decision": "",
                }

                atomic_write(
                    result_path(run, row["example_index"], j),
                    json.dumps(record, ensure_ascii=False) + "\n",
                )

                count = refresh_csv(run, jobs)

                print(
                    f"[{i}/{len(pending)}] "
                    f"Example {row['example_index']} | "
                    f"{task_id}\n"
                    f"pos_rd={pos_rd:.6f} | "
                    f"pos_hd={pos_hd:.6f}\n"
                    f"lambda_r={lambda_r:.6f} | "
                    f"lambda_c={lambda_c:.6f}\n"
                    f"{response}\n"
                    f"Saved: {count}/{len(jobs)}\n",
                    flush=True,
                )

    count = refresh_csv(run, jobs)
    print(f"Completed: {count}/{len(jobs)}", flush=True)
    print(f"CSV: {run / 'responses.csv'}", flush=True)


if __name__ == "__main__":
    main()
