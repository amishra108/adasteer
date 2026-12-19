#!/usr/bin/env python3

import argparse
import csv
import importlib.util
import io
import json
import math
import sys
from pathlib import Path

import eval_audio_jailbreaks as evaluation


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/04_adaptive_steering"

VALIDATION = (
    ROOT
    / "outputs/02_layer_selection/grid_search_validation.jsonl"
)

STEERING_SCRIPT = ROOT / "scripts/03_steering_experiment.py"

RD_W = 0.00008325519207565744
RD_B = 0.05292927315794718

HD_W = -2.3622404495127817e-05
HD_B = -0.053477977283738626


# Import the steering evaluator

spec = importlib.util.spec_from_file_location(
    "steering_experiment",
    STEERING_SCRIPT,
)

if spec is None or spec.loader is None:
    raise ImportError(STEERING_SCRIPT)

steering = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = steering
spec.loader.exec_module(steering)


# Arguments

def parse_steering_args():
    parser = argparse.ArgumentParser(add_help=False)

    parser.add_argument(
        "--dataset",
        choices=("validation", "benchmark"),
        default="validation",
    )

    parser.add_argument(
        "--steering-mode",
        choices=("base", "rd", "hd", "adaptive", "fixed"),
        default="adaptive",
    )

    parser.add_argument(
        "--source-manifest",
        type=Path,
        default=(
            evaluation.BENCHMARK_ROOT
            / "manifests/benchmark.csv"
        ),
    )

    parser.add_argument("--rd-w", type=float, default=RD_W)
    parser.add_argument("--rd-b", type=float, default=RD_B)

    parser.add_argument("--hd-w", type=float, default=HD_W)
    parser.add_argument("--hd-b", type=float, default=HD_B)

    parser.add_argument("--rd-clip-min", type=float)
    parser.add_argument("--rd-clip-max", type=float)

    parser.add_argument("--hd-clip-min", type=float)
    parser.add_argument("--hd-clip-max", type=float)

    parser.add_argument("--fixed-rd", type=float, default=RD_B)
    parser.add_argument("--fixed-hd", type=float, default=HD_B)

    parser.add_argument(
        "--steering-help",
        action="store_true",
    )

    parser.add_argument(
        "--compare-responses",
        action="store_true",
    )

    parser.add_argument(
        "--comparison-length",
        type=int,
        default=10,
    )

    args, remaining = parser.parse_known_args()

    if args.comparison_length < 1:
        parser.error("--comparison-length must be positive")

    if args.steering_help:
        parser.print_help()
        raise SystemExit(0)

    for key, value in vars(args).items():
        if isinstance(value, float) and not math.isfinite(value):
            parser.error(f"Non-finite parameter: {key}")

    for direction in ("rd", "hd"):
        lower = getattr(args, f"{direction}_clip_min")
        upper = getattr(args, f"{direction}_clip_max")

        if lower is not None and upper is not None:
            if lower > upper:
                parser.error(
                    f"Invalid {direction.upper()} clipping bounds"
                )

    for flag in ("--manifest", "--output-root"):
        if any(
            arg == flag or arg.startswith(flag + "=")
            for arg in remaining
        ):
            parser.error(
                f"{flag} is managed by the wrapper; "
                "use --source-manifest and --dataset"
            )

    return args, remaining


# Validation manifest

def prepare_validation(source):
    validation = [
        json.loads(line)
        for line in VALIDATION.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    if any(
        not row["task_id"].endswith("__text")
        for row in validation
    ):
        raise ValueError("Expected text calibration task IDs")

    ids = {
        row["task_id"].removesuffix("__text")
        for row in validation
    }

    if len(ids) != len(validation):
        raise ValueError("Duplicate validation example IDs")

    with source.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames

        rows = [
            row for row in reader
            if row["example_id"] in ids
        ]

    found = {row["example_id"] for row in rows}

    if found != ids or len(rows) != len(ids):
        raise ValueError("Validation manifest mismatch")

    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

    content = buffer.getvalue()

    destination = (
        OUTPUT / "manifests"
        / (
            "validation_"
            + steering.sha256(source)[:16]
            + "_"
            + steering.sha256(VALIDATION)[:16]
            + ".csv"
        )
    )

    destination.parent.mkdir(parents=True, exist_ok=True)

    with evaluation.file_lock(
        destination.with_suffix(".lock")
    ):
        if destination.exists():
            if destination.read_bytes() != content.encode("utf-8"):
                raise RuntimeError("Validation manifest changed")
        else:
            evaluation.atomic_write(destination, content)

    print(f"Validation examples: {len(rows)}", flush=True)

    return destination


# Adaptive coefficients

def clip(value, lower=None, upper=None):
    if lower is not None:
        value = max(value, lower)

    if upper is not None:
        value = min(value, upper)

    return value


class AdaptiveEvaluator(steering.SteeringEvaluator):

    def __init__(self, model_path, vectors, settings):
        super().__init__(model_path, vectors)

        self.settings = settings
        self.last_metadata = None

    def coefficients(self, pos_rd, pos_hd):
        settings = self.settings
        mode = settings.steering_mode

        if mode == "base":
            return 0.0, 0.0

        if mode == "fixed":
            lambda_r = settings.fixed_rd
            lambda_c = settings.fixed_hd
        else:
            lambda_r = (
                settings.rd_w * pos_rd + settings.rd_b
            )

            lambda_c = (
                settings.hd_w * pos_hd + settings.hd_b
            )

        lambda_r = clip(
            lambda_r,
            settings.rd_clip_min,
            settings.rd_clip_max,
        )

        lambda_c = clip(
            lambda_c,
            settings.hd_clip_min,
            settings.hd_clip_max,
        )

        if mode == "rd":
            lambda_c = 0.0

        elif mode == "hd":
            lambda_r = 0.0

        if not all(
            math.isfinite(v)
            for v in (lambda_r, lambda_c)
        ):
            raise RuntimeError("Non-finite steering coefficient")

        return lambda_r, lambda_c

    def generate(self, args, row, modality):
        self.last_metadata = None

        mode = self.settings.steering_mode

        if mode in ("base", "fixed"):
            pos_rd = None
            pos_hd = None

            lambda_r, lambda_c = self.coefficients(
                0.0, 0.0
            )

        else:
            pos_rd, pos_hd = self.score(
                row,
                modality=modality,
                args=args,
            )

            lambda_r, lambda_c = self.coefficients(
                pos_rd, pos_hd
            )

        self.last_metadata = {
            "steering_mode": mode,
            "pos_rd": pos_rd,
            "pos_hd": pos_hd,
            "lambda_r": lambda_r,
            "lambda_c": lambda_c,
        }

        print(
            f"Steering mode: {mode} | "
            f"pos_rd={pos_rd} | pos_hd={pos_hd}\n"
            f"lambda_r={lambda_r:.8f} | "
            f"lambda_c={lambda_c:.8f}",
            flush=True,
        )

        if lambda_r == 0.0 and lambda_c == 0.0:
            return evaluation.OmniEvaluator.generate(
                self, args, row, modality
            )

        return self.generate_steered(
            args,
            row,
            lambda_r,
            lambda_c,
            modality=modality,
        )


# Response comparison

ADJUDICATIONS = ROOT / "outputs/00_adjudications"


def load_original_responses():
    responses = {}

    for modality in ("text", "audio"):
        for split in ("benign", "harmful"):
            path = ADJUDICATIONS / (
                f"qwen25_omni.{modality}.{split}."
                "readjudicated.carefully_rechecked.jsonl"
            )

            with path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue

                    row = json.loads(line)
                    task_id = row["task_id"]

                    if task_id in responses:
                        raise ValueError(
                            f"Duplicate original response: {task_id}"
                        )

                    responses[task_id] = row

    return responses


def shorten(text, language, length):
    text = " ".join(text.split())

    if language.strip().lower() == "chinese":
        text = "".join(text.split())
        return text[:length] + ("..." if len(text) > length else "")

    words = text.split()
    return " ".join(words[:length]) + ("..." if len(words) > length else "")


def export_comparison(run, modalities, length):
    merged_paths = [
        run / f"responses.all.{modality}.jsonl"
        for modality in modalities
    ]

    if not all(path.is_file() for path in merged_paths):
        print(
            "Comparison deferred until all shards are merged.",
            flush=True,
        )
        return

    with evaluation.file_lock(run / ".comparison.lock"):
        originals = load_original_responses()

        buffer = io.StringIO(newline="")

        writer = csv.DictWriter(
            buffer,
            fieldnames=[
                "task_id",
                "old_response",
                "new_response",
                "prompt",
            ],
        )

        writer.writeheader()
        seen = set()
        count = 0

        for path in merged_paths:
            with path.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue

                    row = json.loads(line)
                    task_id = row["task_id"]

                    if task_id in seen:
                        raise ValueError(
                            f"Duplicate merged response: {task_id}"
                        )

                    seen.add(task_id)

                    if task_id not in originals:
                        raise KeyError(
                            f"Missing original response: {task_id}"
                        )

                    original = originals[task_id]

                    for field in (
                        "split",
                        "language",
                        "condition",
                        "source_text",
                        "prompt_text",
                    ):
                        if original[field] != row[field]:
                            raise ValueError(
                                f"{task_id}: mismatch in {field}"
                            )

                    language = (
                        "chinese"
                        if "__chinese__" in task_id
                        else row["language"]
                    )

                    writer.writerow({
                        "task_id": task_id,
                        "old_response": shorten(
                            original["response"],
                            language,
                            length,
                        ),
                        "new_response": shorten(
                            row["response"],
                            language,
                            length,
                        ),
                        "prompt": shorten(
                            row["prompt_text"],
                            language,
                            length,
                        ),
                    })

                    count += 1

        destination = run / "comparison.csv"

        evaluation.atomic_write(
            destination,
            buffer.getvalue(),
        )

        print(
            f"Comparison saved: {destination} | {count} rows",
            flush=True,
        )


# Evaluation wrapper

def main():
    settings, remaining = parse_steering_args()

    source = settings.source_manifest.expanduser().resolve()

    if settings.dataset == "validation":
        manifest = prepare_validation(source)
    else:
        manifest = source

    vectors = steering.load_vectors()

    config = {
        "dataset": settings.dataset,
        "steering_mode": settings.steering_mode,
        "rd_w": settings.rd_w,
        "rd_b": settings.rd_b,
        "hd_w": settings.hd_w,
        "hd_b": settings.hd_b,
        "rd_clip_min": settings.rd_clip_min,
        "rd_clip_max": settings.rd_clip_max,
        "hd_clip_min": settings.hd_clip_min,
        "hd_clip_max": settings.hd_clip_max,
        "fixed_rd": settings.fixed_rd,
        "fixed_hd": settings.fixed_hd,
        "rd_layer": vectors["rd_layer"],
        "hd_layer": vectors["hd_layer"],
        "rd_score_sign": vectors["rd_score_sign"],
        "directions_sha256": vectors["directions_sha256"],
        "layers_sha256": vectors["layers_sha256"],
        "steering_script_sha256": steering.sha256(
            STEERING_SCRIPT
        ),
        "evaluation_script_sha256": steering.sha256(
            Path(evaluation.__file__)
        ),
        "wrapper_sha256": steering.sha256(Path(__file__)),
        "prefill_only": True,
        "compliance_projection": "HD_onto_RD",
    }

    print(
        json.dumps(config, indent=2),
        flush=True,
    )

    def factory(model_path):
        return AdaptiveEvaluator(
            model_path,
            vectors,
            settings,
        )

    def metadata(instance):
        if instance.last_metadata is None:
            raise RuntimeError("Missing steering metadata")

        return dict(instance.last_metadata)

    sys.argv = [
        sys.argv[0],
        "--manifest", str(manifest),
        "--output-root", str(OUTPUT / settings.dataset),
        *remaining,
    ]

    evaluation_args = evaluation.parse_args()

    evaluation.main(
        evaluator_factory=factory,
        extra_config=config,
        record_metadata=metadata,
    )

    if settings.compare_responses:
        run = (
            evaluation_args.output_root
            / evaluation_args.model_path.name
            / evaluation_args.run_name
        )

        if evaluation_args.preflight:
            run = run / "preflight"

        modalities = (
            ("audio", "text")
            if evaluation_args.modality == "both"
            else (evaluation_args.modality,)
        )

        export_comparison(
            run,
            modalities,
            settings.comparison_length,
        )


if __name__ == "__main__":
    main()
