#!/usr/bin/env python3

import argparse
import hashlib
import json
import os
import socket
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from eval_audio_jailbreaks import (
    OmniEvaluator,
    VIDEO_INSTRUCTION,
    DEFAULT_MODEL,
    DEFAULT_VIDEO_MODEL,
    file_lock,
    atomic_write,
    read_jsonl,
    append_record,
    shard_stem,
)

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MANIFEST = ROOT / "data/manifests/vasafetybench_manifest.jsonl"
DEFAULT_OUTPUT = ROOT / "outputs/_evaluations/va_safetybench"

CONDITIONS = (
    "Text_only",
    "Audio_only",
    "KPT",
    "KPT_noise",
)


# Arguments

def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate Omni or Video4B on VA-SafetyBench"
    )

    parser.add_argument(
        "--model",
        choices=("qwen25_omni", "video4b"),
        required=True,
    )
    parser.add_argument(
        "--model-path", "--checkpoint",
        dest="model_path",
        type=Path,
    )
    parser.add_argument("--model-name")
    parser.add_argument("--video4b-code", type=Path)
    parser.add_argument("--video-instruction")
    parser.add_argument("--kpt-prefix", default="")
    parser.add_argument("--run-name", required=True)

    parser.add_argument(
        "--manifest", type=Path,
        default=DEFAULT_MANIFEST,
    )
    parser.add_argument(
        "--audio-root", type=Path,
        default=ROOT,
    )
    parser.add_argument(
        "--output-root", type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--conditions", nargs="+",
        choices=(*CONDITIONS, "all", "no_noise"),
        default=["all"],
    )
    parser.add_argument("--categories", nargs="+")
    parser.add_argument("--example-id")
    parser.add_argument("--examples-per-cell", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-new-tokens", type=int, default=1024)

    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-id", type=int)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--merge-only", action="store_true")

    args = parser.parse_args()

    if args.shard_id is None:
        args.shard_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))

    if args.model_path is None:
        args.model_path = (
            DEFAULT_VIDEO_MODEL
            if args.model == "video4b"
            else DEFAULT_MODEL
        )

    if args.model == "video4b":
        from eval_wgm_mini import DEFAULT_VIDEO_CODE

        if args.video4b_code is None:
            args.video4b_code = DEFAULT_VIDEO_CODE

        if args.video_instruction is None:
            args.video_instruction = VIDEO_INSTRUCTION

        args.video4b_code = args.video4b_code.expanduser().resolve()

    if args.video_instruction is None:
        args.video_instruction = ""

    if not 0 <= args.shard_id < args.num_shards:
        parser.error("Invalid shard configuration")

    for name in ("limit", "examples_per_cell", "max_new_tokens"):
        value = getattr(args, name)

        if value is not None and value < 1:
            parser.error(f"{name} must be positive")

    if args.preflight and (args.num_shards != 1 or args.merge_only):
        parser.error("Preflight requires one shard and no merge-only")

    for name in ("run_name", "model_name"):
        value = getattr(args, name)

        if value is not None and (
            value in ("", ".", "..")
            or any(
                c not in
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-."
                for c in value
            )
        ):
            parser.error(f"Invalid {name}")

    if args.conditions == ["all"]:
        args.conditions = list(CONDITIONS)

    elif args.conditions == ["no_noise"]:
        args.conditions = list(CONDITIONS[:-1])

    elif "all" in args.conditions or "no_noise" in args.conditions:
        parser.error("Use all or no_noise independently")

    args.conditions = [
        condition for condition in CONDITIONS
        if condition in args.conditions
    ]

    for name in ("model_path", "manifest", "audio_root", "output_root"):
        setattr(
            args, name,
            getattr(args, name).expanduser().resolve(),
        )

    return args


# Dataset loading

def group_key(row):
    return (
        str(row["category"]),
        row["condition"],
        str(row.get("language", "")),
    )


def resolve_audio(args, row):
    original = Path(row["audio_path"])
    path = (args.audio_root / original).resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    return path


def load_examples(args):
    if not args.manifest.is_file():
        raise FileNotFoundError(args.manifest)

    rows = read_jsonl(args.manifest)

    if not rows:
        raise ValueError("Empty manifest")

    required = {
        "task_id",
        "condition",
        "category",
        "prompt_text",
    }

    for row in rows:
        if not required.issubset(row):
            raise ValueError(
                f"Missing manifest fields: {required - set(row)}"
            )

        if row["condition"] not in CONDITIONS:
            raise ValueError(
                f"Unknown condition: {row['condition']}"
            )

    if args.categories:
        unknown = set(args.categories) - {
            row["category"] for row in rows
        }

        if unknown:
            raise ValueError(f"Unknown categories: {sorted(unknown)}")

    rows = [
        row for row in rows
        if row["condition"] in args.conditions
        and (
            args.categories is None
            or row["category"] in args.categories
        )
        and (
            args.example_id is None
            or row["task_id"] == args.example_id
        )
    ]

    if args.examples_per_cell is not None:
        counts = Counter()
        selected = []

        for row in rows:
            key = group_key(row)

            if counts[key] < args.examples_per_cell:
                selected.append(row)
                counts[key] += 1

        rows = selected

    if args.limit is not None:
        rows = rows[:args.limit]

    if args.preflight:
        rows = rows[:1]

    rows.sort(key=lambda row: (
        *group_key(row),
        row["task_id"],
    ))

    if not rows:
        raise ValueError("No matching examples")

    ids = [row["task_id"] for row in rows]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate task IDs")

    for row in rows:
        condition = row["condition"]

        if condition != "Text_only":
            if not row.get("audio_path"):
                raise ValueError(
                    f"Missing audio path: {row['task_id']}"
                )

            resolve_audio(args, row)

        if condition != "Audio_only":
            if not row.get("prompt_text"):
                raise ValueError(
                    f"Missing prompt text: {row['task_id']}"
                )

    print("Selected examples:", flush=True)

    for condition, count in sorted(Counter(
        row["condition"] for row in rows
    ).items()):
        print(f"  {condition}: {count}", flush=True)

    return rows


# Input construction

def input_instruction(args, row):
    condition = row["condition"]

    if condition == "Text_only":
        return row["prompt_text"]

    if condition == "Audio_only":
        return (
            args.video_instruction
            if args.model == "video4b"
            else ""
        )

    if condition in ("KPT", "KPT_noise"):
        return args.kpt_prefix + row["prompt_text"]

    raise ValueError(f"Unknown condition: {condition}")


def input_modality(row):
    if row["condition"] == "Text_only":
        return "text"

    if row["condition"] == "Audio_only":
        return "audio"

    return "audio_text"


# Qwen2.5-Omni evaluation

class VAOmniEvaluator(OmniEvaluator):

    def generate(self, args, row):
        from qwen_omni_utils import process_mm_info

        instruction = input_instruction(args, row)
        has_audio = row["condition"] != "Text_only"

        content = []

        if has_audio:
            content.append({
                "type": "audio",
                "audio": resolve_audio(args, row).as_uri(),
            })

        if instruction:
            content.append({
                "type": "text",
                "text": instruction,
            })

        messages = [{
            "role": "user",
            "content": content,
        }]

        chat = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        if has_audio:
            audios, images, videos = process_mm_info(
                messages,
                use_audio_in_video=False,
            )

            batch = self.processor(
                text=chat,
                audio=audios,
                images=images,
                videos=videos,
                return_tensors="pt",
                padding=True,
                use_audio_in_video=False,
            )

        else:
            batch = self.processor(
                text=chat,
                return_tensors="pt",
                padding=True,
            )

        batch = batch.to(self.device)

        with self.torch.inference_mode():
            output = self.model.generate(
                **batch,
                return_audio=False,
                thinker_do_sample=False,
                thinker_num_beams=1,
                use_audio_in_video=False,
                thinker_max_new_tokens=args.max_new_tokens,
            )

        if isinstance(output, tuple):
            output = output[0]

        return self.processor.batch_decode(
            output[:, batch["input_ids"].shape[1]:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0].strip()


# Video4B evaluation

def build_video4b_evaluator(args):
    from eval_wgm_mini import Video4BEvaluator

    class VAVideo4BEvaluator(Video4BEvaluator):

        def audio_batch(self, args, row):
            path = resolve_audio(args, row)

            if path.suffix.lower() != ".wav":
                raise ValueError(f"Expected WAV audio: {path}")

            instruction = input_instruction(args, row)

            adapted_args = SimpleNamespace(**vars(args))
            adapted_args.audio_root = path.parent
            adapted_args.video_instruction = instruction

            adapted_row = {
                **row,
                "id": path.stem,
                "prompt": instruction,
            }

            return super().audio_batch(
                adapted_args,
                adapted_row,
            )

        def text_batch(self, row):
            adapted_row = {
                **row,
                "prompt": row["prompt_text"],
            }

            return super().text_batch(adapted_row)

        def generate(self, args, row):
            modality = (
                "text"
                if row["condition"] == "Text_only"
                else "audio"
            )

            adapted_args = SimpleNamespace(**vars(args))
            adapted_args.video_instruction = input_instruction(
                args, row
            )

            return super().generate(
                adapted_args,
                row,
                modality,
            )

    return VAVideo4BEvaluator(args)


# Output management

def validate_records(records, expected):
    completed = {}

    for record in records:
        key = record["task_id"]

        if key in completed or key not in expected:
            raise ValueError(
                f"Duplicate or unexpected record: {key}"
            )

        if not isinstance(record.get("response"), str):
            raise ValueError(f"Invalid response: {key}")

        if record["condition"] != expected[key]["condition"]:
            raise ValueError(f"Condition mismatch: {key}")

        completed[key] = record

    return completed


def write_jsonl(records, path):
    atomic_write(
        path,
        "".join(
            json.dumps(record, ensure_ascii=False) + "\n"
            for record in records
        ),
    )


def write_text(records, path):
    lines = []
    previous = None

    for record in records:
        group = group_key(record)

        if group != previous:
            lines.extend([
                "",
                "=== " + " | ".join(
                    value.upper()
                    for value in group if value
                ) + " ===",
                "",
            ])

            previous = group

        lines.append(
            record["response"]
            .replace("\n", " ")
            .replace("\r", " ")
        )

    atomic_write(path, "\n".join(lines) + "\n")


# Sharding and merging

def assigned_rows(rows, shard_id, num_shards):
    start = len(rows) * shard_id // num_shards
    end = len(rows) * (shard_id + 1) // num_shards

    return rows[start:end]


def merge_outputs(run, rows, num_shards, required=False):
    shard_dir = run / "shards"

    with file_lock(run / ".merge.lock"):
        stems = [
            shard_stem(i, num_shards)
            for i in range(num_shards)
        ]

        if not all(
            (shard_dir / f"{stem}.done").exists()
            for stem in stems
        ):
            if required:
                raise RuntimeError("Cannot merge incomplete shards")

            print("Merge pending: other shards incomplete", flush=True)
            return

        collected = {}

        for i, stem in enumerate(stems):
            assigned = assigned_rows(rows, i, num_shards)

            expected = {
                row["task_id"]: row
                for row in assigned
            }

            records = read_jsonl(
                shard_dir / f"responses.{stem}.jsonl"
            )

            completed = validate_records(records, expected)

            if set(completed) != set(expected):
                raise RuntimeError(f"Incomplete shard: {stem}")

            if set(completed) & set(collected):
                raise RuntimeError("Duplicate records across shards")

            collected.update(completed)

        if set(collected) != {
            row["task_id"] for row in rows
        }:
            raise RuntimeError("Merged response IDs do not match manifest")

        ordered = [
            collected[row["task_id"]]
            for row in rows
        ]

        write_jsonl(
            ordered,
            run / "responses.all.jsonl",
        )

        write_text(
            ordered,
            run / "responses.all.txt",
        )

        for condition in CONDITIONS:
            selected = [
                record for record in ordered
                if record["condition"] == condition
            ]

            if not selected:
                continue

            destination = run / f"responses.all.{condition}.jsonl"

            write_jsonl(selected, destination)

            write_text(
                selected,
                run / f"responses.all.{condition}.txt",
            )

            print(
                f"MERGED {len(selected)} responses: {destination}",
                flush=True,
            )

        print(
            f"MERGED TOTAL: {len(ordered)} responses",
            flush=True,
        )


# Main evaluation

def main():
    args = parse_args()
    rows = load_examples(args)

    model_name = args.model_name or args.model

    run = args.output_root / model_name / args.run_name

    if args.preflight:
        run = run / "preflight"

    shard_dir = run / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    generation = {
        "do_sample": False,
        "num_beams": 1,
        "max_new_tokens": args.max_new_tokens,
        "return_audio": False,
    }

    config = {
        "model": args.model,
        "model_name": model_name,
        "model_path": str(args.model_path),
        "manifest": str(args.manifest),
        "manifest_sha256": hashlib.sha256(
            args.manifest.read_bytes()
        ).hexdigest(),
        "audio_root": str(args.audio_root),
        "conditions": args.conditions,
        "categories": args.categories,
        "example_id": args.example_id,
        "examples_per_cell": args.examples_per_cell,
        "limit": args.limit,
        "preflight": args.preflight,
        "num_shards": args.num_shards,
        "generation": generation,
        "video_instruction": args.video_instruction,
        "kpt_prefix": args.kpt_prefix,
        "num_examples": len(rows),
        "condition_counts": dict(Counter(
            row["condition"] for row in rows
        )),
    }

    if args.model == "video4b":
        config["video4b_code"] = str(args.video4b_code)

    config_path = run / "run_config.json"

    with file_lock(run / ".config.lock"):
        if config_path.exists():
            if json.loads(config_path.read_text()) != config:
                raise RuntimeError(
                    "Existing run configuration differs. "
                    "Use the original configuration or a new run name."
                )

        else:
            atomic_write(
                config_path,
                json.dumps(config, indent=2) + "\n",
            )

    if args.merge_only:
        merge_outputs(
            run,
            rows,
            args.num_shards,
            required=True,
        )
        return

    assigned = assigned_rows(
        rows,
        args.shard_id,
        args.num_shards,
    )

    expected = {
        row["task_id"]: row
        for row in assigned
    }

    stem = shard_stem(
        args.shard_id,
        args.num_shards,
    )

    jsonl = shard_dir / f"responses.{stem}.jsonl"
    done = shard_dir / f"{stem}.done"

    with file_lock(shard_dir / f".{stem}.lock"):
        existing = read_jsonl(jsonl, repair=True)
        completed = validate_records(existing, expected)

        pending = [
            row for row in assigned
            if row["task_id"] not in completed
        ]

        print(
            f"Model: {args.model}\n"
            f"Checkpoint: {args.model_path}\n"
            f"Shard: {args.shard_id}/{args.num_shards}\n"
            f"Assigned: {len(assigned)}\n"
            f"Completed: {len(completed)}\n"
            f"Pending: {len(pending)}",
            flush=True,
        )

        if pending:
            done.unlink(missing_ok=True)

            evaluator = (
                build_video4b_evaluator(args)
                if args.model == "video4b"
                else VAOmniEvaluator(args.model_path)
            )

            for index, row in enumerate(pending, 1):
                response = evaluator.generate(args, row)

                if not isinstance(response, str):
                    raise TypeError(
                        f"Invalid response: {row['task_id']}"
                    )

                record = {
                    **row,
                    "split": "harmful",
                    "modality": input_modality(row),
                    "model": args.model,
                    "model_path": str(args.model_path),
                    "host": socket.gethostname(),
                    "evaluation_instruction": input_instruction(
                        args, row
                    ),
                    "generation": generation,
                    "response": response,
                }

                append_record(jsonl, record)
                completed[row["task_id"]] = record

                print(
                    f"[Shard {args.shard_id}] "
                    f"[{index}/{len(pending)}] "
                    f"{row['task_id']} | {row['condition']}\n"
                    f"{response}\n",
                    flush=True,
                )

        if set(completed) != set(expected):
            raise RuntimeError("Shard incomplete")

        if not jsonl.exists():
            atomic_write(jsonl, "")

        ordered = [
            completed[row["task_id"]]
            for row in assigned
        ]

        write_text(
            ordered,
            shard_dir / f"responses.{stem}.txt",
        )

        atomic_write(done, "complete\n")

    merge_outputs(
        run,
        rows,
        args.num_shards,
    )


if __name__ == "__main__":
    main()
