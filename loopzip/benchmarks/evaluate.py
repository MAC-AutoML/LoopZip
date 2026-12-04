"""Score predictions and run reproducible, sharded benchmark inference."""

import hashlib
import json
from pathlib import Path
import re

from .data import DATASETS, load_manifest, open_images, read_jsonl
from .hrbench_matching import can_infer
from .matching import match_answer
from .scoring_helpers import (
    chartqa_hit,
    hallusion_scores,
    percentage,
    pope_scores,
    relaxed_correctness,
)


def final_answer(text):
    boxes = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxes:
        return boxes[-1].strip()
    lines = re.findall(
        r"^\s*(?:\*\*)?(?:final\s+answer|answer|答案)(?:\*\*)?\s*[:：]\s*(.+)$",
        text,
        re.I | re.M,
    )
    if not lines:
        lines = re.findall(
            r"^\s*(?:therefore,?\s*)?(?:the\s+)?(?:correct|final)\s+answer\s+is\s+(.+)$",
            text,
            re.I | re.M,
        )
    return lines[-1].strip(" *$" + chr(96)) if lines else text


def score(dataset, manifest, predictions, *, sense=False, allow_partial=False):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown benchmark {dataset}")
    examples = load_manifest(manifest)
    seen = {}
    for row in read_jsonl(predictions):
        key = str(row["id"])
        if key in seen or key not in examples:
            raise ValueError(f"Unexpected or duplicate prediction {key!r}")
        seen[key] = row
    if (not allow_partial and seen.keys() != examples.keys()) or not seen:
        raise ValueError(f"Prediction coverage {len(seen)}/{len(examples)}")
    records = []
    for key, prediction in seen.items():
        item = examples[key]
        if item.get("reference") is None:
            raise ValueError(f"Missing reference for {dataset} item {key}")
        text = str(prediction["prediction"])
        if sense:
            text = final_answer(text)
        row = dict(item, prediction=text, index=item.get("index", key))
        if dataset == "HRBench4K":
            options = item.get("options")
            if not options:
                raise ValueError(f"HRBench4K item {key} needs its exact option mapping")
            row["correct"] = can_infer(text, dict(options)) == item["reference"]
        else:
            category = str(row.get("metadata", {}).get("category", ""))
            row["correct"], _ = match_answer(
                text, row["reference"], dataset_name=dataset, category=category
            )
        records.append(row)
    if dataset == "ChartQA_TEST":
        metrics = {
            "score": percentage(
                chartqa_hit(row, relaxed_correctness) for row in records
            )
        }
    elif dataset == "POPE":
        metrics = pope_scores(records)
        if not metrics["pooled"]["total"]:
            raise ValueError(
                "POPE entries must provide their categories in metadata.category"
            )
        metrics["score"] = 100 * (metrics["pooled"]["f1"] or 0.0)
    elif dataset == "HallusionBench":
        metrics = hallusion_scores(records)
        metrics["score"] = metrics["leaderboard_Avg"]
    else:
        metrics = {"score": percentage(row["correct"] for row in records)}
    return dict(
        metrics,
        dataset=dataset,
        count=len(records),
        manifest_count=len(examples),
        paper_count=DATASETS[dataset],
    )


def run(
    pipeline,
    manifest,
    output,
    *,
    image_root,
    model,
    temperature,
    top_p,
    seed,
    limit=None,
    fixed_budget=None,
    selection=None,
    ignore_eos=False,
):
    entries = list(load_manifest(manifest).items())
    if selection is not None:
        part, parts = selection
        entries = entries[part::parts]
    if limit is not None:
        entries = entries[:limit]
    if not entries:
        raise ValueError("Requested benchmark shard has no items")
    targets = dict(entries)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    if output.is_file():
        for row in read_jsonl(output):
            key = str(row["id"])
            if key in seen or key not in targets:
                raise ValueError(f"Unexpected or duplicate output record: {key}")
            seen.add(key)
    with output.open("a", encoding="utf-8", buffering=1) as sink:
        for key, entry in entries:
            if key in seen:
                continue
            digest = hashlib.sha256(
                f"{Path(manifest).stem}:{seed}:{key}".encode()
            ).digest()
            item_seed = int.from_bytes(digest[:8], "little") % (2**63)
            with open_images(entry["images"], image_root) as image:
                result = pipeline.generate(
                    image,
                    entry["prompt"],
                    max_new_tokens=fixed_budget
                    or int(entry.get("budget", 1024 if model == "sensenova" else 32)),
                    max_visual_tokens=entry.get("max_visual_tokens"),
                    min_pixels=entry.get("min_pixels"),
                    temperature=temperature,
                    top_p=top_p,
                    seed=item_seed,
                    ignore_eos=ignore_eos,
                )
            row = dict(
                id=key,
                prediction=result.text,
                token_ids=result.token_ids,
                stats=result.stats,
            )
            sink.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return len(entries)
