"""Portable JSONL manifests and conversion from public benchmark splits."""

from contextlib import contextmanager
import base64
from collections import Counter
import hashlib
import json
from pathlib import Path

DATASETS = {
    "MMStar": 1500,
    "RealWorldQA": 765,
    "VMCBench_DEV": 1000,
    "AI2D_TEST": 3088,
    "ChartQA_TEST": 2500,
    "HRBench4K": 800,
    "POPE": 5127,
    "HallusionBench": 951,
    "MMMU-Pro": 1730,
    "MathVision": 3040,
    "LogicVista": 447,
}


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON at {path}:{number}") from error
            if not isinstance(row, dict):
                raise ValueError(f"Expected a JSON object at {path}:{number}")
            yield row


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def load_manifest(path):
    entries = {}
    for row in read_jsonl(path):
        key = str(row["id"])
        if key in entries:
            raise ValueError(f"Duplicate item ID {key!r} in {path}")
        if (
            not isinstance(row["prompt"], str)
            or not isinstance(row["images"], list)
            or not row["images"]
        ):
            raise ValueError(f"Item {key} requires a prompt and at least one image")
        entries[key] = row
    if not entries:
        raise ValueError(f"Empty benchmark manifest: {path}")
    return entries


@contextmanager
def open_images(paths, root=None):
    from PIL import Image, ImageOps
    from .contact_sheet import make_contact_sheet

    resolved = [Path(root or ".") / path for path in paths]
    if len(resolved) > 1:
        image = make_contact_sheet([str(p) for p in resolved])
    else:
        with Image.open(resolved[0]) as file:
            image = ImageOps.exif_transpose(file).convert("RGB")
    try:
        yield image
    finally:
        image.close()


def _public_prompt(message, model, dataset):
    image_count = sum(part["type"] == "image" for part in message)
    paths, pieces = [], []
    for part in message:
        if part["type"] == "image":
            paths.append(str(part["value"]))
            if image_count > 1:
                pieces.append(f"[Image {len(paths)}]")
        elif part["type"] == "text":
            pieces.append(str(part["value"]))
    prompt = "\n".join(pieces).strip()
    if model == "sensenova" and dataset == "ChartQA_TEST":
        prompt += "\nGive only the value or label. Write numbers without units or thousands separators."
    elif dataset == "POPE":
        prompt += "\nAnswer yes or no."
    else:
        prompt += "\nAnswer directly and as briefly as possible."
    return paths, prompt


def prepare_public(dataset, model, output, upstream_name=None):
    """Materialize public rows via VLMEvalKit's dataset and image loaders."""
    import pandas as pd

    try:
        from vlmeval.dataset import build_dataset
    except ImportError as error:
        raise RuntimeError(
            "Install VLMEvalKit or supply a prepared JSONL manifest"
        ) from error

    source = build_dataset(upstream_name or dataset)
    if source is None:
        raise ValueError(
            f"VLMEvalKit does not provide this split: {upstream_name or dataset}"
        )
    unique = {}
    for _, record in source.data.iterrows():
        images, prompt = _public_prompt(source.build_prompt(record), model, dataset)
        reference = record.get("answer")
        if pd.api.types.is_scalar(reference) and pd.isna(reference):
            reference = None
        elif hasattr(reference, "tolist"):
            reference = reference.tolist()
        index = str(record["index"])
        metadata = {
            k: str(record[k])
            for k in ("category", "l2-category")
            if k in record and pd.notna(record[k])
        }
        options = {
            c: str(record[c])
            for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            if c in record and pd.notna(record[c])
        }
        key = (tuple(images), prompt, str(reference)) if dataset == "POPE" else index
        if key in unique and dataset == "POPE":
            prev = unique[key]["metadata"].get("category", "").split(",")
            new = metadata.get("category", "").split(",")
            unique[key]["metadata"]["category"] = ",".join(
                sorted(set(filter(None, prev + new)))
            )
            continue
        if key in unique:
            raise ValueError(f"Duplicate public item ID {index!r}")
        entry = dict(
            id=index,
            index=index,
            prompt=prompt,
            images=images,
            reference=reference,
            metadata=metadata,
            options=options,
            budget=1024 if model == "sensenova" else 32,
        )
        if model == "sensenova" and dataset in ("POPE", "ChartQA_TEST"):
            entry["min_pixels"] = 1048576
        if dataset == "HRBench4K":
            entry["max_visual_tokens"] = 8192
        unique[key] = entry
    if not unique:
        raise ValueError(f"No records found for {dataset}")
    write_jsonl(output, unique.values())
    return len(unique)


def prepare_hrbench(parquet, model, output):
    """Prepare the official four-order HRBench4K parquet."""
    import pandas as pd

    frame = pd.read_parquet(parquet).sort_values("index")
    if not frame["index"].is_unique or Counter(frame["cycle_category"]) != {
        i: 200 for i in range(4)
    }:
        raise ValueError(
            "Expected the official 800-row HRBench4K split with four option orders"
        )
    image_dir = Path(output).resolve().parent / "hrbench4k_images"
    image_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for record in frame.to_dict(orient="records"):
        payload = base64.b64decode(record["image"], validate=True)
        image = image_dir / (hashlib.sha256(payload).hexdigest() + ".jpg")
        if not image.exists():
            image.write_bytes(payload)
        options = {key: str(record[key]) for key in "ABCD"}
        prompt = f"Question: {record['question']}\nOptions:\n"
        prompt += "".join(f"{key}. {value}\n" for key, value in options.items())
        prompt += "Please select the correct answer from the options above."
        prompt += "\nAnswer directly and as briefly as possible."
        rows.append(
            dict(
                id=str(record["index"]),
                prompt=prompt,
                images=[str(image)],
                reference=str(record["answer"]),
                options=options,
                max_visual_tokens=8192,
                budget=1024 if model == "sensenova" else 32,
                metadata=dict(
                    category=str(record["category"]),
                    cycle_category=int(record["cycle_category"]),
                ),
            )
        )
    write_jsonl(output, rows)
    return len(rows)
