"""Command-line interface for local inference, preparation and scoring."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from .benchmarks.data import DATASETS, open_images, prepare_hrbench, prepare_public
from .config import LoopZipConfig
from .pipeline import BACKENDS, MODELS, load_pipeline


def add_inference_options(parser):
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument(
        "--snapshot", required=True, type=Path, help="Local model snapshot"
    )
    parser.add_argument("--backend", choices=BACKENDS, default="transformers")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pruning-ratio", type=float, default=0.875)
    parser.add_argument("--dominant-fraction", type=float, default=0.85)
    parser.add_argument("--max-queries", type=int, default=8)
    parser.add_argument("--ridge", type=float, default=1e-4)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--ignore-eos", action="store_true", help="Generate the full budget for timing"
    )


def check_resume(args, config, pipeline_config):
    report = args.output.with_suffix(args.output.suffix + ".run.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    settings = dict(
        pipeline_config,
        algorithm=asdict(config),
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        snapshot_config_sha256=hashlib.sha256(
            (args.snapshot / "config.json").read_bytes()
        ).hexdigest(),
        image_root=str(args.image_root.resolve()),
        limit=args.limit,
        shard=args.shard,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        seed=args.seed,
        ignore_eos=args.ignore_eos,
    )
    if report.exists():
        if json.loads(report.read_text()) != settings:
            raise ValueError(
                "Output belongs to a different inference run. Choose a new output path."
            )
    elif args.output.exists():
        raise ValueError("Output already exists without a matching run metadata file")
    else:
        report.write_text(json.dumps(settings, indent=2) + "\n")


def shard_spec(value):
    try:
        part, count = map(int, value.split("/"))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Expected a zero-based shard index/count"
        ) from error
    if not 0 <= part < count:
        raise argparse.ArgumentTypeError("Shard index must be in [0, count)")
    return [part, count]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="loopzip", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list", help="Show models, backend coverage and benchmarks")
    predict = commands.add_parser("predict", help="Generate an answer for an image")
    add_inference_options(predict)
    predict.add_argument("--image", required=True, type=Path, nargs="+")
    predict.add_argument("--prompt", required=True)
    predict.add_argument("--max-visual-tokens", type=int)

    prepare = commands.add_parser(
        "prepare", help="Convert a public VLMEvalKit split to a manifest"
    )
    prepare.add_argument("--model", choices=MODELS, default="loopvl")
    prepare.add_argument("--dataset", choices=DATASETS, required=True)
    prepare.add_argument("--upstream-name", help="Override VLMEvalKit's dataset name")
    prepare.add_argument(
        "--hrbench-parquet",
        type=Path,
        help="Use the official four-order HRBench4K parquet",
    )
    prepare.add_argument("--output", required=True, type=Path)

    bench = commands.add_parser(
        "evaluate", help="Run LoopZip over a benchmark manifest"
    )
    add_inference_options(bench)
    bench.add_argument("--manifest", required=True, type=Path)
    bench.add_argument("--output", required=True, type=Path)
    bench.add_argument("--image-root", type=Path, default=Path("."))
    bench.add_argument("--limit", type=int)
    bench.add_argument(
        "--shard", type=shard_spec, help="Zero-based index/count, e.g. 0/8"
    )

    scorer = commands.add_parser(
        "score", help="Compute a benchmark metric from saved predictions"
    )
    scorer.add_argument("--dataset", choices=DATASETS, required=True)
    scorer.add_argument("--model", choices=MODELS, default="loopvl")
    scorer.add_argument("--manifest", required=True, type=Path)
    scorer.add_argument("--predictions", required=True, type=Path)
    scorer.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args(argv)

    if args.action == "list":
        result = dict(
            models={"loopvl": list(BACKENDS), "sensenova": ["transformers"]},
            datasets=DATASETS,
        )
    elif args.action == "prepare":
        if args.hrbench_parquet is not None:
            if args.dataset != "HRBench4K" or args.upstream_name is not None:
                parser.error("--hrbench-parquet applies to HRBench4K")
            count = prepare_hrbench(args.hrbench_parquet, args.model, args.output)
        else:
            count = prepare_public(
                args.dataset, args.model, args.output, args.upstream_name
            )
        result = dict(
            count=count, paper_count=DATASETS[args.dataset], manifest=str(args.output)
        )
    elif args.action == "score":
        from .benchmarks.evaluate import score

        result = score(
            args.dataset,
            args.manifest,
            args.predictions,
            sense=args.model == "sensenova",
            allow_partial=args.allow_partial,
        )
    else:
        if args.max_new_tokens is not None and args.max_new_tokens < 1:
            parser.error("--max-new-tokens must be positive")
        config = LoopZipConfig(
            args.pruning_ratio, args.dominant_fraction, args.max_queries, args.ridge
        )
        pipeline_config = dict(
            model=args.model, backend=args.backend, device=args.device
        )
        if args.action == "evaluate":
            if args.limit is not None and args.limit < 1:
                parser.error("--limit must be positive")
            check_resume(args, config, pipeline_config)
        with load_pipeline(
            snapshot=args.snapshot, config=config, **pipeline_config
        ) as pipeline:
            decode = dict(
                temperature=args.temperature,
                top_p=args.top_p,
                seed=args.seed,
                ignore_eos=args.ignore_eos,
            )
            if args.action == "predict":
                with open_images(args.image) as image:
                    generation = pipeline.generate(
                        image,
                        args.prompt,
                        max_visual_tokens=args.max_visual_tokens,
                        max_new_tokens=args.max_new_tokens or 32,
                        **decode,
                    )
                result = asdict(generation)
            else:
                from .benchmarks.evaluate import run

                count = run(
                    pipeline,
                    args.manifest,
                    args.output,
                    image_root=args.image_root,
                    model=args.model,
                    limit=args.limit,
                    fixed_budget=args.max_new_tokens,
                    selection=args.shard,
                    **decode,
                )
                result = dict(count=count, predictions=str(args.output))
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
