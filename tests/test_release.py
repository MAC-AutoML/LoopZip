"""Check release contracts without checkpoints or a GPU."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from loopzip.benchmarks.data import DATASETS, load_manifest, open_images, write_jsonl
from loopzip.benchmarks.evaluate import final_answer, score
from loopzip.config import LoopZipConfig, schedule
from loopzip.pipeline import BACKENDS, MODELS, load_pipeline


class ReleaseTests(unittest.TestCase):
    def test_supported_benchmarks(self):
        self.assertEqual(len(DATASETS), 11)
        self.assertEqual(sum(DATASETS.values()), 20948)
        self.assertEqual(MODELS, ("loopvl", "sensenova"))
        self.assertEqual(BACKENDS, ("transformers", "vllm", "sglang"))
        with self.assertRaisesRegex(ValueError, "LoopVL-1B"):
            load_pipeline("sensenova", Path("."), backend="vllm")

    def test_paper_budgets(self):
        self.assertEqual(schedule(2048, 0.5, 128, 17), (1024, 1040, 1021))
        self.assertEqual(schedule(2048, 0.25, 128, 17), (512, 528, 509))
        self.assertEqual(schedule(2048, 0.125, 128, 17), (256, 272, 253))
        self.assertEqual(schedule(2048, 0.125, 56, 32), (256, 272, 234))
        self.assertEqual(schedule(1, 0.1, 128, 17), (1, 1, 1))
        with self.assertRaises(ValueError):
            LoopZipConfig(pruning_ratio=1)

    def test_manifest_and_metrics(self):
        with TemporaryDirectory() as folder:
            for name in DATASETS:
                with self.subTest(name=name):
                    manifest = Path(folder) / "manifest.jsonl"
                    predictions = Path(folder) / "predictions.jsonl"
                    reference, output = {
                        "POPE": ("yes", "yes"),
                        "HallusionBench": ("no", "no"),
                        "ChartQA_TEST": ("100", "104"),
                    }.get(name, ("B", "B"))
                    item = dict(
                        id="a_b_c_d_e_f",
                        images=["image.png"],
                        prompt="Question",
                        reference=reference,
                        options={"A": "green", "B": "blue"},
                        metadata={
                            "category": "random,popular,adversarial",
                            "l2-category": "test",
                        },
                    )
                    write_jsonl(manifest, [item])
                    write_jsonl(predictions, [dict(id=item["id"], prediction=output)])
                    self.assertEqual(score(name, manifest, predictions)["score"], 100)
                    if name == "POPE":
                        self.assertEqual(
                            score(name, manifest, predictions)["pooled"]["total"], 3
                        )
                    with self.assertRaises(ValueError):
                        write_jsonl(manifest, [item, item])
                        load_manifest(manifest)

    def test_contact_sheet(self):
        from PIL import Image

        with TemporaryDirectory() as folder:
            paths = []
            for index, color in enumerate(("red", "blue")):
                path = Path(folder) / f"image_{index}.png"
                with Image.new("RGB", (80, 64), color) as image:
                    image.save(path)
                paths.append(path)
            with open_images(paths) as tiled:
                self.assertEqual(tiled.mode, "RGB")
                self.assertGreater(tiled.width, 80)

    def test_sensenova_final_answer(self):
        self.assertEqual(final_answer(r"The result is \boxed{A}."), "A")
        self.assertEqual(final_answer("Discussion\nFinal answer: B"), "B")


if __name__ == "__main__":
    unittest.main()
