import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pairwise_agreement import summarize


def fixture(prompt, human, judge, language="bn", models=("model-a", "model-b")):
    # Synthetic unit-test records, not human-annotated research data.
    return {
        "language": language,
        "prompt_id": prompt,
        "model_a": models[0],
        "model_b": models[1],
        "human_preference": human,
        "judge_preference": judge,
    }


class PairwiseAgreementTests(unittest.TestCase):
    def test_agreement_and_ties(self):
        result = summarize(
            [
                fixture("1", "a", "a"),
                fixture("2", "b", "a"),
                fixture("3", "tie", "tie"),
                fixture("4", "b", "b"),
            ]
        )[0]
        self.assertEqual(result["comparisons"], 4)
        self.assertEqual(result["agreement"], 0.75)
        self.assertAlmostEqual(result["cohen_kappa"], 7 / 11)
        self.assertEqual(result["decisive_comparisons"], 3)
        self.assertAlmostEqual(result["decisive_agreement"], 2 / 3)

    def test_flip_display_order(self):
        result = summarize(
            [
                fixture("1", "a", "a"),
                fixture("2", "b", "b", models=("model-b", "model-a")),
            ]
        )[0]
        self.assertEqual(result["confusion"]["a"]["a"], 2)

    def test_duplicate_reversed_pair_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate comparison"):
            summarize(
                [
                    fixture("1", "a", "a"),
                    fixture("1", "b", "b", models=("model-b", "model-a")),
                ]
            )

    def test_missing_and_invalid_values(self):
        for row in (
            fixture("1", None, "a"),
            fixture("1", "n/a", "a"),
            fixture("1", "a", "a", models=("same", "same")),
        ):
            with self.subTest(row=row), self.assertRaises(ValueError):
                summarize([row])
        with self.assertRaisesRegex(ValueError, "no judgment rows"):
            summarize([])

    def test_degenerate_and_language_strata(self):
        bn, en = summarize([fixture("1", "tie", "tie"), fixture("1", "a", "a", "en")])
        self.assertEqual((bn["language"], en["language"]), ("bn", "en"))
        self.assertIsNone(bn["cohen_kappa"])
        self.assertIsNone(bn["decisive_agreement"])

    def test_cli_unicode_and_invalid_input(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "judgments.jsonl"
            path.write_text(
                json.dumps(fixture("প্রম্পট-১", "a", "a"), ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            command = [
                sys.executable,
                str(Path(__file__).with_name("pairwise_agreement.py")),
                str(path),
            ]
            run = subprocess.run(
                command, check=False, capture_output=True, text=True, encoding="utf-8"
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(json.loads(run.stdout)[0]["agreement"], 1)
            path.write_text("not JSON", encoding="utf-8")
            self.assertNotEqual(
                subprocess.run(command, check=False, capture_output=True).returncode, 0
            )


if __name__ == "__main__":
    unittest.main()
