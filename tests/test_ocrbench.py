import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from evaluation import answers, ocrbench, runner
from evaluation.pyvision import boxes


class TestOCRBench(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.image = self.root / "fixture.png"
        self.image.write_bytes(b"test-image")
        self.manifest = self.root / "input.json"
        self.manifest.write_text(json.dumps([
            {"question_id": i, "text": "Read this.", "image_path": self.image.name,
             "label": "12 mg", "category": "Regular Text Recognition"}
            for i in range(3)
        ]))
        self.rows = runner.load_manifest(self.manifest, "ocrbench")

    def test_prompt_added_once(self):
        self.assertEqual(self.rows[0]["text"], "Read this.\n" + ocrbench.OCR_SUFFIX)
        self.assertEqual(ocrbench.question(self.rows[0]["text"]), self.rows[0]["text"])
        self.assertEqual(self.rows[0]["image_path"], str(self.image))
        self.assertEqual(set(runner.MODELS), {"pixelreasoner", "deepeyesv2", "pyvision"})
        self.assertEqual(set(runner.DATASETS), {"hallusionbench", "ocrbench"})

    def test_submitted_text_only(self):
        parse = ocrbench.explicit_answer
        expr = r"\frac{3}{4}"
        self.assertEqual(parse("pyvision", {"predicted_answer": boxes(r"\boxed{\frac{3}{4}}")}), expr)
        record = {"answer_parse_valid": True, "stop_reason": "final_answer",
                  "final_response": r"<think>1</think>\boxed{NO. 42, 2%}"}
        self.assertEqual(parse("pixelreasoner", record), "NO. 42, 2%")
        self.assertEqual(parse("pixelreasoner", dict(record, stop_reason="tool_limit")), "")
        self.assertEqual(parse("pyvision", {"predicted_answer": [], "final_response": "12 mg"}), "")

    @patch.object(answers, "build_opener")
    def test_only_unsubmitted_nonfailed_item_is_retried(self, opener):
        opener.return_value.open.return_value.__enter__.return_value.read.return_value = json.dumps({
            "choices": [{"message": {"content": "<think>skip</think>12 mg"}}],
        })
        records = [
            {"id": "0", "answer_parse_valid": True, "prediction": "12"},
            {"id": "1", "answer_parse_valid": False},
            {"id": "2", "status": "technical_failure"},
        ]
        metrics = answers.finalize("ocrbench", "deepeyesv2", self.rows, records, self.root,
                                   base_url="http://localhost", model="test")
        opener.return_value.open.assert_called_once()
        payload = json.loads(opener.return_value.open.call_args.args[0].data)
        self.assertEqual(payload["max_tokens"], 256)
        self.assertEqual(payload["temperature"], 0)
        self.assertNotIn("forced_choices", payload)
        content = payload["messages"][0]["content"]
        self.assertEqual(content[1]["text"], self.rows[1]["text"] + "\n" + ocrbench.DIRECT_PROMPT)
        self.assertNotIn("12 mg", str(payload))
        self.assertEqual(metrics["total"], 3)
        self.assertEqual(metrics["first_pass_correct"], 0)
        self.assertEqual(metrics["direct_attempted"], 1)
        self.assertEqual(metrics["direct_correct"], 1)
        self.assertEqual(metrics["correct"], 1)
        self.assertEqual(metrics["technical_failures"], 1)
        self.assertEqual(metrics["official_aggregate"]["score"], 1)
        results = json.loads((self.root / "direct_answer/scored_results.json").read_text())
        self.assertEqual([r["answer"] for r in results], ["12", "12 mg", ""])
