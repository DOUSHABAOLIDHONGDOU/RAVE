import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation import answers as direct


class TestHallusionBenchDirect(unittest.TestCase):
    def setUp(self):
        workdir = tempfile.TemporaryDirectory()
        self.addCleanup(workdir.cleanup)
        self.path = Path(workdir.name)
        self.image = self.path / "unseen.png"
        self.image.write_bytes(b"test-image")
        self.rows = [{"question_id": str(i), "text": f"Question {i}?", "label": "no", "scoring": {"kind": "yes_no"},
                      "image_path": str(self.image)} for i in (1, 2)]

    def test_only_explicit_answers(self):
        parse = direct.explicit_answer
        self.assertEqual(parse("pyvision", {"predicted_answer": [r"\text{Yes}", "Yes"]}), "yes")
        self.assertEqual(parse("pyvision", {"predicted_answer": ["yes", "no"]}), "")
        self.assertEqual(parse("pixelreasoner", {"final_response": r"Reason... \boxed{No}"}), "no")
        self.assertEqual(parse("pixelreasoner", {"final_response": "Maybe yes", "predicted_answer": "yes"}), "")
        self.assertEqual(parse("deepeyesv2", {"prediction": "yes", "answer_parse_valid": False}), "")

    @patch.object(direct, "request_direct", return_value={"token": "No"})
    def test_only_missing_receives_one_call(self, ask):
        # Q1 is wrong but parseable; Q2 mentions an answer without submitting it.
        raw = [{"question_id": "2", "predicted_answer": [], "final_response": "I thought yes."},
               {"question_id": "1", "predicted_answer": ["Yes"]}]
        source = self.path / "results.json"
        source.write_text(json.dumps(raw))
        metrics = direct.finalize(
            "hallusionbench", "pyvision", self.rows, raw, self.path, base_url="http://localhost", model="stub"
        )
        ask.assert_called_once_with("Question 2?", self.image, base_url="http://localhost",
                                    model="stub", ocr=False)
        self.assertEqual(json.loads(source.read_text()), raw)
        self.assertEqual(metrics["first_pass_correct"], 0)
        self.assertEqual(metrics["direct_correct"], 1)
        self.assertEqual(metrics["correct"], 1)
        self.assertEqual(metrics["unparsed"], 0)

    @patch.object(direct, "request_direct", side_effect=TimeoutError)
    def test_failed_recovery_does_not_drop_rows(self, ask):
        raw = [{"id": "1", "prediction": ""}, {"id": "2", "skipped": True}]
        (self.path / "results.jsonl").write_text("\n".join(map(json.dumps, raw)))
        metrics = direct.finalize(
            "hallusionbench", "deepeyesv2", self.rows, raw, self.path, base_url="http://localhost", model="stub"
        )
        self.assertEqual(ask.call_count, 1)
        self.assertEqual(metrics["completed"], 2)
        self.assertEqual(metrics["technical_failures"], 1)
        self.assertEqual(metrics["unparsed"], 2)
        self.assertEqual(metrics["correct"], 0)

    @patch.object(direct, "request_direct")
    def test_duplicate_rollouts_are_rejected_before_requests(self, ask):
        raw = [{"question_id": "1"}] * 2
        with self.assertRaises(ValueError):
            direct.finalize(
                "hallusionbench", "pyvision", self.rows, raw, self.path, base_url="http://localhost", model="stub"
            )
        ask.assert_not_called()

    @patch.object(direct, "build_opener")
    def test_same_checkpoint_binary_request(self, opener):
        opener.return_value.open.return_value.__enter__.return_value.read.return_value = json.dumps({
            "choices": [{"message": {"content": "Yes"}}],
            "forced_choice_probabilities": {"Yes": .8, "No": .2},
        })
        result = direct.request_direct("Question?", self.image, base_url="http://localhost/v1", model="stub")
        req = opener.return_value.open.call_args.args[0]
        self.assertEqual(req.full_url, "http://localhost/v1/chat/completions")
        payload = json.loads(req.data)
        self.assertEqual(payload["model"], "stub")
        self.assertEqual(payload["forced_choices"], ["Yes", "No"])
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["max_tokens"], 1)
        self.assertEqual(len(payload["messages"]), 1)
        self.assertNotIn("label", payload)
        self.assertNotIn(str(self.image), req.data.decode())
        self.assertEqual(result["token"], "Yes")
