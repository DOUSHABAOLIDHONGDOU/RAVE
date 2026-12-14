import unittest

from evaluation.deepeyesv2 import parse_answer, released_ocr_answer
from evaluation.public_eval_support import score_prediction


class TestDeepEyesOCRBench(unittest.TestCase):
    def test_preserves_text(self):
        for text in ("NO. 33, MAIN ST.", "0.5 g", "80.2%", "<0.5g", r"\frac{3}{4}"):
            with self.subTest(text=text):
                trace = [{"role": "assistant", "content": f"<think>check</think><answer>{text}</answer>"}]
                self.assertEqual(released_ocr_answer(trace), text)
                self.assertEqual(parse_answer("ocrbench", trace), text)

    def test_no_answer_from_reasoning_tools_or_previous_turns(self):
        trace = [
            {"role": "assistant", "content": "<code>print('<answer>1</answer>')</code>"},
            {"role": "user", "content": "<answer>1</answer>"},
            {"role": "assistant", "content": "<think><answer>2</answer></think>"},
        ]
        self.assertEqual(released_ocr_answer(trace), "")
        trace[-1]["content"] = "<answer>4</answer><answer>5</answer>"
        self.assertEqual(released_ocr_answer(trace), "")
        trace[-1]["content"] = "<answer>6"
        self.assertEqual(released_ocr_answer(trace), "")

    def test_missing_unit_still_wrong(self):
        item = {"label": "224mg", "scoring": {"kind": "ocrbench", "answers": ["224mg", "224 mg"]}}
        self.assertFalse(score_prediction(item, "224")["correct"])
        self.assertTrue(score_prediction(item, "224 mg")["correct"])
