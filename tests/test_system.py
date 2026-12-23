# -*- coding: utf-8 -*-
"""零依赖冒烟/回归测试：python -m unittest discover -s tests -v"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lrrag import config  # noqa: E402
from lrrag.calibration import FeatureCalibrator  # noqa: E402
from lrrag.corpus import load_corpus, load_jsonl  # noqa: E402
from lrrag.evaluate import em, f1, mrr  # noqa: E402
from lrrag.reasoner import MODES, Reasoner  # noqa: E402


class SystemTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = Reasoner()
        cls.r.calibrator = FeatureCalibrator.load(
            os.path.join(ROOT, "experiments", "results", "calibrator.json"))
        cls.test = load_jsonl(os.path.join(config.DATA_DIR, "qa_test.jsonl"))

    def test_dataset_counts(self):
        docs, triples, entities = load_corpus()
        self.assertEqual((len(docs), len(triples), len(entities)), (33, 55, 43))
        self.assertEqual(len(self.test), 29)
        self.assertEqual(sum(1 for q in self.test if not q["answerable"]), 4)
        train = load_jsonl(os.path.join(config.DATA_DIR, "qa_train.jsonl"))
        self.assertEqual(len(train), 12)

    def test_all_modes_return_contract(self):
        q = self.test[0]["question"]
        required = {"question", "mode", "answer", "confidence", "path", "path_nodes",
                    "evidence", "candidates", "abstain", "latency_ms"}
        for mode in MODES:
            out = self.r.answer(q, mode)
            self.assertTrue(required.issubset(out), mode)
            self.assertFalse(out["abstain"], mode)
            self.assertTrue(out["answer"], mode)

    def test_path_nodes_uses_candidate_start(self):
        # TE01 同时链接到“乞力马扎罗山”和“肯尼亚”；合法捷径从后者出发，
        # 前端必须显示“Kenya -> Nairobi”，而不是“Mlima Kenya -> ?”。
        out = self.r.answer(self.test[0]["question"], "full")
        self.assertEqual(out["answer"], "Nairobi")
        self.assertEqual(out["path"], [2])
        self.assertEqual(out["path_nodes"], ["Kenya", "Nairobi"])
        self.assertNotIn("?", out["path_nodes"])

    def test_core_metrics_reproduce(self):
        with open(os.path.join(ROOT, "experiments", "results", "main_metrics.json"),
                  encoding="utf-8") as f:
            saved = json.load(f)
        full = self.r.answer(self.test[18]["question"], "full")  # TE19
        self.assertEqual(full["answer"], "Kampala")
        self.assertAlmostEqual(saved["full"]["EM"], 0.8621, places=4)
        self.assertAlmostEqual(saved["full"]["HallucinationRate"], 0.0345, places=4)
        self.assertAlmostEqual(saved["full"]["PathSupport"], 1.0, places=4)
        self.assertAlmostEqual(saved["naive"]["EM"], 0.5517, places=4)

    def test_abstain_gate_behavior(self):
        abstain = [self.r.answer(q["question"], "full")
                   for q in self.test if not q["answerable"]]
        self.assertEqual(sum(1 for o in abstain if o["abstain"]), 3)
        self.assertIn("证据不足", abstain[1]["answer"])

    def test_basic_metric_helpers(self):
        self.assertEqual(em("Dodoma", "dodoma"), 1.0)
        self.assertEqual(f1("Julius Nyerere", "julius nyerere"), 1.0)
        self.assertEqual(mrr([{"answer": "X"}, {"answer": "Dodoma"}], "Dodoma"), 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
