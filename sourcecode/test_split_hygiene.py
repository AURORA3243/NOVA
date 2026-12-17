import json
from pathlib import Path
import unittest

from nova_v3_unified import ThresholdedVectorRouter
from router_eval_100 import DEV_50, TEST_50

DATA_DIR = Path(__file__).resolve().parent.parent / "NOVA-datacodes"


def _norm(q: str) -> str:
    return " ".join(q.lower().split())


def load_dev_queries():
    return [x.query for x in DEV_50]


def load_test_queries():
    return [x.query for x in TEST_50]


def load_anchors():
    return ThresholdedVectorRouter.ANCHORS


class SplitHygieneSuite(unittest.TestCase):
    def test_dev_and_test_are_disjoint(self):
        dev = {_norm(q) for q in load_dev_queries()}
        test = {_norm(q) for q in load_test_queries()}
        self.assertEqual(dev & test, set())

    def test_no_query_appears_in_anchors(self):
        anchors = {_norm(a) for ts in load_anchors().values() for a in ts}
        queries = {_norm(q) for q in load_dev_queries() + load_test_queries()}
        self.assertEqual(anchors & queries, set())

    def test_gsm8k_train_and_sft_disjoint_from_test(self):
        test_p = DATA_DIR / "gsm8k_test.jsonl"
        if not test_p.exists():
            return
        test_qs = {_norm(json.loads(l)["question"]) for l in test_p.read_text(encoding="utf-8").splitlines() if l.strip()}
        for name in ("gsm8k_train.jsonl", "gsm8k_verified_sft.jsonl"):
            p = DATA_DIR / name
            if p.exists():
                qs = {_norm(json.loads(l)["question"]) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}
                self.assertEqual(qs & test_qs, set(), f"Overlap detected between {name} and gsm8k_test.jsonl")


if __name__ == "__main__":
    unittest.main(verbosity=2)
