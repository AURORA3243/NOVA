import unittest

from nova_v3_unified import ThresholdedVectorRouter
from router_eval_100 import DEV_50, TEST_50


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
