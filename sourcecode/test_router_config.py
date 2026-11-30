import unittest


class RouterConfigConsistencySuite(unittest.TestCase):
    def test_all_scripts_use_calibrated_thresholds(self):
        from router_config import load_config
        import nova_v3_unified as agent
        import rescore_used_test as rescore

        cfg = load_config()
        self.assertEqual((agent.MIN_SIM, agent.MIN_MARGIN), cfg)
        self.assertEqual((rescore.MIN_SIM, rescore.MIN_MARGIN), cfg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
