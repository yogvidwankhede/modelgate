import tempfile
import unittest

import numpy as np

from modelgate.drift import level, psi
from modelgate.registry import GateFailed, Registry


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.reg = Registry(self.tmp.name)

    def test_gate_blocks_a_worse_model(self):
        a = self.reg.register(b"a", {"auc": 0.80, "log_loss": 0.50})
        b = self.reg.register(b"b", {"auc": 0.70, "log_loss": 0.50})
        self.reg.promote(a)
        with self.assertRaises(GateFailed):
            self.reg.promote(b)
        self.assertEqual(a, self.reg.production())

    def test_rollback_restores_the_previous_version(self):
        a = self.reg.register(b"a", {"auc": 0.80, "log_loss": 0.50})
        b = self.reg.register(b"b", {"auc": 0.81, "log_loss": 0.49})
        self.reg.promote(a)
        self.reg.promote(b)
        self.assertEqual(a, self.reg.rollback("test"))
        self.assertEqual(a, Registry(self.tmp.name).production())
        with self.assertRaises(GateFailed):
            self.reg.rollback("nothing left")

    def test_tampered_artifact_is_refused(self):
        a = self.reg.register(b"a", {"auc": 0.8, "log_loss": 0.5})
        next((self.reg.root / "blobs").iterdir()).write_bytes(b"changed")
        with self.assertRaises(GateFailed):
            self.reg.promote(a)


class DriftTests(unittest.TestCase):
    def test_bands(self):
        r = np.random.default_rng(0)
        base = r.normal(size=20_000)
        self.assertEqual("stable", level(psi(base, r.normal(size=20_000))))
        self.assertEqual("major", level(psi(base, r.normal(1.0, size=20_000))))


if __name__ == "__main__":
    unittest.main()
