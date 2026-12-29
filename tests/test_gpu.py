"""The GPU guard: one A100 slice or one full A100 40 GB, never mixed in a comparison."""
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gpu import one_gpu, same_gpu


def fake_torch(count, name, gib):
    """A stand-in for torch, so this test runs on CPU-only CI."""
    props = types.SimpleNamespace(name=name, total_memory=int(gib * 1024**3))
    cuda = types.SimpleNamespace(device_count=lambda: count, get_device_properties=lambda i: props)
    return types.SimpleNamespace(cuda=cuda)


class OneGpu(unittest.TestCase):
    def check(self, count, name, gib):
        saved = sys.modules.get("torch")
        sys.modules["torch"] = fake_torch(count, name, gib)
        try:
            return one_gpu()
        finally:
            if saved is None:
                del sys.modules["torch"]
            else:
                sys.modules["torch"] = saved

    def test_slice_and_full_card_pass(self):
        self.assertEqual(self.check(1, "NVIDIA A100-SXM4-40GB MIG 3g.20gb", 19.5)["memory_gib"], 19.5)
        self.assertEqual(self.check(1, "NVIDIA A100-SXM4-40GB", 39.39)["name"], "NVIDIA A100-SXM4-40GB")

    def test_large_card_and_two_gpus_refused(self):
        with self.assertRaises(RuntimeError):
            self.check(1, "NVIDIA H100 80GB HBM3", 79.1)
        with self.assertRaises(RuntimeError):
            self.check(2, "NVIDIA A100-SXM4-40GB", 39.39)


class SameGpu(unittest.TestCase):
    slice_ = dict(gpu=dict(name="NVIDIA A100-SXM4-40GB MIG 3g.20gb", memory_gib=19.5))
    full = dict(gpu=dict(name="NVIDIA A100-SXM4-40GB", memory_gib=39.39))

    def test_slice_and_full_card_never_mixed(self):
        with self.assertRaises(ValueError):
            same_gpu([self.slice_, self.full])

    def test_old_files_with_only_a_name(self):
        old = dict(device="NVIDIA A100-SXM4-40GB MIG 3g.20gb")
        self.assertEqual(same_gpu([old, self.slice_]), "NVIDIA A100-SXM4-40GB MIG 3g.20gb")
        with self.assertRaises(ValueError):
            same_gpu([old, self.full])
        with self.assertRaises(ValueError):
            same_gpu([old, dict(test_bpb=1.0)])


if __name__ == "__main__":
    unittest.main()
