import tempfile
import unittest
from pathlib import Path

import torch

import byte_lm as run


class Check(unittest.TestCase):
    def test_future_bytes(self):
        for shared in (False,True):
            model=run.LM(32,shared).eval()
            x=torch.arange(run.LENGTH)[None,:] % 256
            y=x.clone()
            y[:,54:] ^= 1
            with torch.no_grad():
                torch.testing.assert_close(model(x)[:,:54],model(y)[:,:54],atol=1e-6,rtol=0)

    def test_split_collision(self):
        with tempfile.TemporaryDirectory() as dest:
            for split in ("train","validation","test"):
                (Path(dest)/(split+".parquet")).write_bytes(b"same")
            with self.assertRaises(ValueError):
                run.corpus(Path(dest))

    def test_uniform(self):
        net=run.LM(32, True)
        with torch.no_grad():
            net.head.weight.zero_()
        data=torch.arange(run.LENGTH*2+1)%256
        with torch.autocast("cuda",enabled=False):
            self.assertAlmostEqual(run.bpb(net,data),8.,places=5)

    def test_packed(self):
        for bits in (4,5,32):
            for x in (torch.zeros(3,5),torch.linspace(-2,2,15).reshape(3,5)):
                blob=run.pack(x,bits)
                self.assertEqual(len(blob),(bits*x.numel()+7)//8+(0 if bits==32 else 12))
                expected=x if bits==32 else run.decode(x,bits)
                torch.testing.assert_close(run.unpack(blob,x,bits),expected,atol=1e-6,rtol=1e-6)


if __name__=="__main__":
    unittest.main()
