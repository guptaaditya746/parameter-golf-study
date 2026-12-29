import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from fineweb import LanguageModel, VOCAB, read_shard, lengths, score, SEQ


class SmallTokenizer:
    def is_control(self,i):
        return i==0

    def is_unknown(self,i):
        return False

    def is_unused(self,i):
        return False

    def is_byte(self,i):
        return i==1

    def id_to_piece(self,i):
        return "▁é" if i==2 else "b"


class Shards(unittest.TestCase):
    def test_bad_files(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/"test"
            header=np.zeros(256,dtype="<i4")
            header[:3]=[20240520,1,3]
            for body in ([1,2],[0,2,VOCAB],[0,2,1,2]):
                p.write_bytes(header.tobytes()+np.asarray(body,dtype="<u2").tobytes())
                with self.assertRaises(ValueError):
                    read_shard(p)

    def test_space_byte_and_uniform(self):
        base,space,boundary=lengths(SmallTokenizer())
        self.assertEqual(list(base[:3].numpy()),[0,1,2])
        self.assertTrue(space[2])
        self.assertTrue(boundary[0])
        x=torch.tensor([0,2,2,1]*128+[0])
        net=LanguageModel(24,1)
        with torch.no_grad():
            net.out.weight.zero_()
        result=score(net,x,(base,space,boundary))
        self.assertEqual(result["bytes"],128*6)
        self.assertAlmostEqual(result["bpb"],10*4/6,places=4)

    def test_mask(self):
        model=LanguageModel(24,1)
        x=torch.arange(16).reshape(1,-1)
        y=x.clone()
        y[:,8:]=0
        with torch.no_grad():
            torch.testing.assert_close(model(x)[:,:8],model(y)[:,:8])


if __name__=="__main__":
    unittest.main()
