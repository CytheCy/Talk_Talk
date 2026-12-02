import unittest
import numpy as np
import torch
from auk.model.modules import SwiGLUFeedForward
from auk_local.npu_ffn import pad_rows

class NPUPaddingTests(unittest.TestCase):
    def test_unused_padded_rows_do_not_change_trained_ffn_math(self):
        torch.manual_seed(11);model=SwiGLUFeedForward(dim=1536,mult=.01).eval();x=torch.randn(1,5,1536)*.1
        padded=torch.from_numpy(pad_rows(x.numpy()))
        with torch.inference_mode():a=model(x);b=model(padded)[:,:5]
        self.assertEqual(tuple(padded.shape),(1,64,1536));np.testing.assert_allclose(a.numpy(),b.numpy(),atol=1e-7,rtol=1e-5)
