import sys
from pathlib import Path
import unittest
import numpy as np
import openvino as ov
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from capability_suite import graph

class GraphTests(unittest.TestCase):
    def test_deconvolution_lifting(self):
        core=ov.Core()
        a,x=graph('deconv1d','fp32',False)
        b,_=graph('deconv2d_equivalent','fp32',False)
        ra=core.compile_model(a,'CPU')([x])[0].copy()
        rb=core.compile_model(b,'CPU')([x])[0].copy()
        self.assertEqual(ra.shape,(1,64,511))
        np.testing.assert_allclose(ra,rb,atol=1e-6)

    def test_static_dynamic_contracts(self):
        for case in ['matmul','layernorm','rmsnorm','attention','rope','reshape_transpose','gather','scatter']:
            with self.subTest(case=case):
                static,data=graph(case,'fp32',False)
                dynamic,_=graph(case,'fp32',True)
                core=ov.Core()
                a=core.compile_model(static,'CPU')([data])[0].copy()
                b=core.compile_model(dynamic,'CPU')([data])[0].copy()
                np.testing.assert_allclose(a,b,atol=.002,rtol=.02)

if __name__=='__main__':unittest.main()

class ConvolutionLiftingTests(unittest.TestCase):
    def test_grouped_spatial_lifting(self):
        from openvino import opset13 as op
        rng=np.random.default_rng(44)
        x=op.parameter([1,32,250],np.float32)
        w=op.constant(rng.normal(size=[4,8,8,31]).astype(np.float32)*.01)
        a=op.group_convolution(x,w,[1],[15],[15],[1])
        b=op.group_convolution(op.unsqueeze(x,op.constant(np.array([2],np.int64))),op.unsqueeze(w,op.constant(np.array([3],np.int64))),[1,1],[0,15],[0,15],[1,1])
        b=op.squeeze(b,op.constant(np.array([2],np.int64)))
        core=ov.Core();data=rng.normal(size=[1,32,250]).astype(np.float32)
        cm=core.compile_model(ov.Model([a,b],[x]),'CPU');results=list(cm([data]).values())
        np.testing.assert_allclose(results[0],results[1],rtol=1e-5,atol=1e-5)
