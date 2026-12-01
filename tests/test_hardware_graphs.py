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
