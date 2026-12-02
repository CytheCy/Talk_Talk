import unittest
from auk_local.configuration import resolve_selection

class ConfigurationTests(unittest.TestCase):
    config={'profile':'hybrid','gpu_backend':'vulkan','quality':'compact','seed':42}
    def test_cpu_and_reference_requests_remain_available(self):
        self.assertEqual(resolve_selection(self.config,device='cpu'),dict(device='cpu',gpu_backend='openvino',quality='reference',seed=42))
        self.assertEqual(resolve_selection(self.config,quality='reference')['gpu_backend'],'openvino')
        self.assertEqual(resolve_selection(self.config,gpu_backend='openvino')['quality'],'reference')
        self.assertEqual(resolve_selection(self.config,seed=0)['seed'],0)
    def test_explicit_incompatible_selection_is_an_error(self):
        with self.assertRaises(ValueError):resolve_selection(self.config,gpu_backend='vulkan',quality='reference')
        with self.assertRaises(ValueError):resolve_selection(self.config,device='cpu',gpu_backend='vulkan')
