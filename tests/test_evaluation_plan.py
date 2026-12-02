import unittest
from auk_local.evaluation import asr_plan

class EvaluationCoverageTests(unittest.TestCase):
    def test_sampled_asr_only_claims_complete_selected_utterances(self):
        data={'transcript':'full text','utterances':[dict(start=i*10,end=i*10+4,text=f'word{i}') for i in range(90)]}
        plan=asr_plan(data,900,60);expected=list(range(6))+list(range(42,48))+list(range(84,90))
        self.assertEqual(plan['transcript'].split(),[f'word{i}' for i in expected]);self.assertEqual(len(plan['intervals']),3)
        self.assertLess(plan['coverage_fraction'],.21);self.assertGreater(plan['coverage_fraction'],.15)
        self.assertNotEqual(plan['scope'],'full_recording')
    def test_full_and_unscorable_requests_are_explicit(self):
        self.assertEqual(asr_plan({'transcript':'all words'},60)['coverage_fraction'],1)
        with self.assertRaises(ValueError):asr_plan({'transcript':'no timestamps'},900,60)
