import unittest
from auk_local.validation import annotation_metrics

class AnnotationTests(unittest.TestCase):
    def test_missing_reference_does_not_fabricate_accuracy(self):
        result=annotation_metrics(dict(source_hash='a'),[],{},'a')
        self.assertNotIn('precision',result['unwanted']);self.assertIsNone(result['unintended_speech_removal_seconds'])
    def test_matches_one_to_one_and_speech_removal(self):
        truth=dict(source_hash='a',complete_families=['unwanted'],events=[dict(family='unwanted',category='Coughing',start=1,end=2)],protected_speech=[[3,5]])
        predictions=[dict(stage='unwanted',category='Coughing',start=1.1,end=2.1)]*2
        plan=dict(source=dict(sample_rate=100),operations=[dict(action='Remove',start=350,end=400)])
        result=annotation_metrics(truth,predictions,plan,'a')
        self.assertEqual(result['unwanted']['precision'],.5);self.assertEqual(result['unwanted']['recall'],1)
        self.assertEqual(result['unintended_speech_removal_seconds'],.5)
    def test_source_binding(self):
        with self.assertRaisesRegex(ValueError,'source hash'):annotation_metrics(dict(source_hash='a'),[],{},'b')
