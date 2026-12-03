import json
import tempfile
import unittest
from pathlib import Path
from auk_local.pipeline import Pipeline, Event


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pipeline = Pipeline(self.root/'pipeline.json')
        self.source = dict(id='content-a',path='/a.wav',duration=10.,sample_rate=48000,channels=2)
        self.pipeline.original(self.source)
        self.pipeline.denoised({**self.source,'id':'denoised','path':'/clean.wav'})

    def test_roundtrip_stable_ids_and_settings(self):
        e = Event('denoised','Coughing',1,2,score=.7)
        self.pipeline.data['settings'] = {'padding':.04}
        self.pipeline.set_events([e],'denoised')
        other = Pipeline(self.pipeline.path)
        self.assertEqual(other.data['events'][0]['id'],e.id)
        self.assertEqual(other.data['settings']['padding'],.04)
        self.assertEqual(other.data['original'],self.source)

    def test_original_change_invalidates_all_downstream(self):
        self.pipeline.set_events([Event('denoised','Coughing',1,2)],'denoised')
        self.pipeline.original({**self.source,'id':'replacement'})
        self.assertIsNone(self.pipeline.active)
        self.assertEqual(self.pipeline.data['events'],[])
        self.assertEqual(len(self.pipeline.data['originals']),2)
        self.assertNotIn('history', self.pipeline.data)

    def test_processed_audio_keeps_only_current_input(self):
        current = {**self.source, 'id': 'new-clean', 'path': '/new-clean.wav'}
        self.pipeline.denoised(current)
        restored = Pipeline(self.pipeline.path)
        self.assertEqual(restored.active, current)
        self.assertNotIn('history', restored.data)

    def test_legacy_history_is_discarded_without_losing_current_input(self):
        data = json.loads(self.pipeline.path.read_text())
        data['history'] = [{**self.source, 'path': '/old-clean.wav'}]
        self.pipeline.path.write_text(json.dumps(data))
        restored = Pipeline(self.pipeline.path)
        self.assertEqual(restored.active, self.pipeline.active)
        self.assertNotIn('history', restored.data)
        restored.save()
        self.assertNotIn('history', json.loads(restored.path.read_text()))

    def test_stale_results_rejected(self):
        with self.assertRaises(ValueError):
            self.pipeline.set_events([Event('old','Coughing',1,2)],'old')
        self.assertEqual(self.pipeline.data['events'],[])

    def test_import_is_atomic_and_source_bound(self):
        e = Event('denoised','Future filler',1,2,method='manual',model='manual')
        self.pipeline.set_events([e],'denoised')
        target = self.root/'events.json'
        self.pipeline.export_events(target)
        self.pipeline.import_events(target)
        data = json.loads(target.read_text())
        data['events'].append({**data['events'][0],'end':99})
        target.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            self.pipeline.import_events(target)
        self.assertEqual(len(self.pipeline.data['events']),1)
        data['source']['id'] = 'another'
        target.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            self.pipeline.import_events(target)

    def test_invalid_events_and_duplicate_ids(self):
        for changes in [dict(start=-1),dict(end=11),dict(score=float('nan')),dict(gain_db=10),dict(action='splice'),dict(enabled='yes')]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                Event('denoised','Coughing',**(dict(start=1,end=2)|changes)).validate(self.pipeline.active)
        e = Event('denoised','Coughing',1,2)
        with self.assertRaises(ValueError):
            self.pipeline.set_events([e,e],'denoised')

    def test_export_cannot_overwrite_audio(self):
        audio = self.root/'original.wav'
        audio.write_bytes(b'original audio')
        self.pipeline.original({**self.source,'path':str(audio)})
        with self.assertRaises(ValueError):
            self.pipeline.export_events(audio)
        self.assertEqual(audio.read_bytes(),b'original audio')
        alias = self.root/'alias.wav'
        alias.hardlink_to(audio)
        with self.assertRaises(ValueError):
            self.pipeline.export_events(alias)
