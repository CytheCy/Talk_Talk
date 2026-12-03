import json
import tempfile
import unittest
from pathlib import Path
from dataclasses import asdict
from auk_local.pipeline import Pipeline,Event
from auk_local.pauses import *

class Pauses(unittest.TestCase):
    def setUp(self):
        self.source=dict(id='audio',path='/a.wav',duration=10.,sample_rate=48000,channels=2)
        self.vad=dict(source_id='audio',model_version='6.2',frames=[[i/10,(i+1)/10,.9 if 2<=i/10<4 or 6<=i/10<8 else 0.,0.] for i in range(100)])
        self.transcript=dict(words=[dict(id='one',text='Hello,',start=2,end=4),dict(id='two',text='world.',start=6,end=8)])
    def detect(self,**kw):return detect(self.vad,self.source,transcript=self.transcript,**kw)
    def test_extraction_leading_trailing(self):
        events=self.detect();self.assertEqual([e.category for e in events],[CATEGORIES[0],CATEGORIES[2],CATEGORIES[5]])
        self.assertTrue(all(e.start<e.end for e in events))
    def test_categories(self):
        for text,kind in [('hi',1),('hi,',2),('hi.',3),('hi?',3),('hi!',3),('hi;',2)]:
            self.transcript['words'][0]['text']=text
            self.assertEqual(self.detect()[1].category,CATEGORIES[kind])
        self.transcript['words'][0]['paragraph_id']=0;self.transcript['words'][1]['paragraph_id']=1
        self.assertEqual(self.detect()[1].category,CATEGORIES[4])
    def test_no_invented_paragraph(self):self.assertNotIn(CATEGORIES[4],[e.category for e in self.detect()])
    def test_silent(self):
        for f in self.vad['frames']:f[2]=0
        events=detect(self.vad,self.source);self.assertEqual(len(events),1);self.assertTrue(events[0].requires_review)
    def test_uninterrupted(self):
        for f in self.vad['frames']:f[2]=.9
        self.assertEqual(detect(self.vad,self.source),[])
    def test_very_short(self):
        self.source['duration']=.05;self.vad['frames']=[[0,.05,0,0]]
        self.assertEqual(detect(self.vad,self.source),[])
    def test_missing_transcript(self):
        self.assertTrue(all(e.requires_review and not e.enabled for e in detect(self.vad,self.source)))
    def test_quiet_words_protected(self):
        for f in self.vad['frames']:f[2]=0
        for e in self.detect():
            for a,b in e.removal_intervals:
                self.assertFalse(any(a<w['end'] and w['start']<b for w in self.transcript['words']))
    def test_vad_protects_untranscribed_speech(self):
        self.transcript['words']=self.transcript['words'][:1]
        for e in self.detect():self.assertFalse(any(a<8 and 6<b for a,b in e.removal_intervals))
    def test_invalid_timestamps(self):
        self.transcript['words'].append(dict(start=-2,end=99,text='bad'))
        self.assertTrue(all(e.requires_review for e in self.detect()))
    def test_no_lengthening(self):
        settings=PauseSettings(maximums={k:30 for k in CATEGORIES})
        self.assertTrue(all(e.estimated_savings==0 for e in self.detect(settings=settings)))
    def test_presets_independent(self):
        p=presets();p['Standard']['maximums'][CATEGORIES[0]]=99
        self.assertEqual(presets()['Standard']['maximums'][CATEGORIES[0]],.3)
    def test_thresholds_without_inference(self):
        original=json.dumps(self.vad);a=self.detect();b=self.detect(settings=PauseSettings(maximums={k:.2 for k in CATEGORIES}))
        self.assertGreater(sum(e.estimated_savings for e in b),sum(e.estimated_savings for e in a));self.assertEqual(json.dumps(self.vad),original)
    def test_upstream_merges(self):
        upstream=[dict(id='f',stage='fillers',start=2,end=4,enabled=True,review_status='approved',action='Remove')]
        events=self.detect(upstream=upstream)
        self.assertLess(len(events),len(self.detect()));self.assertIn('f',events[0].dependencies)
    def test_overlapping_removals(self):
        upstream=[dict(id=str(i),start=a,end=b,enabled=True,review_status='approved',action='Remove') for i,(a,b) in enumerate([(4,5.5),(5,6)])]
        events=self.detect(upstream=upstream)
        for e in events:e.enabled=True
        stats=summary(self.source,events,upstream)
        self.assertAlmostEqual(stats['combined_savings'],stats['pause_savings']+2)
    def test_union_subtraction(self):
        self.assertEqual(union([[1,3],[2,4],[4,5]]),[[1,5]])
        self.assertEqual(subtract([[0,10]],[[1,4],[3,5]]),[[0,1],[5,10]])
    def test_breath_and_cough_review(self):
        self.vad['frames'][48][3]=.1
        self.assertTrue(self.detect()[1].requires_review)
        sound=[dict(id='c',category='Coughing',start=4.5,end=5,enabled=False)]
        self.assertTrue(self.detect(upstream=sound)[1].requires_review)
    def test_stable_ids_and_manual_target(self):
        events=self.detect();e=events[1];e.target_duration=.9;e.manually_modified=True;e.enabled=True
        updated=self.detect(previous=events)
        self.assertEqual(updated[1].id,e.id);self.assertEqual(updated[1].target_duration,.9);self.assertTrue(updated[1].enabled)
    def test_manual_boundary_conflict(self):
        e=self.detect()[1];e.start=3;e.manually_modified=True;e.enabled=True
        events=self.detect(previous=[e]);old=next(x for x in events if x.id==e.id)
        self.assertFalse(old.enabled);self.assertEqual(old.removal_intervals,[])
    def test_stale_source(self):
        self.vad['source_id']='other'
        with self.assertRaises(ValueError):self.detect()
    def test_bad_settings(self):
        for changes in [dict(threshold=2),dict(padding=-1),dict(minimum_retained=float('nan'))]:
            with self.assertRaises(ValueError):PauseSettings(**changes).validate()
    def test_json_persistence_migration_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Pipeline(Path(tmp)/'project.json');p.denoised(self.source);p.data['vad']=self.vad
            events=self.detect();events[0].manually_modified=True;p.set_events(events,'audio','pauses')
            p.export_events(Path(tmp)/'events.json','pauses');p.import_events(Path(tmp)/'events.json','pauses')
            other=Pipeline(p.path);self.assertEqual(other.data['pause_events'][0]['id'],events[0].id)
            other.set_events([Event('audio','Coughing',4.5,5)],'audio');self.assertIn('vad',other.data)
            self.assertEqual(other.data['stages']['pauses']['status'],'stale')
            self.assertTrue(other.data['pause_events'][0]['manually_modified'])
            other.denoised({**self.source,'id':'new'});self.assertNotIn('vad',other.data);self.assertEqual(other.data['pause_events'],[])
            data=json.loads(other.path.read_text());data['version']=1;other.path.write_text(json.dumps(data));self.assertIsNotNone(Pipeline(other.path))

    def test_invalid_pause_metadata_rejected(self):
        event=self.detect()[0]
        for changes in [dict(target_duration=float('inf')),dict(original_duration=99),dict(boundary_info=[]),dict(dependencies=[1]),dict(removal_intervals=[[-1,2]])]:
            with self.subTest(changes=changes),self.assertRaises(ValueError):
                Event(**{**asdict(event),**changes}).validate(self.source)

    def test_manual_category_and_approval_survive_rule_change(self):
        events=self.detect();e=events[1];e.category=CATEGORIES[3];e.manually_modified=True;e.review_status='approved';e.enabled=True
        updated=self.detect(previous=events,settings=PauseSettings(padding=.13))
        matching=[x for x in updated if x.id==e.id]
        self.assertEqual(len(matching),1)
        # A boundary now outside protected limits is retained as blocked manual work.
        self.assertTrue(matching[0].manually_modified)
        self.assertEqual(matching[0].category,CATEGORIES[3])
