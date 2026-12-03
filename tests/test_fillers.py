import json
import tempfile
from dataclasses import asdict
from pathlib import Path
import unittest
from auk_local.pipeline import Pipeline, Event
from auk_local.transcription import parse_words, normalize, owned_words, validate_transcript, TranscriptionProvider, merge_blocks
from auk_local.fillers import (detect, default_dictionary, FillerSettings, validate_dictionary,
    export_dictionary, import_dictionary, conflicts, cleaned_text)


class FillerTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.source=dict(id='audio',duration=20,path=str(self.root/'audio.wav'),sample_rate=16000,channels=1)
        self.pipeline=Pipeline(self.root/'pipeline.json');self.pipeline.denoised(self.source)

    def transcript(self,texts):
        words=parse_words([dict(word=t,start=i*.4,end=i*.4+.2,probability=.8) for i,t in enumerate(texts)],self.source,'mock','v1',0)
        return dict(version=1,source_id='audio',text=' '.join(texts),words=words,settings={'model':'mock'})

    def detections(self,texts,**kwargs):
        return detect(self.transcript(texts),self.source,default_dictionary(),FillerSettings(**kwargs))

    def test_provider_and_parsing(self):
        class FakeProvider:
            def transcribe(provider,source,settings,progress,checkpoint):return self.transcript(['Hello,','[UM]'])
        provider: TranscriptionProvider=FakeProvider()
        result=provider.transcribe(self.source,{},lambda **_:None,None)
        validate_transcript(result,self.source)
        self.assertEqual(result['words'][0]['text'],'Hello,')
        self.assertEqual(result['words'][1]['normalized'],'um')
        self.assertEqual(len({w['id'] for w in result['words']}),2)

    def test_timestamp_offset_and_confidence(self):
        result=parse_words([dict(word='hi',start=1,end=2,timing_confidence=.6,kind='word')],self.source,'m','v',5,offset=10)
        self.assertEqual((result[0]['start'],result[0]['end']),(11,12))
        self.assertEqual(result[0]['alignment_confidence'],.6)
        self.assertEqual(result[0]['classification'],'word')

    def test_invalid_timestamps(self):
        with self.assertRaises(ValueError):parse_words([dict(word='a',start=float('nan'),end=1)],self.source,'m','v',0)
        transcript=self.transcript(['a']);transcript['words'][0]['end']=99
        with self.assertRaises(ValueError):validate_transcript(transcript,self.source)

    def test_overlap_ownership_preserves_repetitions(self):
        t=self.transcript(['the','the','robot'])['words']
        merged=owned_words(t,0,.5)+owned_words(t,.5,20,True)
        self.assertEqual([w['text'] for w in merged],['the','the','robot'])
        self.assertEqual(len({w['id'] for w in merged}),3)

    def test_storage_and_invalidation(self):
        t=self.transcript(['um']);self.pipeline.set_transcript(t)
        self.pipeline.set_events(self.detections(['um']),'audio','fillers')
        self.pipeline.set_events([Event('audio','Coughing',2,3)],'audio')
        restored=Pipeline(self.pipeline.path)
        self.assertEqual(restored.data['transcript'],t)
        self.assertEqual(len(restored.data['filler_events']),1)
        self.pipeline.denoised({**self.source,'id':'new'})
        self.assertNotIn('transcript',self.pipeline.data)
        self.assertEqual(self.pipeline.data['filler_events'],[])

    def test_vocals_case_punctuation_alternatives(self):
        es=self.detections(['[UM],','Uhh!','hmm','plum','umbrella','Ah.'])
        self.assertEqual([e.text for e in es],['[UM],','Uhh!','hmm','Ah.'])
        self.assertTrue(all(not e.enabled for e in es))

    def test_multiword_and_longest_match(self):
        es=self.detections('if you know what i mean you know kind of'.split())
        self.assertEqual([e.text for e in es],['if you know what i mean','you know','kind of'])
        self.assertTrue(all(e.requires_review for e in es))

    def test_dictionary_management(self):
        d=[dict(text='robot arm',category='Filler phrases',enabled=True,requires_review=True,action='Silence')]
        path=self.root/'dict.json';export_dictionary(path,d);self.assertEqual(import_dictionary(path),d)
        self.assertEqual(len(detect(self.transcript(['Robot','arm']),self.source,d,FillerSettings())),1)
        d[0]['enabled']=False;self.assertEqual(detect(self.transcript(['robot','arm']),self.source,d,FillerSettings()),[])
        with self.assertRaises(ValueError):validate_dictionary(d+d)

    def test_ambiguity_always_review(self):
        es=self.detections(['um','like','basically','really','I','I','go—'],auto_select=True)
        self.assertTrue(es[0].enabled)
        self.assertTrue(all(not e.enabled and e.requires_review for e in es[1:]))

    def test_repetitions_and_false_starts(self):
        es=self.detections(['the','the','robot','ro—','the','machine'])
        self.assertEqual([e.category for e in es],['Repeated words','False starts'])
        self.assertFalse(any(e.enabled for e in es))

    def test_stutter(self):
        es=self.detections(['r-','robot'],categories=['Stutters'])
        self.assertEqual(es[0].category,'Stutters')
        self.assertEqual(self.detections(['r-','robot'])[0].category,'Stutters')
        self.assertEqual(self.detections(['r-r-robot'])[0].category,'Stutters')

    def test_boundary_protection_and_no_padding_overlap(self):
        es=self.detections(['hello','um','uh','world'],padding=.2)
        self.assertGreaterEqual(es[0].start,.2)
        self.assertLessEqual(es[0].end,es[1].start)
        self.assertLessEqual(es[-1].end,1.2)

    def test_cross_stage_conflicts_and_json(self):
        other=Event('audio','Coughing',.1,.5)
        self.pipeline.set_events([other],'audio')
        es=self.detections(['um'])
        self.pipeline.set_events(es,'audio','fillers')
        self.assertEqual(es[0].conflicts,[other.id])
        self.assertEqual(self.pipeline.data['events'][0]['conflicts'],[es[0].id])
        path=self.root/'events.json';self.pipeline.export_events(path,'fillers')
        self.pipeline.import_events(path,'fillers')
        with self.assertRaises(ValueError):self.pipeline.import_events(path)
        self.assertEqual(self.pipeline.data['filler_events'][0]['id'],es[0].id)
        self.pipeline.clear_transcript()
        self.assertEqual(self.pipeline.data['events'][0]['conflicts'],[])

    def test_cleaned_preview_only_approved(self):
        t=self.transcript(['um','hello']);es=detect(t,self.source,default_dictionary(),FillerSettings())
        es[0].enabled=True
        self.assertEqual(cleaned_text(t,es),'um hello')
        es[0].review_status='approved'
        self.assertEqual(cleaned_text(t,es),'hello')
        self.assertEqual(t['text'],'um hello')

    def test_manual_events_and_flags(self):
        e=Event('audio','Vocal fillers',1,2,stage='fillers',text='um',method='manual',manually_modified=True)
        self.pipeline.set_events([e],'audio','fillers')
        e.start=1.2;self.pipeline.set_events([e],'audio','fillers')
        self.assertEqual(self.pipeline.data['filler_events'][0]['start'],1.2)
        e.end=-1
        with self.assertRaises(ValueError):self.pipeline.set_events([e],'audio','fillers')

    def test_seam_duplicate_suppression_preserves_actual_repetition(self):
        words=self.transcript(['the','the'])['words']
        duplicate={**words[0], 'id':'duplicate', 'start':.01, 'end':.21}
        merged=merge_blocks([{'words':[words[0]]},{'words':[duplicate,words[1]]}])
        self.assertEqual([w['id'] for w in merged],[w['id'] for w in words])
