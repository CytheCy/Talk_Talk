import copy
from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from threading import Event as Flag
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf
from auk_local.pipeline import Event,Pipeline,audio_info,fingerprint
from auk_local.edit_plan import (compile_plan,RenderSettings,sample,Timeline,derive_transcript,inputs_signature)
from auk_local.audio_editing import render
from auk_local.cancellation import CancelledError

class EditingTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.audio=np.sin(np.arange(10000,dtype=np.float32)*.13)*.3
        sf.write(self.root/'source.wav',self.audio,1000,subtype='FLOAT');self.source=audio_info(self.root/'source.wav')
    def event(self,a=2,b=3,action='Remove',**kw):
        return asdict(Event(self.source['id'],'test',a,b,action=action,enabled=True,requires_review=False,review_status='approved',**kw))
    def plan(self,events=(),**kwargs):return compile_plan(self.source,events,**kwargs)
    def render(self,plan,**kw):return render(plan,self.root/'outputs',**kw)
    def test_rounding_invalid_and_identity(self):
        self.assertEqual(sample(.0005,1000),1);self.assertEqual(sample(.0015,1000),2)
        for a,b in [(-1,2),(1,11),(float('nan'),2),(2,2),(2,1)]:
            with self.assertRaises(ValueError):self.plan([self.event(a,b)])
        e=self.event();e['source_id']='stale'
        with self.assertRaises(ValueError):self.plan([e])
    def test_approval_filters(self):
        e=self.event()
        for key,value in [('enabled',False),('requires_review',True),('review_status','rejected'),('review_status','pending')]:
            f={**e,key:value};self.assertEqual(self.plan([f])['operations'],[])
    def test_overlap_nested_adjacent_provenance(self):
        events=[self.event(2,4),self.event(3,5),self.event(3.1,3.2),self.event(5,6)]
        p=self.plan(events);self.assertEqual(p['removed'],[[2000,6000]]);self.assertEqual(len(p['operations'][0]['event_ids']),4)
        self.assertEqual(p,self.plan(list(reversed(events))))
    def test_keep_and_resolution_without_upstream_mutation(self):
        events=[self.event(),self.event(2.5,3.5,'Keep',manually_modified=True)];before=copy.deepcopy(events)
        self.assertFalse(self.plan(events)['valid']);self.assertEqual(events,before)
        self.assertTrue(self.plan(events,excluded=[events[0]['id']])['valid'])
    def test_manual_gains_conflict_and_redundancy(self):
        a=self.event(2,4,'Reduce Volume',manually_modified=True,gain_db=-6)
        b=self.event(3,5,'Silence',manually_modified=True)
        self.assertFalse(self.plan([a,b])['valid'])
        p=self.plan([a,b,self.event(1,6)]);self.assertTrue(p['valid']);self.assertEqual(len(p['operations']),1)
    def test_manual_remove_silence_conflict(self):
        self.assertFalse(self.plan([self.event(manually_modified=True),self.event(2.5,3.5,'Silence',manually_modified=True)])['valid'])

    def test_pause_recalculated_and_speech_protection(self):
        events=[self.event(2,3),self.event(1,5,'Shorten Pause',stage='pauses',target_duration=2)]
        p=self.plan(events);self.assertEqual(sum(b-a for a,b in p['removed']),2000)
        transcript=dict(version=1,source_id=self.source['id'],words=[dict(id='w',source_id=self.source['id'],start=1,end=5,text='speech')])
        p=self.plan(events,transcript=transcript);self.assertFalse(p['valid'])
        p=self.plan([events[1]],transcript=transcript)
        self.assertEqual(p['removed'],[])
    def test_short_segments_edges_empty(self):
        for events in [[self.event(0,2)],[self.event(8,10)],[self.event(2,4),self.event(4.001,6)]]:
            p=self.plan(events);m=self.render(p);self.assertEqual(sf.info(m['path']).frames,p['output_samples'])
        p=self.plan([self.event(0,10)]);self.assertFalse(p['valid'])
        with self.assertRaises(ValueError):self.render(p)
    def test_crossfade_timeline_and_counts(self):
        p=self.plan([self.event()]);self.assertEqual(p['output_samples'],8990)
        t=Timeline(p);self.assertEqual(Timeline.from_dict(json.loads(json.dumps(t.export()))).output_to_source(1995),[1995,3005]);self.assertEqual(t.source_to_output(2500),[])
        self.assertEqual(t.output_to_source(1995),[1995,3005]);self.assertEqual(t.source_time(3.005),[1.995])
        m=self.render(p);x,rate=sf.read(m['path'],dtype='float32');self.assertEqual(len(x),8990)
        np.testing.assert_array_equal(x[:1990],self.audio[:1990]);np.testing.assert_array_equal(x[2000:],self.audio[3010:])
        self.assertEqual(fingerprint(self.source['path']),self.source['id'])
        self.assertEqual(json.loads(Path(m['timeline_path']).read_text())['segments'],t.export()['segments'])
    def test_boundary_fades_preserve_duration(self):
        p=self.plan([self.event(0,1),self.event(8,10)],settings=RenderSettings(crossfade_ms=0,fade_in_ms=10,fade_out_ms=10))
        m=self.render(p);x,_=sf.read(m['path'],dtype='float32')
        self.assertEqual(len(x),7000);self.assertEqual(x[0],0);self.assertEqual(x[-1],0)
        np.testing.assert_array_equal(x[10:-10],self.audio[1010:7990])

    def test_no_edits_exact_samples(self):
        m=self.render(self.plan());x,_=sf.read(m['path'],dtype='float32');np.testing.assert_array_equal(x,self.audio)
    def test_gain_ramps_and_no_stacking(self):
        events=[self.event(1,4,'Reduce Volume',gain_db=-6),self.event(2,5,'Reduce Volume',gain_db=-12),self.event(6,7,'Silence')]
        m=self.render(self.plan(events));x,_=sf.read(m['path'],dtype='float32')
        np.testing.assert_allclose(x[2500:2600],self.audio[2500:2600]*10**(-12/20),rtol=1e-6)
        np.testing.assert_array_equal(x[6010:6990],0);self.assertEqual(x[1000],self.audio[1000]);self.assertEqual(x[6999],self.audio[6999])
    def test_transcript_justified_and_partial(self):
        words=[dict(id='w',source_id=self.source['id'],start=2,end=3,text='um'),dict(id='x',source_id=self.source['id'],start=4,end=5,text='hello')]
        transcript=dict(version=1,source_id=self.source['id'],words=words)
        e=self.event(word_ids=['w'],stage='fillers');p=self.plan([e],transcript=transcript);d=derive_transcript(p,transcript)
        self.assertEqual(d['removed_word_ids'],['w']);self.assertEqual(d['words'][0]['source_start'],4);self.assertLess(d['words'][0]['output_start'],4)
        e=self.event(2.2,2.8,word_ids=['w']);p=self.plan([e],transcript=transcript);d=derive_transcript(p,transcript);self.assertTrue(d['words'][0]['requires_edit_review'])
    def test_cancel_failure_recovery_and_cache(self):
        flag=Flag();flag.set()
        with self.assertRaises(CancelledError):self.render(self.plan(),cancel=flag)
        with patch('auk_local.audio_editing.audio_info',side_effect=OSError('disk failure')):
            with self.assertRaises(OSError):self.render(self.plan())
        self.assertEqual(list((self.root/'outputs').iterdir()),[])
        a=self.render(self.plan(),preview=True);b=self.render(self.plan(),preview=True);self.assertEqual(a['id'],b['id'])
        c=self.render(self.plan([self.event()]),preview=True);self.assertNotEqual(a['id'],c['id'])
    def test_changed_preview_reuses_decode_cache(self):
        import subprocess
        first=self.event(1,3,'Reduce Volume',gain_db=-12)
        self.render(self.plan([first]),preview=True)
        popen=subprocess.Popen
        with patch('auk_local.audio_editing.subprocess.Popen',wraps=popen) as calls:
            self.render(self.plan([first,self.event(6,7,'Silence')]),preview=True)
        decodes=[call for call in calls.call_args_list if '-nostdin' in call.args[0]]
        self.assertEqual(decodes,[])
        self.assertTrue(list((self.root/'outputs'/'.preview-cache').glob('*.npy')))

    def test_inflight_cancel_cleans_partial(self):
        flag=Flag()
        def progress(_):flag.set()
        with self.assertRaises(CancelledError):self.render(self.plan(),cancel=flag,progress=progress)
        self.assertEqual(list((self.root/'outputs').iterdir()),[])
    def test_persistence_stale_output_retained(self):
        p=Pipeline(self.root/'pipeline.json');p.denoised(self.source);m=self.render(self.plan())
        p.data['stages']['editing']=dict(status='complete',output=m);p.save();self.assertEqual(p.leveling_input,m)
        p.set_events([Event(**self.event())],self.source['id']);self.assertIsNone(p.leveling_input);self.assertTrue(Path(m['path']).exists())
        p=Pipeline(p.path);self.assertEqual(p.data['stages']['editing']['status'],'stale')
        old=inputs_signature(p.data,{},[]);p.data['events'][0]['enabled']=False;self.assertNotEqual(old,inputs_signature(p.data,{},[]))
    def test_silent_thousands_and_equal_power(self):
        events=[self.event(i/1000,(i+1)/1000) for i in range(0,6000,2)]
        p=self.plan(events);self.assertEqual(len(p['operations']),3000)
        self.render(p)
        m=self.render(self.plan([self.event()],settings=RenderSettings(curve='equal-power')));self.assertTrue(Path(m['path']).exists())
        sf.write(self.root/'silent.wav',np.zeros(10000,dtype='float32'),1000,subtype='FLOAT');self.source=audio_info(self.root/'silent.wav');self.render(self.plan([self.event()]))
    def test_crossfade_protected_margin(self):
        transcript=dict(version=1,source_id=self.source['id'],words=[dict(id='x',source_id=self.source['id'],start=3,end=4,text='hello')])
        p=self.plan([self.event()],transcript=transcript);self.assertTrue(p['valid']);self.assertEqual(p['segments'][1]['crossfade'],0)
    def test_precision_preserved_pcm32_and_double_stereo(self):
        for subtype in ('PCM_32','DOUBLE'):
            values=np.column_stack([np.arange(10000,dtype='float64')/2**31,np.arange(10000,dtype='float64')/2**30])
            sf.write(self.root/'precision.wav',values,1000,subtype=subtype)
            self.source=audio_info(self.root/'precision.wav');before,_=sf.read(self.source['path'],dtype='float64',always_2d=True)
            m=self.render(self.plan());after,_=sf.read(m['path'],dtype='float64',always_2d=True)
            np.testing.assert_array_equal(before,after);self.assertEqual(m['pcm_format'],'IEEE_FLOAT_64')
    def test_silent_join_zero_crossing_and_plan_hash(self):
        sf.write(self.root/'silence.wav',np.zeros(10000),1000,subtype='FLOAT');self.source=audio_info(self.root/'silence.wav')
        p=self.plan([self.event()]);self.assertEqual(p['segments'][1]['crossfade'],0)
        p=self.plan([self.event()],settings=RenderSettings(zero_crossing=True));self.render(p)
        p['output_samples']-=1
        with self.assertRaises(ValueError):self.render(p)
    def test_disk_space_and_permission_failures(self):
        p=self.plan()
        class Disk:free=0
        with patch('auk_local.audio_editing.shutil.disk_usage',return_value=Disk()):
            with self.assertRaises(OSError):self.render(p)
        with patch('auk_local.audio_editing.tempfile.TemporaryDirectory',side_effect=PermissionError('denied')):
            with self.assertRaises(PermissionError):self.render(p)
        self.assertTrue(self.render(p))

    def test_stale_source_rejected(self):
        p=self.plan();sf.write(self.source['path'],np.zeros(10000),1000)
        with self.assertRaises(ValueError):self.render(p)

if __name__=='__main__':unittest.main()
