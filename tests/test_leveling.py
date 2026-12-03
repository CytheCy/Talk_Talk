import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import asdict,replace
from threading import Event as Flag
from unittest.mock import patch
import numpy as np
import soundfile as sf
from auk_local.leveling import *
from auk_local.audio_editing import render as edit
from auk_local.edit_plan import compile_plan
from auk_local.pipeline import Event,Pipeline
from auk_local.cancellation import CancelledError

class LevelingTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
    def fixture(self,rate=16000,channels=1,seconds=18,silent=False):
        t=np.arange(round(seconds*rate))/rate
        envelope=np.where(t<5,.018,np.where(t<10,.12,.55))
        x=envelope*(np.sin(2*np.pi*220*t)+.25*np.sin(2*np.pi*440*t))/1.25
        x[(t>=5)&(t<6)]=0
        x[(t>=10)&(t<11)]=.0001*np.sin(2*np.pi*137*t[(t>=10)&(t<11)])
        if silent:x[:]=0
        if channels==2:x=np.stack([x,x*.8],axis=1)
        sf.write(self.root/'input.wav',x,rate,subtype='FLOAT');source=audio_info(self.root/'input.wav')
        events=[]
        if seconds>=15:
            events=[asdict(Event(source['id'],'Breathing',12,12.5,action='Reduce Volume',gain_db=-20,enabled=True,requires_review=False,review_status='approved'))]
        transcript=dict(words=[dict(id='word',text='fixture',start=0,end=seconds)])
        manifest=edit(compile_plan(source,events),self.root/'edited',transcript)
        return manifest,dict(source_id=source['id'],frames=[[0,5,1],[6,10,1],[11,seconds,1]])
    def run_render(self,source,vad,**kw):return render(source,self.root/'leveled',Settings(**kw),vad)
    def test_capabilities_and_parameters(self):
        self.assertIn('loudnorm',capabilities()['filters']);self.assertAlmostEqual(amp(-20),.1)
        for value in (dict(smoothing=4),dict(ratio=21),dict(true_peak=1),dict(rms_db=float('nan')),dict(policy='bad'),dict(dynamic=1)):
            with self.assertRaises(ValueError):Settings(**value).validate()
        self.assertIn('dynaudnorm=f=250:g=15',filters(Settings()));self.assertEqual(filters(Settings(dynamic=False,compression=False)),'anull')
    def test_missing_filters(self):
        with patch('subprocess.check_output',side_effect=['version','no filters']):
            with self.assertRaisesRegex(RuntimeError,'missing filters'):capabilities()
    def test_presets(self):
        for value in PRESETS.values():Settings(**value).validate()
        collection={};preset_save(collection,'Mine',PRESETS['Natural Narration']);preset_save(collection,'Renamed',collection['Mine'],'Mine');self.assertNotIn('Mine',collection)
        with self.assertRaises(ValueError):preset_save(collection,'Balanced Narration',{})
        self.assertEqual(json.loads(json.dumps(collection)),collection)
    def test_parser_and_dynamic_fallback(self):
        data=parse_loudnorm('prefix {"input_i":"-inf", "input_tp":"-1", "normalization_type":"dynamic"}')
        self.assertIsNone(data['input_i']);self.assertEqual(data['normalization_type'],'dynamic')
        with self.assertRaises(ValueError):parse_loudnorm('broken')
        source,vad=self.fixture();r=self.run_render(source,vad,lra=1,target_lufs=-10)
        self.assertEqual(r['normalization_mode'],'dynamic');self.assertTrue(any('fell back' in w for w in r['warnings']))
    def test_dynamic_leveling_protection_and_timing(self):
        source,vad=self.fixture();before_hash=fingerprint(source['path']);r=self.run_render(source,vad)
        a=r['input_measurements'];b=r['output_measurements']
        self.assertLess(b['speech_variation_db'],a['speech_variation_db']-2)
        x,rate=sf.read(source['path']);y,_=sf.read(r['path']);self.assertEqual(len(x),len(y));self.assertEqual(rate,r['sample_rate'])
        self.assertGreater(np.sqrt(np.mean(y[rate:4*rate]**2)),np.sqrt(np.mean(x[rate:4*rate]**2)))
        self.assertLess(np.sqrt(np.mean(y[14*rate:16*rate]**2)),np.sqrt(np.mean(x[14*rate:16*rate]**2)))
        np.testing.assert_array_equal(y[5*rate:6*rate],0)
        self.assertLessEqual(np.max(np.abs(y[12*rate:int(12.5*rate)])),np.max(np.abs(x[12*rate:int(12.5*rate)]))+1e-7)
        self.assertLessEqual(np.max(np.abs(y[10*rate:11*rate])),np.max(np.abs(x[10*rate:11*rate]))+1e-7)
        self.assertLessEqual(b['true_peak_db'],-1.47);self.assertEqual(b['clipped_samples'],0);self.assertEqual(fingerprint(source['path']),before_hash)
        for key in ('timeline_path','transcript_path'):self.assertEqual(Path(source[key]).read_bytes(),Path(r[key]).read_bytes())
    def test_independent_operations_and_loudness_target(self):
        source,vad=self.fixture()
        for s in (Settings(loudness=False,compression=False),Settings(dynamic=False,loudness=False),Settings(dynamic=False,compression=False,protect_non_speech=False,protect_reduced=False,speech_gain_db=30,lra=50)):
            r=render(source,self.root/'out',s,vad);self.assertEqual(r['sample_count'],source['sample_count'])
        self.assertAlmostEqual(r['output_measurements']['integrated_lufs'],-19,delta=.5)
        self.assertIsNotNone(r['first_pass']);self.assertEqual(r['normalization_mode'],'linear')
    def test_silent_short_and_stereo_rates(self):
        for rate,ch,duration,silent in ((8000,1,.05,False),(44100,2,3,False),(48000,1,2,True)):
            source,vad=self.fixture(rate,ch,duration,silent);r=self.run_render(source,vad)
            self.assertEqual(r['sample_count'],round(rate*duration));self.assertEqual(r['channels'],ch)
            if silent or duration<.4:self.assertIsNone(r['output_measurements']['integrated_lufs'])
            if silent:self.assertIsNone(r['output_measurements']['rms_db'])
    def test_impulse_alignment_begin_middle_end(self):
        rate=24000;x=np.zeros(rate*6,dtype='float32');positions=[0,rate*3,len(x)-1];x[positions]=[.2,.6,.3]
        sf.write(self.root/'impulse.wav',x,rate,subtype='FLOAT');source=audio_info(self.root/'impulse.wav');edited=edit(compile_plan(source,[]),self.root/'edit')
        r=self.run_render(edited,None,protect_non_speech=False);y,_=sf.read(r['path']);np.testing.assert_array_equal(np.flatnonzero(y),positions)
    def test_preview_cache_and_source_integrity(self):
        source,vad=self.fixture();s=Settings(loudness=False)
        a=render(source,self.root/'out',s,vad,preview=True);b=render(source,self.root/'out',s,vad,preview=True);self.assertEqual(a['id'],b['id'])
        c=render(source,self.root/'out',replace(s,ratio=2),vad,preview=True);self.assertNotEqual(c['cache_key'],a['cache_key'])
        with open(source['path'],'ab') as f:f.write(b'changed')
        with self.assertRaisesRegex(ValueError,'hash changed'):render(source,self.root/'out',s,vad)
    def test_cancellation_and_failure_recovery(self):
        source,vad=self.fixture();flag=Flag();flag.set()
        with self.assertRaises(CancelledError):render(source,self.root/'out',cancel=flag)
        def progress(value):
            if value['progress']>=.15:flag.set()
        flag.clear()
        with self.assertRaises(CancelledError):render(source,self.root/'out',cancel=flag,progress=progress)
        self.assertFalse(list((self.root/'out').glob('leveled-*')));self.assertFalse(list((self.root/'out').glob('.leveling-*')))
        with patch('auk_local.leveling.shutil.disk_usage',return_value=type('Disk',(),{'free':0})()):
            with self.assertRaisesRegex(OSError,'disk space'):render(source,self.root/'out')
    def test_persistence_invalidation_and_fallback(self):
        source,vad=self.fixture();p=Pipeline(self.root/'pipeline.json');p.data['stages']['editing']=dict(status='complete',output=source)
        r=self.run_render(source,None,loudness=False);p.data['stages']['leveling']=dict(status='complete',output=r);p.save();p=Pipeline(p.path);self.assertEqual(p.export_input['id'],r['id'])
        p.invalidate_editing();self.assertIsNone(p.export_input);self.assertEqual(p.data['stages']['leveling']['status'],'stale');self.assertTrue(Path(r['path']).exists())
    def test_clipping_measurement(self):
        sf.write(self.root/'clip.wav',np.ones(8000)*1.1,8000,subtype='FLOAT');m=measure(self.root/'clip.wav');self.assertEqual(m['clipped_samples'],8000)

    def test_extremely_quiet_transients_and_gain_bound(self):
        source,vad=self.fixture();x,rate=sf.read(source['path']);x[:5*rate]*=.001;x[8*rate]=.99
        # Make a new Stage 5 artifact rather than mutating an existing render.
        sf.write(self.root/'extreme.wav',x,rate,subtype='FLOAT');raw=audio_info(self.root/'extreme.wav');source=edit(compile_plan(raw,[]),self.root/'extreme-edited')
        vad=dict(source_id=raw['id'],frames=[[0,18,1]])
        result=render(source,self.root/'out',Settings(speech_gain_db=6),vad)
        y,_=sf.read(result['path']);mask=np.abs(x)>1e-8
        self.assertLessEqual(float(np.max(np.abs(y[mask]/x[mask]))),amp(6)+1e-5)
        self.assertLessEqual(result['output_measurements']['true_peak_db'],-1.47)
        self.assertEqual(result['output_measurements']['clipped_samples'],0)
    def test_missing_plan_conservative_fallback(self):
        source,vad=self.fixture();Path(source['timeline_path']).with_name('plan.json').unlink()
        result=self.run_render(source,vad);self.assertTrue(any('missing edit plan' in w for w in result['warnings']))
        x,_=sf.read(source['path']);y,_=sf.read(result['path']);self.assertLessEqual(float(np.max(np.abs(y))),float(np.max(np.abs(x)))+1e-6)
