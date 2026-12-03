import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from dataclasses import asdict,replace
from threading import Event as Flag
from unittest.mock import patch
import numpy as np
import soundfile as sf
from auk_local.pipeline import Pipeline,audio_info,fingerprint,Event
from auk_local.audio_editing import render
from auk_local.edit_plan import compile_plan
from auk_local.exporting import *
from auk_local.automation import approve,DEFAULTS,Orchestrator,project_lock
from auk_local.leveling import quality_comparison
from auk_local.cancellation import CancelledError

class ExportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        rate=24000;t=np.arange(rate)/rate;sf.write(self.root/'source.wav',.05*np.sin(2*np.pi*220*t),rate,subtype='FLOAT')
        self.p=Pipeline(self.root/'project.json');self.p.original(audio_info(self.root/'source.wav'));self.p.denoised(audio_info(self.root/'source.wav'))
        self.source=self.p.active;self.hash=fingerprint(self.source['path'])
    def export(self,s=None,**kw):return export_project(self.p,self.root/'exports','sample',[s or ExportSettings()],kind='denoised',confirm=True,**kw)
    def test_capabilities(self):
        c=capabilities();self.assertIn('wav',c);self.assertIn('pcm_s24le',c['wav'])
        with patch('subprocess.check_output',return_value=' A..... flac encoder\n'):self.assertEqual(capabilities(),{'flac':['flac']})
    def test_presets_crud_roundtrip(self):
        presets=Presets(self.p);presets.save('Mine',BUILTINS['Podcast']);presets.save('Renamed',presets.values['Mine'],'Mine');self.assertNotIn('Mine',presets.values)
        presets.export_file(self.root/'presets.json');presets.delete('Renamed');presets.import_file(self.root/'presets.json');self.assertIn('Renamed',presets.values);presets.restore();self.assertEqual(presets.values['Podcast']['bitrate'],128)
        self.assertIn('Renamed',Pipeline(self.p.path).data['export_presets'])
    def test_invalid_config(self):
        for kwargs in (dict(format='bad'),dict(codec='aac'),dict(channels=3),dict(sample_rate=123),dict(metadata={'secret':'a'}),dict(artwork='missing'),dict(mode='abc')):
            with self.assertRaises(ValueError):ExportSettings(**kwargs).validate()
    def test_wav_exact_and_integrity(self):
        result=self.export();record=result['manifest']['audio'][0]['validation'];self.assertEqual(record['measurements']['sample_count'],24000);self.assertTrue(verify_bundle(result['directory']));self.assertEqual(fingerprint(self.source['path']),self.hash)
        self.assertEqual(record['codec'],'pcm_s24le');self.assertIsNotNone(record['measurements']['true_peak_db'])
    def test_encoders(self):
        for fmt in capabilities():
            if fmt=='wav':continue
            with self.subTest(fmt=fmt):
                s=ExportSettings(format=fmt,codec=FORMATS[fmt][0],sample_rate=48000 if fmt=='opus' else 0,mode='vbr' if fmt=='ogg' else 'cbr')
                result=self.export(s,collision='rename');v=result['manifest']['audio'][0]['validation'];self.assertFalse(v['failures']);self.assertEqual(v['codec'],CODECS[fmt])
                if fmt not in LOSSLESS:self.assertTrue(any('timing' in w for w in v['warnings']))
    def test_metadata_resample_channels(self):
        result=self.export(ExportSettings(sample_rate=48000,channels=2,metadata={'title':'Test title','artist':'Narrator'}));v=result['manifest']['audio'][0]['validation'];self.assertEqual(v['measurements']['sample_rate'],48000);self.assertEqual(v['measurements']['channels'],2);self.assertEqual(v['metadata']['title'],'Test title')
    def test_warning_confirmation(self):
        with self.assertRaises(ReviewRequired):export_project(self.p,self.root,'a',[ExportSettings()],kind='denoised')
    def test_stale_no_fallback(self):
        with self.assertRaisesRegex(ValueError,'stale'):select_source(self.p)
        self.p.data['stages']['editing']=dict(status='stale',output=self.source)
        with self.assertRaises(ValueError):select_source(self.p,'edited')
    def test_corrupt_source(self):
        Path(self.source['path']).write_bytes(b'corrupt')
        with self.assertRaises(ValueError):self.export()
    def test_bundle_and_transcript(self):
        transcript=dict(version=1,source_id=self.source['id'],words=[dict(id='w',source_id=self.source['id'],text='Hello',start=.1,end=.8)])
        self.p.data['transcript']=transcript;plan=compile_plan(self.source,[],transcript);self.p.data['editing_plan']=plan
        edited=render(plan,self.root/'edited',transcript);self.p.data['stages']['editing']=dict(status='complete',output=edited)
        result=export_project(self.p,self.root/'exports','bundle',[ExportSettings(),ExportSettings(**BUILTINS['Podcast'])],kind='edited',companions=['txt','md','timestamped.txt','srt','vtt','words.json','original.json','original.txt','original.md','original.srt','original.vtt','original.words.json','leveling.json','timeline.json','edits.json','measurements.json','report.md'],confirm=True)
        self.assertTrue(verify_bundle(result['directory']));folder=Path(result['directory']);self.assertEqual((folder/'bundle.txt').read_text(),'Hello\n');self.assertIn('00:00:00,100 --> 00:00:00,800',(folder/'bundle.srt').read_text())
        for item in result['manifest']['files']:self.assertFalse(Path(item['path']).is_absolute())
        (folder/'bundle.txt').write_text('tampered')
        with self.assertRaises(ValueError):verify_bundle(folder)
    def test_subtitle_nonoverlap(self):
        words=[dict(text='a',start=0,end=1),dict(text='b',start=.5,end=2),dict(text='c',start=None,end=None),dict(text='d',start=2,end=3)]
        s=subtitles(words,max_words=1);self.assertIn('00:00:01,000 --> 00:00:02,000',s);self.assertTrue(subtitles(words,'vtt').startswith('WEBVTT'))
    def test_collision_and_safe_name(self):
        first=self.export()
        with self.assertRaises(FileExistsError):self.export()
        second=self.export(collision='rename');self.assertNotEqual(first['directory'],second['directory']);self.assertTrue(verify_bundle(first['directory']))
        self.assertNotIn('/',safe_name('../../bad/file'))
    def test_atomic_cancel_and_failure(self):
        cancel=Flag();cancel.set()
        with self.assertRaises(CancelledError):self.export(cancel=cancel)
        self.assertEqual(list((self.root/'exports').iterdir()),[])
        with patch('auk_local.exporting.encode',side_effect=RuntimeError('failure')):
            with self.assertRaises(RuntimeError):self.export()
        self.assertEqual(list((self.root/'exports').iterdir()),[]);self.export()
    def test_peak_warning_measured(self):
        result=self.export(ExportSettings(true_peak=-9));self.assertIsNotNone(result['manifest']['audio'][0]['validation']['measurements']['true_peak_db'])
    def test_quality_guard(self):
        self.assertEqual(quality_comparison({'speech_variation_db':8},{'speech_variation_db':10})['status'],'worsened')
        self.assertEqual(quality_comparison({}, {})['status'],'Not measured')
    def test_approval_ambiguous_never(self):
        e=asdict(Event(self.source['id'],'Vocal fillers',.1,.3,stage='fillers',action='Remove',score=1,requires_review=True))
        config={**DEFAULTS,'approve_vocal_fillers':True,'approve_sounds':True,'approve_pauses':True}
        self.assertFalse(approve([e],config)[0]['enabled']);e['requires_review']=False;self.assertTrue(approve([e],config)[0]['enabled']);e['category']='Context-dependent words';self.assertFalse(approve([e],config)[0]['enabled'])
    def test_lock(self):
        with project_lock(self.p):
            with self.assertRaises(RuntimeError):
                with project_lock(self.p):pass
    def test_orchestration_review_cache_resume(self):
        config={**DEFAULTS,'enabled':['editing'],'mode':'assisted','review_stops':['before-editing']}
        runner=Orchestrator(self.p);self.assertEqual(runner.run(config)['status'],'Awaiting review');self.assertEqual(runner.run(config,resume=True)['status'],'Completed');ident=self.p.leveling_input['id'];runner.run(config);self.assertEqual(self.p.leveling_input['id'],ident)
        self.assertEqual(Pipeline(self.p.path).leveling_input['id'],ident)
    def test_orchestration_failure_and_cancel(self):
        config={**DEFAULTS,'mode':'automatic','enabled':['leveling'],'review_stops':[]}
        with self.assertRaises(ValueError):Orchestrator(self.p).run(config)
        self.assertEqual(self.p.data['automation']['stages']['leveling']['status'],'Failed')
        cancel=Flag();cancel.set();self.assertEqual(Orchestrator(self.p,cancel).run(config)['status'],'Cancelled')
    def test_cli(self):
        result=subprocess.run([str(Path(__file__).resolve().parents[1]/'audio-cleanup'),'status','--project',str(self.p.path)],capture_output=True,text=True);self.assertEqual(result.returncode,0,result.stderr);self.assertEqual(json.loads(result.stdout)['original']['id'],self.source['id'])

    def test_standalone_and_explicit_overwrite(self):
        result=export_standalone(self.p,self.root/'standalone','sample',ExportSettings(),kind='denoised',confirm=True)
        target=Path(result['path']);self.assertTrue(target.is_file())
        with self.assertRaises(FileExistsError):export_standalone(self.p,self.root/'standalone','sample',ExportSettings(),kind='denoised',confirm=True)
        export_standalone(self.p,self.root/'standalone','sample',ExportSettings(),kind='denoised',confirm=True,collision='overwrite')
        self.assertEqual(len(list(target.parent.glob('*.previous-*'))),1)
        result=self.export();self.export(collision='overwrite');self.assertTrue(verify_bundle(result['directory']))
    def test_only_dependent_settings_invalidate_cache(self):
        config={**DEFAULTS,'mode':'automatic','enabled':['editing'],'review_stops':[]}
        runner=Orchestrator(self.p);runner.run(config);ident=self.p.leveling_input['id']
        self.p.data['leveling_settings']={'ratio':2};runner.run(config)
        self.assertEqual(self.p.leveling_input['id'],ident)
        self.p.data['editing_settings']={'fade_in_ms':3};runner.run(config)
        self.assertNotEqual(self.p.leveling_input['id'],ident)
    def test_uncertain_review_policy_blocks_destructive(self):
        self.p.data['filler_events']=[asdict(Event(self.source['id'],'Context-dependent words',.1,.2,stage='fillers',action='Remove',requires_review=True))]
        result=Orchestrator(self.p).run({**DEFAULTS,'mode':'automatic','enabled':['editing'],'review_stops':[],'uncertain':'review'})
        self.assertEqual(result['status'],'Awaiting review');self.assertIsNone(self.p.leveling_input)
    def test_missing_encoder_and_disk_space(self):
        with patch('auk_local.exporting.capabilities',return_value={}):
            with self.assertRaises(ValueError):self.export()
        from collections import namedtuple
        usage=namedtuple('Usage','total used free')
        with patch('shutil.disk_usage',return_value=usage(1,1,0)):
            with self.assertRaises(OSError):self.export()
    def test_recovery_marks_running_cancelled(self):
        self.p.data['automation']={'stages':{'editing':{'status':'Running'}}};self.p.save()
        self.assertEqual(Pipeline(self.p.path).data['automation']['stages']['editing']['status'],'Cancelled')
        self.p.data['automation']['stages']['editing']=dict(status='Running',owner_pid=__import__('os').getpid());self.p.save()
        self.assertEqual(Pipeline(self.p.path).data['automation']['stages']['editing']['status'],'Running')

    def test_gui_lease_blocks_second_instance_and_external_writer(self):
        from auk_local.automation import GUIProjectLease
        lease=GUIProjectLease(self.p);self.addCleanup(lease.close)
        with self.assertRaises(RuntimeError):GUIProjectLease(self.p)
        code="import subprocess,sys;sys.exit(subprocess.call([sys.executable,'-m','auk_local.cleanup_cli','stage','--stage','editing','--project',sys.argv[1]]))"
        result=subprocess.run([__import__('sys').executable,'-c',code,str(self.p.path)],capture_output=True,text=True)
        self.assertEqual(result.returncode,1);self.assertIn('open in the GUI',result.stdout)
    def test_scoped_manual_rules_still_reject_uncertainty(self):
        e=asdict(Event(self.source['id'],'Coughing',.1,.3,action='Silence',requires_review=False))
        config={**DEFAULTS,'manual_rules':[dict(source_id=self.source['id'],stage='unwanted',category='Coughing',action='Silence',maximum_duration=.3)]}
        self.assertTrue(approve([e],config)[0]['enabled']);e['requires_review']=True;self.assertFalse(approve([e],config)[0]['enabled'])

    def test_cover_artwork_in_supported_containers(self):
        import zlib,struct
        def chunk(kind,data):return struct.pack('>I',len(data))+kind+data+struct.pack('>I',zlib.crc32(kind+data)&0xffffffff)
        artwork=self.root/'cover.png';artwork.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',16,16,8,2,0,0,0))+chunk(b'IDAT',zlib.compress((b'\0'+bytes([255,0,0])*16)*16))+chunk(b'IEND',b''))
        for fmt in ('mp3','m4a','flac'):
            with self.subTest(fmt=fmt):
                if fmt not in capabilities():continue
                result=self.export(ExportSettings(format=fmt,codec=FORMATS[fmt][0],artwork=str(artwork)),collision='rename')
                path=Path(result['directory'])/('sample.'+fmt)
                streams=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-of','json',str(path)]))['streams']
                self.assertTrue(any(s.get('disposition',{}).get('attached_pic') for s in streams))

    def test_summary_counts_merged_operations_once(self):
        events=[asdict(Event(self.source['id'],'Coughing',a,b,action='Remove',enabled=True,requires_review=False,review_status='approved')) for a,b in ((.1,.4),(.2,.5))]
        self.p.data['editing_plan']=compile_plan(self.source,events);result=summary(self.p)
        self.assertEqual(result['applied_decisions']['Remove'],1);self.assertEqual(result['applied_event_decisions'],2);self.assertEqual(result['applied_by_stage']['unwanted'],1)

if __name__=='__main__':unittest.main()
