"""Exercise orchestration with an identity fixture engine, separate from model tests."""
from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf
from auk_local.cancellation import CancelledError
from auk_local.editor import EditOptions,edit_file
from auk_local.pipeline import Pipeline
from auk_local.project import create_project, import_source

class FixtureEngine:
    calls=[]
    closes=0
    def __init__(self,*args,**kwargs):pass
    def close(self):type(self).closes+=1
    def edit(self,x,sr,instruction,seed):
        self.calls.append(seed)
        return x,sr,dict(seed=seed,devices={'fixture':'CPU'},inference_seconds=0)

class EditorTests(unittest.TestCase):
    def test_import_and_edit_m4a(self):
        rate = 44100
        tone = .2 * np.sin(2 * np.pi * 440 * np.arange(rate) / rate)
        for codec, suffix in [('aac', '.m4a'), ('alac', '.M4A')]:
            with self.subTest(codec=codec), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / ('voice memo' + suffix)
                wav = root / 'stereo.wav'
                sf.write(wav, np.column_stack((tone, np.zeros_like(tone))), rate)
                subprocess.run(['ffmpeg', '-v', 'error', '-i', wav, '-c:a', codec, source], check=True)
                original = source.read_bytes()
                project = Pipeline(create_project(root / 'project'))
                project.original(import_source(project, source))
                source.unlink()
                imported = Path(Pipeline(project.path).data['original']['path'])
                output = imported.with_suffix('.wav')
                with patch('auk_local.editor.Engine', FixtureEngine):
                    report = edit_file(imported, 'Identity', output, EditOptions(device='cpu'))
                samples, sr = sf.read(output)
                self.assertEqual(sr, rate)
                self.assertEqual(report['samples'], len(tone))
                self.assertLess(np.sqrt(np.mean((samples - tone / 2)**2)), .005)
                self.assertEqual(imported.read_bytes(), original)

    def test_cancellation_recovers_completed_chunks_and_retains_rate(self):
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory);source=folder/'source.wav';output=folder/'output.wav'
            samples=(.1*np.sin(np.arange(82001)*.1)).astype(np.float32);sf.write(source,samples,16000,subtype='FLOAT')
            event=threading.Event();options=EditOptions(device='cpu');FixtureEngine.calls=[];FixtureEngine.closes=0
            def progress(message):
                if message['event']=='progress' and message['completed']==1:event.set()
            with patch('auk_local.editor.Engine',FixtureEngine):
                with self.assertRaises(CancelledError):edit_file(source,'Fixture identity test',output,options,progress=progress,cancel=event)
                self.assertFalse(output.exists());self.assertEqual(FixtureEngine.calls,[42])
                report=edit_file(source,'Fixture identity test',output,replace(options,resume=True))
            self.assertEqual(FixtureEngine.closes,2);self.assertEqual(FixtureEngine.calls,[42,43]);y,sr=sf.read(output,dtype='float32')
            self.assertEqual(sr,16000);self.assertEqual(len(y),len(samples));self.assertEqual(report['samples'],len(samples))
            # Rate conversion is not bit-identical, but duration and identity are retained.
            self.assertLess(float(np.sqrt(np.mean((y-samples)**2))),.001)
            with patch('auk_local.editor.Engine',side_effect=AssertionError('Completed chunks must be reused')):
                report=edit_file(source,'Fixture identity test',output,replace(options,resume=True,postprocess='original-phase'))
            self.assertTrue(report['postprocess']['complementary'])

    def test_precancel_and_input_overwrite_are_rejected(self):
        event=threading.Event();event.set()
        with self.assertRaises(CancelledError):edit_file('missing.wav','Fixture','output.wav',cancel=event)
        with self.assertRaisesRegex(ValueError,'differ'):edit_file('same.wav','Fixture','same.wav')

    def test_completed_vulkan_recording_reuses_chunks_without_loading_models(self):
        import hashlib,json
        class NativeFixture:
            loads=0
            def __init__(self,*args):type(self).loads+=1
            def close(self):pass
            def run(self,samples,sr,instruction,seed,spans,cache,resume,**kwargs):
                for i,(start,end) in enumerate(spans):
                    path=cache/f'{i:06}.wav';sf.write(path,samples[start:end],sr,subtype='FLOAT')
                    (cache/f'{i:06}.json').write_text(json.dumps(dict(seed=seed+i,devices={'fixture':'mock native'},inference_seconds=0,audio_sha256=hashlib.sha256(path.read_bytes()).hexdigest())))
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);source=root/'source.wav';output=root/'output.wav';sf.write(source,np.zeros(24000),24000)
            options=EditOptions(device='hybrid',gpu_backend='vulkan',quality='compact')
            with patch('auk_local.vulkan.VulkanBatchEngine',NativeFixture):
                edit_file(source,'Fixture identity',output,options)
                report=edit_file(source,'Fixture identity',output,replace(options,resume=True))
            self.assertEqual(NativeFixture.loads,1);self.assertEqual(report['reused_chunks'],1);self.assertEqual(report['performed_inference_chunks'],0)
