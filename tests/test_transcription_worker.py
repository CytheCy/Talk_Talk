import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch
import numpy as np
import soundfile as sf
from auk_local.pipeline import audio_info
from auk_local import transcription_worker
from auk_local.transcription_worker import CrisperProvider


class WorkerTests(unittest.TestCase):
    def setUp(self):
        # Keep the native torch extension out of the temporary sys.modules patch.
        self.enterContext(patch.dict(sys.modules, {'torch': SimpleNamespace(set_num_threads=lambda _: None)}))

    def test_install_repairs_interrupted_conversion_copy(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        converted = root / 'conversion'
        converted.mkdir()
        (converted / 'model.bin').write_bytes(b'converted')
        target = root / 'small' / 'ct2-int8'
        target.mkdir(parents=True)
        converter = SimpleNamespace(ensure_ct2_model=lambda *args, **kwargs: converted)
        self.enterContext(patch.dict(sys.modules, {'crisperwhisper.converter': converter}))
        self.enterContext(patch.object(transcription_worker, 'cache_root', return_value=root))
        self.enterContext(patch.object(transcription_worker, 'MANIFEST', {'small': {'files': {}}}))
        self.enterContext(patch.object(transcription_worker, 'emit'))
        settings = dict(model='small', backend='ct2')
        self.assertFalse(transcription_worker.model_files_present(settings))
        transcription_worker.install()
        self.assertTrue(transcription_worker.model_files_present(settings))
        self.assertEqual((target / 'model.bin').read_bytes(), b'converted')

    def test_bounded_longform_checkpoint_resume_and_settings_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);audio=root/'long.wav'
            sf.write(audio,np.zeros(125*16000,dtype='float32'),16000)
            source=audio_info(audio);calls=[]
            class Model:
                def __init__(self,*a,**kw):pass
                def transcribe(self,samples,**kwargs):
                    calls.append((len(samples),kwargs))
                    return SimpleNamespace(text='the the [UM]',words=[dict(word=t,start=i*.3,end=i*.3+.2,probability=.9) for i,t in enumerate(['the','the','[UM]'])])
            checkpoint=root/'checkpoint.json'
            provider=CrisperProvider();settings=dict(model='small',backend='ct2',language='en')
            with patch.dict(sys.modules,{'crisperwhisper':SimpleNamespace(CrisperWhisperModel=Model)}),patch('auk_local.transcription_worker.verify',return_value=root):
                first=provider.transcribe(source,settings,lambda **_:None,checkpoint)
                self.assertEqual(len(calls),2)
                self.assertTrue(all(n<=124*16000 for n,_ in calls))
                self.assertTrue(all(k['mode']=='verbatim' and k['longform_strategy']=='continuation' for _,k in calls))
                second=provider.transcribe(source,settings,lambda **_:None,checkpoint)
                self.assertEqual(len(calls),2)
                self.assertEqual(first['words'],second['words'])
                provider.transcribe(source,{**settings,'language':'de'},lambda **_:None,checkpoint)
                self.assertEqual(len(calls),4)

    def test_error_preserves_completed_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);audio=root/'long.wav';sf.write(audio,np.zeros(121*16000,dtype='float32'),16000)
            source=audio_info(audio);checkpoint=root/'checkpoint.json';calls=[]
            class Model:
                def __init__(self,*a,**kw):pass
                def transcribe(self,samples,**kwargs):
                    calls.append(True)
                    if len(calls)==2:raise KeyboardInterrupt()
                    return SimpleNamespace(text='um',words=[dict(word='um',start=1,end=2)])
            with patch.dict(sys.modules,{'crisperwhisper':SimpleNamespace(CrisperWhisperModel=Model)}),patch('auk_local.transcription_worker.verify',return_value=root):
                with self.assertRaises(KeyboardInterrupt):CrisperProvider().transcribe(source,{},lambda **_:None,checkpoint)
            self.assertEqual(len(json.loads(checkpoint.read_text())['blocks']),1)
