import tempfile
import unittest
from pathlib import Path
import numpy as np
import soundfile as sf
from auk_local.pipeline import Event, audio_info, fingerprint
from auk_local.preview import render_preview


class PreviewTests(unittest.TestCase):
    def test_actions_and_source_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source.wav';rate=16000
            sf.write(source,np.full((rate*3,2),.3,dtype='float32'),rate)
            info=audio_info(source);before=fingerprint(source)
            e=Event(info['id'],'Vocal fillers',1,2,stage='fillers')
            lengths={}
            for action in ('Keep','Remove','Silence','Reduce Volume'):
                e.action=action;out=root/(action+'.wav')
                render_preview(info,e,out)
                data,sr=sf.read(out,always_2d=True);lengths[action]=len(data)
                self.assertEqual(data.shape[1],2)
                self.assertEqual(sr,rate)
                if action=='Silence':self.assertLess(abs(data[rate+100,0]),.001)
                if action=='Reduce Volume':self.assertAlmostEqual(data[rate+100,0],.3*10**(-12/20),places=3)
            self.assertLess(lengths['Remove'],lengths['Keep'])
            self.assertEqual(fingerprint(source),before)
            with self.assertRaises(ValueError):render_preview(info,e,source)
            alias=root/'alias.wav';alias.hardlink_to(source)
            with self.assertRaises(ValueError):render_preview(info,e,alias)
