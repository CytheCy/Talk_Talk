"""QT_QPA_PLATFORM=offscreen python3 scripts/test_stage3_gui.py"""
import json
import os
from pathlib import Path
import sys
import tempfile
from time import monotonic
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt,QUrl
from PySide6.QtTest import QTest
from auk_local.gui import Window
from auk_local.pipeline import fingerprint
from auk_local.transcription import parse_words

ROOT=Path(__file__).resolve().parents[1]
app=QApplication.instance() or QApplication([])


class FillerGUI(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        with patch.dict(os.environ,{'XDG_STATE_HOME':str(self.root/'state')}):self.window=Window()
        self.addCleanup(self.window.close)
        self.tab=self.window.fillers
        self.source=self.root/'input.wav';self.source.write_bytes((ROOT/'artifacts/reference/input-15s.wav').read_bytes())
        self.before=fingerprint(self.source)
        self.window.unwanted.load(str(self.source));self.wait()

    def wait(self):
        deadline=monotonic()+60
        while monotonic()<deadline:
            app.processEvents();QTest.qWait(10)
            if not self.window.unwanted.busy() and not self.tab.busy():break
        app.processEvents()
        self.assertFalse(self.tab.busy(),self.tab.status.text())
        self.assertFalse(self.window.unwanted.busy())

    def mock_transcript(self):
        audio=self.tab.audio
        words=parse_words([dict(word=t,start=i*.5,end=i*.5+.3,probability=.9) for i,t in enumerate(['[UM]','I','like','the','the','robot.'])],audio,'mock','v1',0)
        self.window.pipeline.set_transcript(dict(version=1,source_id=audio['id'],words=words,text='[UM] I like the the robot.',settings=self.tab.transcription_settings()))

    def test_three_tabs_shared_timeline_and_decisions(self):
        self.assertEqual([self.window.tabs.tabText(i) for i in range(3)],['Noise Removal','Unwanted Sounds','Filler Words'])
        self.assertEqual(self.tab.audio,self.window.unwanted.audio)
        self.mock_transcript();self.tab.detect()
        self.assertEqual(len(self.tab.events),3)
        self.assertTrue(all(not e.enabled for e in self.tab.events))
        e=self.tab.events[0];self.tab.select_id(e.id);self.tab.review(True)
        self.assertTrue(e.enabled);self.assertEqual(e.review_status,'approved')
        self.assertNotIn('[UM]',self.tab.cleaned.text())
        self.assertIn('[UM]',self.tab.transcript_view.toPlainText())
        self.assertEqual(self.tab.wave.current,e.id)
        self.tab.word_clicked(QUrl('word:'+e.word_ids[0]))
        self.assertEqual(self.tab.selected_event().id,e.id)
        self.tab.filter_text.setText('Repeated words')
        self.assertEqual(sum(not self.tab.table.isRowHidden(r) for r in range(3)),1)
        self.tab.filter_text.clear()
        with patch.object(self.tab.player,'play'):
            self.tab.preview('Silence');self.wait()
        self.assertTrue(self.tab.preview_path.exists(),self.tab.status.text())
        self.tab.stop()
        self.assertEqual(fingerprint(self.source),self.before)
        self.window.unwanted.persist()
        self.assertIn('transcript',self.window.pipeline.data)
        self.assertEqual(len(self.window.pipeline.data['filler_events']),3)
        self.tab.transcribe()
        self.assertFalse(self.tab.busy())
        self.assertIn('saved transcript',self.tab.status.text())
        self.window.unwanted.invalidate()
        self.assertIsNone(self.tab.audio)
        self.assertNotIn('transcript',self.window.pipeline.data)

    def test_real_transcription_detection_persistence(self):
        self.tab.transcribe();self.wait()
        data=self.window.pipeline.data.get('transcript')
        self.assertIsNotNone(data,self.tab.status.text())
        self.assertTrue(data['words']);self.assertIn('start',data['words'][0])
        self.tab.detect();self.assertTrue(self.tab.events)
        self.tab.events[0].enabled=True;self.tab.persist()
        from auk_local.pipeline import Pipeline
        restored=Pipeline(self.window.pipeline.path)
        self.assertEqual(restored.data['transcript']['source_id'],self.before)
        self.assertEqual(restored.data['filler_events'][0]['id'],self.tab.events[0].id)
        self.assertEqual(fingerprint(self.source),self.before)

    def test_cancel_and_clear_transcript(self):
        self.mock_transcript();self.tab.detect()
        self.window.pipeline.data['transcription_settings']={'model':'medium','backend':'ct2','language':'en'}
        # Exercise cancellation without prompting to download Medium.
        with patch('auk_local.filler_gui.model_files_present', return_value=True):
            self.tab.transcribe()
        QTest.qWait(30);self.tab.cancel();self.wait()
        self.assertTrue(self.tab.cancelled)
        self.assertIsNotNone(self.window.pipeline.data.get('transcript'))
        self.assertTrue(self.tab.transcribe_button.isEnabled())
        self.tab.clear_transcript()
        self.assertNotIn('transcript',self.window.pipeline.data)
        self.assertEqual(self.tab.events,[])
        self.assertEqual(fingerprint(self.source),self.before)

if __name__=='__main__':unittest.main()
