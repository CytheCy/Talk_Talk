"""Offscreen Stage 5 integration using the real rendering worker and Qt decoder."""
import os
import sys
from pathlib import Path
import tempfile
from time import monotonic
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from PySide6.QtCore import Qt
from auk_local.gui import Window
from auk_local.pipeline import Event,Pipeline
app=QApplication.instance() or QApplication([])
class EditingGUI(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        with patch.dict(os.environ,{'XDG_STATE_HOME':self.tmp.name}):self.w=Window()
        self.addCleanup(self.w.close);self.tab=self.w.editing
        self.w.unwanted.load(str(Path(__file__).resolve().parents[1]/'artifacts/reference/input-15s.wav'))
        self.wait()
    def wait(self):
        end=monotonic()+60
        while monotonic()<end:
            app.processEvents();QTest.qWait(10)
            if not self.tab.job and not any(t.busy() for t in (self.w.unwanted,self.w.fillers,self.w.pauses)):return
        self.fail(self.tab.status.text())
    def fixture(self):
        e=Event(self.w.pipeline.active['id'],'Coughing',2,3,enabled=True,requires_review=False,review_status='approved',action='Remove')
        self.w.pipeline.set_events([e],e.source_id);self.tab.build();self.wait();return e
    def test_tabs_plan_preview_render_playback_and_staleness(self):
        self.assertEqual(self.w.tabs.count(),7);self.assertEqual(self.w.tabs.tabText(4),'Audio Editing');self.fixture()
        self.assertTrue(self.tab.render_button.isEnabled(),self.tab.status.text())
        self.tab.launch('preview');self.wait();self.assertTrue(self.tab.output['temporary_preview'],self.tab.status.text())
        self.tab.seek('output',1);self.tab.play()
        deadline=monotonic()+5
        while not self.tab.player.duration() and monotonic()<deadline:app.processEvents();QTest.qWait(20)
        self.assertGreater(self.tab.player.duration(),0)
        self.tab.player.pause();self.tab.seek('output',1);self.tab.switch('source')
        deadline=monotonic()+5
        while self.tab.pending_seek is not None and monotonic()<deadline:app.processEvents();QTest.qWait(20)
        self.assertAlmostEqual(self.tab.player.position()/1000,1,delta=.1)
        self.tab.launch('render');self.wait();self.assertIsNotNone(self.w.pipeline.leveling_input,self.tab.status.text())
        self.assertTrue(self.tab.output_wave.peaks)
        self.tab.options['crossfade_ms'].setValue(5);self.assertIsNone(self.w.pipeline.leveling_input);self.assertFalse(self.tab.render_button.isEnabled())
        self.assertTrue(Path(self.tab.output['path']).exists())
    def test_restore_rendered_waveforms(self):
        self.fixture();self.tab.launch('render');self.wait();self.w.close()
        with patch.dict(os.environ,{'XDG_STATE_HOME':self.tmp.name}):self.w=Window()
        self.addCleanup(self.w.close);self.tab=self.w.editing;self.wait()
        self.assertTrue(self.tab.source_wave.peaks,self.tab.status.text())
        self.assertTrue(self.tab.output_wave.peaks,self.tab.status.text())
        self.assertIsNotNone(self.w.pipeline.leveling_input)

    def test_conflict_resolve_and_persist(self):
        e=self.fixture();keep=Event(e.source_id,'Manual protection',2,3,enabled=True,requires_review=False,review_status='approved',action='Keep')
        self.w.pipeline.set_events([e,keep],e.source_id);self.tab.build();self.wait();self.assertFalse(self.tab.render_button.isEnabled())
        self.tab.excluded.add(e.id);self.tab.build();self.wait();self.assertTrue(self.tab.render_button.isEnabled(),self.tab.status.text())
        self.tab.filter.setText('no matches');self.assertTrue(self.tab.table.isRowHidden(0))
        self.assertIn('editing_plan',Pipeline(self.w.pipeline.path).data)
    def test_plan_json_roundtrip_and_origin(self):
        e=self.fixture();path=str(Path(self.tmp.name)/'plan.json')
        self.tab.table.selectRow(0)
        self.tab.open_origin();self.assertEqual(self.w.tabs.currentIndex(),1)
        with patch('auk_local.editing_gui.QFileDialog.getSaveFileName',return_value=(path,'JSON')):self.tab.export_plan()
        self.assertTrue(Path(path).exists())
        self.tab.options['crossfade_ms'].setValue(2)
        with patch('auk_local.editing_gui.QFileDialog.getOpenFileName',return_value=(path,'JSON')):self.tab.import_plan()
        self.wait();self.assertEqual(self.tab.options['crossfade_ms'].value(),10)
        self.assertTrue(self.tab.render_button.isEnabled(),self.tab.status.text())
    def test_cancel_remains_responsive(self):
        self.fixture();self.tab.launch('render');self.tab.cancel();self.wait();self.assertIsNone(self.w.pipeline.leveling_input)
        self.assertTrue(self.tab.render_button.isEnabled())
if __name__=='__main__':unittest.main()
