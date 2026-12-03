"""Offscreen Stage 4 integration, real Silero subprocess and preview playback."""
import os
import sys
import json
import tempfile
from pathlib import Path
from time import monotonic
import unittest
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication,QDialog
from PySide6.QtTest import QTest
from auk_local.gui import Window
from auk_local.pipeline import fingerprint,Event
from auk_local.pauses import CATEGORIES
app=QApplication.instance() or QApplication([])

class PauseGUI(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        with patch.dict(os.environ,{'XDG_STATE_HOME':str(self.root)}):self.w=Window()
        self.addCleanup(self.w.close);self.tab=self.w.pauses
        self.path=Path(__file__).resolve().parents[1]/'artifacts/reference/input-15s.wav';self.before=fingerprint(self.path)
        self.w.unwanted.load(str(self.path));self.wait()
    def wait(self):
        end=monotonic()+60
        while monotonic()<end:
            app.processEvents();QTest.qWait(10)
            if not any(t.busy() for t in (self.w.unwanted,self.w.fillers,self.tab)):break
        self.assertFalse(self.tab.busy(),self.tab.status.text());app.processEvents()
    def fixture(self):
        source=self.tab.audio
        self.w.pipeline.data['vad']=dict(source_id=source['id'],model_version='6.2',frames=[[i/10,(i+1)/10,.9 if 2<i/10<5 or 8<i/10<12 else 0.,0.] for i in range(150)])
        self.tab.detect()
    def test_four_tabs_shared_audio_real_vad_cached_preview(self):
        self.assertEqual([self.w.tabs.tabText(i) for i in range(4)],['Noise Removal','Unwanted Sounds','Filler Words','Pauses'])
        self.assertEqual(self.tab.audio,self.w.fillers.audio)
        self.tab.analyze();self.wait();self.assertIn('vad',self.w.pipeline.data)
        self.tab.detect();self.assertTrue(self.tab.events,self.tab.status.text())
        with patch.object(self.tab,'launch') as launch:
            self.tab.options['minimum_savings'].setValue(.05);self.tab.analyze();launch.assert_not_called()
        self.tab.select_id(self.tab.events[0].id);self.tab.review(True)
        self.tab.preview(True);self.wait();self.assertTrue(self.tab.preview_path.exists(),self.tab.status.text())
        deadline=monotonic()+5
        while not self.tab.player.duration() and monotonic()<deadline:app.processEvents();QTest.qWait(20)
        self.assertGreater(self.tab.player.duration(),0)
        self.assertEqual(fingerprint(self.path),self.before)
    def test_presets_filters_review_restore_persistence(self):
        self.fixture();self.tab.choose_preset('Tight Podcast');self.assertLess(self.tab.limits[CATEGORIES[1]].value(),.5)
        self.tab.choose_preset('Standard');self.assertEqual(self.tab.limits[CATEGORIES[1]].value(),.5)
        e=self.tab.events[0];self.tab.select_id(e.id);self.tab.review(True);self.assertTrue(e.enabled)
        self.tab.restore();self.assertEqual(e.estimated_savings,0);self.assertFalse(e.enabled)
        self.tab.filter_text.setText('End of recording');self.assertEqual(sum(not self.tab.table.isRowHidden(r) for r in range(self.tab.table.rowCount())),1)
        from auk_local.pipeline import Pipeline
        restored=Pipeline(self.w.pipeline.path);self.assertEqual(restored.data['pause_events'][0]['target_duration'],e.target_duration)
    def test_upstream_invalidation_and_clear(self):
        self.fixture();ids=[e.id for e in self.tab.events]
        e=self.tab.events[0];e.manually_modified=True;e.target_duration=.8;self.tab.persist()
        self.tab.signature='changed';self.tab.dependencies_changed();self.assertIn(e.id,[x.id for x in self.tab.events])
        self.tab.clear();self.assertEqual(self.tab.events,[]);self.assertIn('vad',self.w.pipeline.data)
        self.w.unwanted.invalidate();self.assertIsNone(self.tab.audio);self.assertNotIn('vad',self.w.pipeline.data)
    def test_cancel_responsive(self):
        self.fixture();before=[e.id for e in self.tab.events];self.w.pipeline.data.pop('vad')
        self.tab.analyze();self.tab.cancel();self.wait();self.assertEqual([e.id for e in self.tab.events],before)
        self.assertTrue(self.tab.detect_button.isEnabled())

    def test_manual_target_and_new_event(self):
        self.fixture();e=self.tab.events[1]
        def accept(dialog):
            from PySide6.QtWidgets import QDoubleSpinBox
            dialog.findChildren(QDoubleSpinBox)[2].setValue(.9)
            return QDialog.DialogCode.Accepted
        with patch.object(QDialog,'exec',accept):self.tab.edit_event(e)
        self.assertEqual(e.target_duration,.9);self.assertTrue(e.manually_modified)
        self.tab.select_id(e.id);self.tab.review(True);self.tab.detect()
        self.assertTrue(next(x for x in self.tab.events if x.id==e.id).enabled)
    def test_background_rules_responsive_and_stale_safe(self):
        self.fixture()
        self.tab.audio={**self.tab.audio,'duration':400.};self.w.pipeline.data['stages']['noise']['audio']=self.tab.audio
        self.tab.detect();self.assertTrue(self.tab.busy())
        self.tab.options['minimum_savings'].setValue(.2)
        self.wait()
        self.assertTrue(self.tab.events)
    def test_waveform_manual_boundary_protection(self):
        self.fixture();e=self.tab.events[1]
        self.tab.wave_adjusted(e.id,3.,e.end)
        changed=next(x for x in self.tab.events if x.id==e.id)
        self.assertFalse(changed.enabled);self.assertEqual(changed.removal_intervals,[])
        self.assertTrue(changed.manually_modified)
    def test_user_presets(self):
        self.fixture()
        with patch('auk_local.pause_gui.QInputDialog.getText',return_value=('My pacing',True)):
            self.tab.save_preset()
        self.assertIn('My pacing',self.w.pipeline.data['pause_presets'])
        self.tab.limits[CATEGORIES[1]].setValue(.8)
        self.tab.choose_preset('My pacing');self.assertEqual(self.tab.limits[CATEGORIES[1]].value(),.5)

if __name__=='__main__':unittest.main()
