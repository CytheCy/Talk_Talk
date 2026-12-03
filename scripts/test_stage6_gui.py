"""Offscreen Stage 6 tests with real subprocess DSP and Stage 5 handoff."""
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
from auk_local.gui import Window
app=QApplication.instance() or QApplication([])
class LevelingGUI(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        with patch.dict(os.environ,{'XDG_STATE_HOME':self.tmp.name}):self.w=Window()
        self.addCleanup(self.w.close);self.tab=self.w.leveling
        self.w.unwanted.load(str(Path(__file__).resolve().parents[1]/'artifacts/reference/input-15s.wav'));self.wait()
        self.w.editing.build();self.wait();self.w.editing.launch('render');self.wait();self.tab.refresh();self.wait()
    def wait(self):
        end=monotonic()+90
        while monotonic()<end:
            app.processEvents();QTest.qWait(20)
            if not self.tab.job and not self.w.editing.job and not any(t.busy() for t in (self.w.unwanted,self.w.fillers,self.w.pauses)):return
        self.fail(self.tab.status.text())
    def test_handoff_render_playback_invalidation(self):
        self.assertEqual(self.w.tabs.count(),7);self.assertEqual(self.w.tabs.tabText(5),'Voice Leveling');self.assertTrue(self.tab.analysis,self.tab.status.text())
        self.tab.launch('render');self.wait();self.assertIsNotNone(self.w.pipeline.export_input,self.tab.status.text());self.assertTrue(self.tab.output_wave.peaks)
        self.tab.seek(1);self.tab.side.setCurrentText('output')
        end=monotonic()+3
        while self.tab.pending_seek is not None and monotonic()<end:app.processEvents();QTest.qWait(20)
        self.assertAlmostEqual(self.tab.player.position()/1000,1,delta=.1)
        self.tab.match.setChecked(True);self.assertLessEqual(self.tab.audio.volume(),1)
        self.tab.options['ratio'].setValue(2);self.assertIsNone(self.w.pipeline.export_input);self.assertEqual(self.w.pipeline.data['stages']['editing']['status'],'complete')
    def test_preview_cache_and_cancel(self):
        self.tab.launch('preview');self.wait();self.assertIsNotNone(self.tab.output,self.tab.status.text());ident=self.tab.output['id'];self.assertTrue(self.tab.output['temporary_preview'])
        self.tab.launch('preview');self.wait();self.assertEqual(ident,self.tab.output['id']);self.assertIsNone(self.w.pipeline.export_input)
        self.tab.launch('render');self.tab.cancel();self.wait();self.assertIsNone(self.w.pipeline.export_input)
    def test_presets_persistence_and_clear(self):
        self.tab.preset.setCurrentText('Natural Narration');self.assertEqual(self.tab.options['ratio'].value(),1.7)
        with patch('auk_local.leveling_gui.QInputDialog.getText',return_value=('My voice',True)):self.tab.save_preset()
        self.assertIn('My voice',self.w.pipeline.data['leveling_presets'])
        self.tab.launch('render');self.wait();path=self.tab.output['path'];self.tab.clear_output();self.assertTrue(Path(path).exists());self.assertIsNone(self.w.pipeline.export_input)
    def test_phrase_and_automatic_methods_persist(self):
        self.tab.preset.setCurrentText('Phrase-Aware Natural Narration')
        self.assertEqual(self.tab.settings()['method'],'Phrase-Aware Leveling')
        self.tab.launch('render');self.wait();self.assertIsNotNone(self.w.pipeline.export_input,self.tab.status.text())
        self.assertEqual(self.tab.output['selected_algorithm'],'Phrase-Aware Leveling')
        self.tab.authorized['No Leveling'].setChecked(True);self.tab.options['method'].setCurrentText('Automatic Selection')
        self.tab.launch('render');self.wait();self.assertIsNotNone(self.w.pipeline.export_input,self.tab.status.text())
        self.assertEqual(self.tab.output['selected_algorithm'],'No Leveling')
        self.assertEqual(self.w.pipeline.data['leveling_settings']['authorized_methods'],['No Leveling'])
    def test_no_input_no_fallback(self):
        self.w.pipeline.invalidate_editing();self.tab.refresh();self.assertIsNone(self.w.pipeline.leveling_input);self.tab.launch('render');self.assertIsNone(self.tab.job)
    def test_restore_output_and_preset_json(self):
        self.tab.launch('render');self.wait();ident=self.tab.output['id'];self.w.close()
        with patch.dict(os.environ,{'XDG_STATE_HOME':self.tmp.name}):self.w=Window()
        self.addCleanup(self.w.close);self.tab=self.w.leveling;self.wait()
        self.assertEqual(self.tab.output['id'],ident);self.assertTrue(self.tab.output_wave.peaks,self.tab.status.text())
        path=str(Path(self.tmp.name)/'preset.json')
        with patch('auk_local.leveling_gui.QFileDialog.getSaveFileName',return_value=(path,'')):self.tab.export_preset()
        with patch('auk_local.leveling_gui.QFileDialog.getOpenFileName',return_value=(path,'')):self.tab.import_preset()
        self.assertIn('Balanced Narration copy',self.tab.custom)
        self.tab.select_region(1,2);self.assertEqual(self.tab.region.currentText(),'Selected region')
if __name__=='__main__':unittest.main()
