"""Offscreen GUI integration with real FFmpeg worker and isolated project state."""
import os,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from time import monotonic
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from auk_local.gui import Window
from auk_local.pipeline import audio_info
app=QApplication.instance() or QApplication([])
class ExportGUI(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        with patch.dict(os.environ,{'XDG_STATE_HOME':self.tmp.name}):self.w=Window()
        self.addCleanup(self.w.close);self.tab=self.w.export
        self.w.pipeline.original(audio_info('artifacts/reference/input-5s.wav'));self.w.pipeline.denoised(audio_info('artifacts/reference/input-5s.wav'));self.tab.source_kind.setCurrentText('denoised');self.tab.destination.setText(self.tmp.name);self.tab.refresh()
    def wait(self):
        end=monotonic()+45
        while self.tab.job and monotonic()<end:app.processEvents();QTest.qWait(20)
        self.assertIsNone(self.tab.job,self.tab.status.text())
    def test_seven_tabs_and_explicit_stale(self):
        self.assertEqual(self.w.tabs.count(),7);self.assertEqual(self.w.tabs.tabText(6),'Export');self.tab.source_kind.setCurrentText('leveled');self.tab.refresh();self.assertIsNone(self.tab.source);self.tab.launch();self.assertIsNone(self.tab.job)
    def test_export_validate_and_presets(self):
        from PySide6.QtWidgets import QMessageBox
        with patch('auk_local.export_gui.QMessageBox.question',return_value=QMessageBox.StandardButton.Yes):self.tab.launch()
        self.wait();self.assertIsNotNone(self.tab.last,self.tab.status.text());self.assertTrue(Path(self.tab.last).exists());self.tab.validate();self.wait();self.assertIn('codec',self.tab.report.toPlainText())
        with patch('auk_local.export_gui.QInputDialog.getText',return_value=('My export',True)):self.tab.duplicate()
        self.assertIn('My export',self.tab.presets.values)
    def test_automation_manual(self):
        controls=self.w.pipeline_controls;controls.mode.setCurrentText('manual');controls.run(False)
        end=monotonic()+15
        while controls.job and monotonic()<end:app.processEvents();QTest.qWait(20)
        self.assertFalse(controls.job);self.assertTrue(self.w.tabs.isEnabled())
if __name__=='__main__':unittest.main()
