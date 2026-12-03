"""Run with Fedora system Python: QT_QPA_PLATFORM=offscreen python3 scripts/test_stage2_gui.py."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import wave
from time import monotonic
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtTest import QTest
from auk_local.pipeline import Pipeline, Event, fingerprint
from auk_local.unwanted_gui import UnwantedTab
from auk_local.gui import Window

app = QApplication.instance() or QApplication([])


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.source=self.root/'source.wav'
        with wave.open(str(self.source),'wb') as audio:
            audio.setnchannels(2);audio.setsampwidth(2);audio.setframerate(44100)
            audio.writeframes(b'\0'*44100*4*2)
        self.before=fingerprint(self.source)
        self.pipeline=Pipeline(self.root/'pipeline.json')
        self.tab=UnwantedTab(self.pipeline)
        self.tab.show()
        self.addCleanup(self.tab.close)

    def wait_worker(self):
        deadline=monotonic()+30
        while self.tab.busy() and monotonic()<deadline:
            app.processEvents();QTest.qWait(10)
        app.processEvents()
        self.assertFalse(self.tab.busy())

    def load(self):
        self.tab.load(str(self.source));self.wait_worker()
        self.assertIsNotNone(self.tab.audio,self.tab.status.text())

    def test_real_model_waveform_playback_and_persistence(self):
        self.load()
        self.assertEqual(self.tab.audio['sample_rate'],44100)
        self.assertEqual(self.tab.audio['channels'],2)
        self.assertTrue(self.tab.wave.peaks)
        self.tab.detect();self.wait_worker()
        self.assertEqual(self.tab.events,[])
        self.assertEqual(self.tab.progress.value(),100)
        self.assertEqual(fingerprint(self.source),self.before)
        self.assertTrue(Path(self.pipeline.data['stages']['unwanted']['evidence']).exists())
        self.tab.events=[Event(self.tab.audio['id'],'Coughing',.2,.4,score=.8),Event(self.tab.audio['id'],'Sniffing',1,1.2,score=.6)]
        self.tab.persist()
        self.tab.select_id(self.tab.events[1].id)
        self.assertEqual(self.tab.wave.current,self.tab.events[1].id)
        self.tab.table.sortItems(2,Qt.SortOrder.DescendingOrder)
        self.tab.select_id(self.tab.events[0].id)
        self.assertEqual(self.tab.selected_event().id,self.tab.events[0].id)
        self.tab.table.item(self.tab.table.currentRow(),0).setCheckState(Qt.CheckState.Checked)
        self.assertTrue(self.tab.events[0].enabled)
        self.tab.play_event(.1)
        self.assertEqual(self.tab.stop_at,500)
        self.tab.stop()
        self.tab.settings_data()
        restored=Pipeline(self.pipeline.path)
        self.assertEqual(restored.data['events'][0]['id'],self.tab.events[0].id)
        self.tab.range_field.setCurrentText('Detection Score')
        self.tab.range_min.setValue(.7)
        self.assertEqual(sum(not self.tab.table.isRowHidden(i) for i in range(2)),1)
        self.tab.invalidate()
        self.assertIsNone(self.tab.audio)
        self.assertEqual(self.pipeline.data['events'],[])

    def test_changed_source_discards_decisions(self):
        self.load()
        self.source.write_bytes(b'changed')
        self.assertFalse(self.tab.source_unchanged())
        self.assertIsNone(self.tab.audio)

    def test_cancellation_terminates_worker(self):
        self.load()
        self.tab.detect()
        QTest.qWait(30)
        self.tab.cancel();self.wait_worker()
        self.assertTrue(self.tab.cancelled)
        self.assertTrue(self.tab.detect_button.isEnabled())
        self.assertEqual(fingerprint(self.source),self.before)

    def test_noise_success_handoff_and_hardlink_protection(self):
        with patch.dict(os.environ,{'XDG_STATE_HOME':str(self.root/'state')}):
            window=Window()
        self.addCleanup(window.close)
        clean=self.root/'clean.wav'
        clean.write_bytes(self.source.read_bytes())
        window.output_path=clean
        window.finished(0,QProcessStatus)
        deadline=monotonic()+30
        while window.unwanted.busy() and monotonic()<deadline:
            app.processEvents();QTest.qWait(10)
        self.assertEqual(window.pipeline.active['path'],str(clean))
        self.assertEqual(window.tabs.count(),6)
        self.assertFalse(hasattr(window,'destination'))
        self.assertFalse(hasattr(window,'format'))
        managed = window.intermediate_output(self.source,'Remove noise')
        self.assertEqual(managed.parent,window.pipeline.path.parent/'intermediates')
        self.assertEqual(managed.suffix,'.wav')
        self.assertNotEqual(managed,self.source)
        window.resume.setChecked(True)
        self.assertEqual(window.intermediate_output(self.source,'Remove noise'),managed)
        managed.parent.mkdir(parents=True,exist_ok=True)
        managed.write_bytes(clean.read_bytes())
        self.assertNotEqual(window.intermediate_output(self.source,'Remove noise'),managed)
        alias=self.root/'alias.wav'
        alias.hardlink_to(self.source)
        window.source.setText(str(self.source))
        with patch.object(window,'intermediate_output',return_value=alias), patch.object(QMessageBox,'warning') as warning:
            window.start_job()
        warning.assert_called_once()
        self.assertEqual(fingerprint(self.source),self.before)


QProcessStatus = 0
if __name__=='__main__':
    unittest.main()
