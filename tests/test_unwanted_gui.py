"""First-run detector setup without downloading any packages or models."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from auk_local.pipeline import Pipeline

try:
    from PySide6.QtWidgets import QApplication, QMessageBox
    from auk_local import unwanted_gui
except ModuleNotFoundError as exc:
    if exc.name != 'PySide6':
        raise
    raise unittest.SkipTest('PySide6 is required for GUI tests') from exc


class DetectionSetupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(unwanted_gui, 'ROOT', self.root))
        self.enterContext(patch.object(unwanted_gui, 'model_dir', return_value=self.root))
        self.question = self.enterContext(patch.object(QMessageBox, 'question',
            return_value=QMessageBox.StandardButton.Yes))
        self.pipeline = Pipeline(self.root / 'pipeline.json')
        self.tab = unwanted_gui.UnwantedTab(self.pipeline)
        self.addCleanup(self.tab.deleteLater)
        self.start = self.enterContext(patch.object(self.tab.worker, 'start'))
        source = self.root / 'input.wav'
        source.touch()
        stat = source.stat()
        self.tab.audio = dict(path=str(source), id='input',
                              stat=[stat.st_size, stat.st_mtime_ns, stat.st_ino])
        self.pipeline.denoised(self.tab.audio)

    def test_declining_install_preserves_review(self):
        self.pipeline.set_events([], 'input')
        self.question.return_value = QMessageBox.StandardButton.No
        self.tab.detect_button.click()
        self.question.assert_called_once()
        self.start.assert_not_called()
        self.assertEqual(self.pipeline.data['stages']['unwanted']['status'], 'review')
        self.assertIs(self.tab.install_button.parentWidget(), self.tab)

    def test_setup_then_detect(self):
        self.tab.detect_button.click()
        self.assertEqual(self.start.call_args.args[1], ['/bin/bash', str(self.root / self.tab.setup_script)])
        self.assertNotIn('unwanted', self.pipeline.data['stages'])
        interpreter = self.root / self.tab.runtime / 'bin/python'
        interpreter.parent.mkdir(parents=True)
        interpreter.touch(mode=0o755)
        self.tab.worker_done(0, None)
        self.assertEqual(self.start.call_args.args[1][:4],
                         [str(interpreter), '-m', self.tab.worker_module, 'detect'])
        self.assertEqual(self.pipeline.data['stages']['unwanted']['status'], 'analyzing')

    def test_failed_setup_does_not_start_detection(self):
        self.tab.detect_button.click()
        self.tab.worker_done(1, None)
        self.start.assert_called_once()
        self.assertTrue(self.tab.detect_button.isEnabled())
        self.assertNotIn('unwanted', self.pipeline.data['stages'])
