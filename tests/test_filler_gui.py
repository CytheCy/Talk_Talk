"""Filter Words setup and handoff without network or model inference."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from auk_local.pipeline import Pipeline

try:
    from PySide6.QtWidgets import QApplication, QMessageBox
    from auk_local import filler_gui, unwanted_gui
except ModuleNotFoundError as exc:
    if exc.name != 'PySide6':
        raise
    raise unittest.SkipTest('PySide6 is required for GUI tests') from exc


class TranscriptionSetupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, XDG_CACHE_HOME=str(self.root)))
        for module in (filler_gui, unwanted_gui):
            self.enterContext(patch.object(module, 'ROOT', self.root))
        self.question = self.enterContext(patch.object(QMessageBox, 'question',
            return_value=QMessageBox.StandardButton.Yes))
        self.pipeline = Pipeline(self.root / 'pipeline.json')
        self.source = self.root / 'input.wav'
        self.source.touch()
        st = self.source.stat()
        self.pipeline.denoised(dict(path=str(self.source), id='input',
                                    stat=[st.st_size, st.st_mtime_ns, st.st_ino]))
        self.tab = filler_gui.FillerTab(self.pipeline)
        self.addCleanup(self.tab.deleteLater)
        self.start = self.enterContext(patch.object(self.tab.worker, 'start'))

    def interpreter(self, runtime):
        path = self.root / runtime / 'bin/python'
        path.parent.mkdir(parents=True)
        path.touch(mode=0o755)
        return str(path)

    def test_inspection_before_setup(self):
        python = self.interpreter('.venv')
        self.tab.load(self.source)
        self.assertEqual(self.start.call_args.args[1][:4],
                         [python, '-m', self.tab.worker_module, 'inspect'])

    def test_decline_preserves_review(self):
        self.pipeline.set_events([], 'input', 'fillers')
        self.question.return_value = QMessageBox.StandardButton.No
        self.tab.transcribe_button.click()
        self.question.assert_called_once()
        self.start.assert_not_called()
        self.assertEqual(self.pipeline.data['stages']['fillers']['status'], 'review')

    def test_install_then_transcribe(self):
        self.pipeline.data['transcription_settings'] = dict(
            model='medium', backend='ct2', language='en', timing='forced_aligner')
        self.tab.transcribe_button.click()
        self.assertEqual(self.start.call_args.args[1],
                         ['/bin/bash', str(self.root / self.tab.setup_script), 'medium', 'forced_aligner'])
        self.assertNotIn('fillers', self.pipeline.data['stages'])
        python = self.interpreter(self.tab.runtime)
        self.tab.worker_done(0, None)
        self.assertEqual(self.start.call_args.args[1][:4],
                         [python, '-m', self.tab.worker_module, 'transcribe'])
        self.assertEqual(self.pipeline.data['stages']['fillers']['status'], 'analyzing')

    def test_failed_setup_can_retry_with_partial_environment(self):
        self.interpreter(self.tab.runtime)
        self.tab.transcribe_button.click()
        self.tab.worker_done(1, None)
        self.start.assert_called_once()
        self.assertNotIn('fillers', self.pipeline.data['stages'])
        self.tab.transcribe_button.click()
        self.assertEqual(self.start.call_args.args[1][0], '/bin/bash')

    def test_manual_install_does_not_start_transcription(self):
        self.interpreter(self.tab.runtime)
        self.tab.install_button.click()
        self.assertEqual(self.start.call_args.args[1],
                         ['/bin/bash', str(self.root / self.tab.setup_script), 'small', 'attention'])
        with patch.object(unwanted_gui, 'ring_bell'):
            self.tab.worker_done(0, None)
        self.start.assert_called_once()
        self.assertNotIn('fillers', self.pipeline.data['stages'])

    def test_installed_model_runs_offline(self):
        from auk_local.transcription_worker import cache_root, MANIFEST
        python = self.interpreter(self.tab.runtime)
        model = cache_root() / 'small'
        (model / 'ct2-int8').mkdir(parents=True)
        for name in [*MANIFEST['small']['files'], 'ct2-integrity.json', 'ct2-int8/model.bin']:
            (model / name).touch()
        self.tab.transcribe_button.click()
        self.question.assert_not_called()
        self.assertEqual(self.start.call_args.args[1][:4],
                         [python, '-m', self.tab.worker_module, 'transcribe'])

    def test_cancelled_setup_does_not_transcribe(self):
        self.tab.transcribe_button.click()
        self.tab.cancel()
        self.tab.worker_done(0, None)
        self.start.assert_called_once()
        self.assertTrue(self.tab.transcribe_button.isEnabled())
        self.assertNotIn('fillers', self.pipeline.data['stages'])

    def test_changed_settings_prevent_resume(self):
        self.tab.transcribe_button.click()
        self.pipeline.data['transcription_settings'] = dict(model='turbo', backend='ct2', language='en')
        self.tab.worker_done(0, None)
        self.start.assert_called_once()
        self.assertNotIn('fillers', self.pipeline.data['stages'])
