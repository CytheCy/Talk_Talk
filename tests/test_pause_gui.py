"""Waveform loading must work independently of Silero setup."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from auk_local.pipeline import Pipeline, atomic_json

try:
    from PySide6.QtWidgets import QApplication
    from auk_local import unwanted_gui
    from auk_local.pause_gui import PauseTab
except ModuleNotFoundError as exc:
    if exc.name != 'PySide6':
        raise
    raise unittest.SkipTest('PySide6 is required for GUI tests') from exc


class PauseWaveformTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
        cls.app = QApplication.instance() or QApplication([])

    def test_waveform_before_pause_setup(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(unwanted_gui, 'ROOT', root))
        python = root / '.venv/bin/python'
        python.parent.mkdir(parents=True)
        python.touch(mode=0o755)
        pipeline = Pipeline(root / 'pipeline.json')
        tab = PauseTab(pipeline)
        self.addCleanup(tab.deleteLater)
        audio = dict(path=str(root / 'input.wav'), id='input', duration=2.5,
                     sample_rate=16000, channels=1)
        pipeline.denoised(audio)
        with patch.object(tab.worker, 'start') as start:
            tab.load(audio['path'])
            self.assertEqual(start.call_args.args[1][:4],
                             [str(python), '-m', tab.worker_module, 'inspect'])
        peaks = [[-.4, .6], [-.2, .3]]
        atomic_json(tab.result_path, dict(audio=audio, peaks=peaks))
        with patch.object(tab.player, 'setSource'):
            tab.worker_done(0, None)
        self.assertEqual(tab.wave.peaks, peaks)
        self.assertEqual(tab.wave.duration, audio['duration'])
        self.assertEqual(tab.wave.span, audio['duration'])
        self.assertNotIn('vad', pipeline.data)
