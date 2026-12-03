"""A shared, nonblocking completion bell for desktop processing jobs."""
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtMultimedia import QSoundEffect
from PySide6.QtWidgets import QApplication


def ring_bell():
    app = QApplication.instance()
    if app is None:
        return
    # Keep the effect alive between jobs and while the sound plays.
    if not hasattr(app, '_completion_bell'):
        effect = QSoundEffect(app)
        effect.setVolume(0.5)
        effect.setSource(QUrl.fromLocalFile(str(
            Path(__file__).parent / 'assets' / 'completion-bell.wav')))
        app._completion_bell = effect
    app._completion_bell.play()
