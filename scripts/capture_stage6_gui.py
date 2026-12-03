"""Capture the real six-tab GUI using an isolated temporary state directory."""
import os
import sys
import tempfile
from pathlib import Path
from time import monotonic
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from auk_local.gui import Window
with tempfile.TemporaryDirectory() as tmp:
    os.environ['XDG_STATE_HOME']=tmp
    app=QApplication([]);window=Window();window.resize(1600,1050);window.show()
    def wait():
        deadline=monotonic()+60
        while monotonic()<deadline:
            app.processEvents();QTest.qWait(25)
            if not window.leveling.job and not window.editing.job and not any(t.busy() for t in (window.unwanted,window.fillers,window.pauses)):return
        raise RuntimeError(window.leveling.status.text())
    window.unwanted.load(str(Path('artifacts/reference/input-15s.wav').resolve()));wait()
    window.editing.build();wait();window.editing.launch('render');wait()
    window.leveling.refresh();wait();window.leveling.launch('render');wait()
    window.tabs.setCurrentIndex(5);app.processEvents()
    window.grab().save('artifacts/stage6/gui.png');window.leveling.grab().save('artifacts/stage6/voice-leveling-tab.png')
    assert window.pipeline.export_input and window.leveling.output_wave.peaks
    print('Six tabs, verified output and both waveforms present:',window.leveling.status.text())
    window.close()
