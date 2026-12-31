"""Qt review UI; decoding and classification stay in an isolated subprocess."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import sys
from time import monotonic
import uuid

from PySide6.QtCore import Qt, QProcess, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QGroupBox,
    QLabel, QPushButton, QCheckBox, QDoubleSpinBox, QComboBox, QProgressBar, QSlider,
    QTableWidget, QTableWidgetItem, QHeaderView, QFileDialog, QMessageBox, QDialog,
    QDialogButtonBox, QScrollArea, QGridLayout, QLineEdit)
from auk_local.detection_worker import MODEL_FILES, model_dir
from auk_local.notifications import ring_bell
from auk_local.pipeline import Pipeline, Event, CATEGORIES, ACTIONS, atomic_json

ROOT = Path(__file__).resolve().parents[1]
COLORS = ['#d35f5f','#5299d3','#c79136','#9d6bd0','#5ba891','#c2649c',
          '#6892ac','#a69c38','#d77f41','#779f47','#8b7cbb','#478e9c']


def button(layout, text, slot):
    b = QPushButton(text)
    b.clicked.connect(slot)
    layout.addWidget(b)
    return b


def spin(value, low=0, high=1, step=.01):
    s = QDoubleSpinBox()
    s.setRange(low, high)
    s.setDecimals(3)
    s.setSingleStep(step)
    s.setValue(value)
    return s


class Waveform(QWidget):
    seek = Signal(float)
    selected = Signal(str)
    boundaryAdjusted = Signal(str, float, float)

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(170)
        self.peaks, self.events = [], []
        self.duration, self.offset, self.span, self.cursor = 0., 0., 1., 0.
        self.current = ''
        self.selection_range = None

    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), self.palette().base())
        width, height = self.width(), self.height()-24
        if not self.duration:
            return
        for event in self.events:
            if event.end < self.offset or event.start > self.offset+self.span:
                continue
            x = (event.start-self.offset)/self.span*width
            w = max(3., (event.end-event.start)/self.span*width)
            color = QColor(COLORS[list(CATEGORIES).index(event.category) % len(COLORS)] if event.category in CATEGORIES else '#999999')
            color.setAlpha(115 if event.enabled else 35)
            p.fillRect(int(x), 0, int(w), height, color)
            p.setPen(QPen(color.darker(), 3 if event.id == self.current else 1,
                          Qt.PenStyle.SolidLine if event.enabled else Qt.PenStyle.DashLine))
            p.drawRect(int(x), 0, int(w), height)
        if self.selection_range:
            start, end = self.selection_range
            left = max(0, (start-self.offset)/self.span*width)
            right = min(width, (end-self.offset)/self.span*width)
            if right > left:
                p.fillRect(int(left), 0, max(1, int(right-left)), height, QColor(21,91,181,95))
        # Optional pause evidence overlays reuse the shared source waveform.
        for a,b in getattr(self, 'speech', []):
            p.fillRect(int((a-self.offset)/self.span*width), height-8,
                       max(1,int((b-a)/self.span*width)), 6, QColor('#39885b'))
        for event in getattr(self,'upstream',[]):
            if event.get('enabled'):
                a,b=event['start'],event['end']
                p.fillRect(int((a-self.offset)/self.span*width),height-18,
                           max(1,int((b-a)/self.span*width)),7,QColor('#8b7cbb'))
        for event in self.events:
            if event.stage != 'pauses': continue
            for a,b in event.removal_intervals:
                p.fillRect(int((a-self.offset)/self.span*width), 0,
                           max(1,int((b-a)/self.span*width)), height, QColor(214,90,68,110))
            if event.requires_review:
                p.setPen(QPen(QColor('#c79136'),2,Qt.PenStyle.DashLine))
                for t in (event.start,event.end):
                    x=int((t-self.offset)/self.span*width);p.drawLine(x,0,x,height)
        p.setPen(QPen(QColor('#e85242'),2,Qt.PenStyle.DashLine))
        for a,b in getattr(self,'conflict_regions',[]):
            p.drawRect(int((a-self.offset)/self.span*width),0,max(2,int((b-a)/self.span*width)),height)
        p.setPen(QPen(QColor('#c79136'),2))
        for t in getattr(self,'junctions',[]):
            x=int((t-self.offset)/self.span*width);p.drawLine(x,0,x,height)
        p.setPen(QColor('#6e9fab'))
        for x in range(width):
            a = int((self.offset+x/width*self.span)/self.duration*len(self.peaks))
            b = max(a+1, int((self.offset+(x+1)/width*self.span)/self.duration*len(self.peaks)))
            chunk = self.peaks[max(0,a):min(len(self.peaks),b)]
            if chunk:
                lo, hi = min(v[0] for v in chunk), max(v[1] for v in chunk)
                p.drawLine(x, int(height/2-hi*height*.45), x, int(height/2-lo*height*.45))
        p.setPen(self.palette().text().color())
        for i in range(7):
            t = self.offset + i/6*self.span
            p.drawText(int(i/6*max(0,width-65)), height+19, f'{int(t)//60}:{t%60:05.2f}')
        p.setPen(QPen(QColor('#e85242'), 2))
        x = int((self.cursor-self.offset)/self.span*width)
        p.drawLine(x, 0, x, height)

    def mousePressEvent(self, event):
        current=next((e for e in self.events if e.id==self.current and e.stage=='pauses'),None)
        if current:
            for side in ('start','end'):
                x=(getattr(current,side)-self.offset)/self.span*max(1,self.width())
                if abs(event.position().x()-x)<7:
                    self.drag=(current.id,side);return
        t = max(0., min(self.duration, self.offset + event.position().x()/max(1,self.width())*self.span))
        self.seek.emit(t)
        matches = [e for e in self.events if e.start <= t <= e.end]
        if matches:
            self.selected.emit(min(matches, key=lambda e:e.end-e.start).id)

    def mouseMoveEvent(self,event):
        if not getattr(self,'drag',None):return
        identifier,side=self.drag
        current=next((e for e in self.events if e.id==identifier),None)
        if not current:return
        t=max(0.,min(self.duration,self.offset+event.position().x()/max(1,self.width())*self.span))
        if side=='start':current.start=max(0,min(t,current.end-.000001))
        else:current.end=min(self.duration,max(t,current.start+.000001))
        self.update()

    def mouseReleaseEvent(self,event):
        if not getattr(self,'drag',None):return
        identifier,_=self.drag;self.drag=None
        current=next((e for e in self.events if e.id==identifier),None)
        if current:self.boundaryAdjusted.emit(identifier,current.start,current.end)

    def navigate(self, event):
        self.current = event.id
        self.span = min(self.duration, max(4., (event.end-event.start)*4))
        self.offset = max(0., min(self.duration-self.span, event.start-self.span*.25))
        self.update()


class UnwantedTab(QWidget):
    inspected = Signal(dict, str)
    invalidated = Signal()
    stage = 'unwanted'
    events_key = 'events'
    settings_key = 'settings'
    categories = CATEGORIES
    worker_module = 'auk_local.detection_worker'
    runtime = '.venv-detection'
    setup_script = 'scripts/setup_detection.sh'


    def __init__(self, pipeline, parent=None):
        super().__init__(parent)
        self.pipeline = pipeline
        self.events = [Event(**e) for e in pipeline.data.get(self.events_key, [])]
        self.audio = pipeline.active
        self.worker = QProcess(self)
        self.worker.readyReadStandardOutput.connect(self.read_worker)
        self.worker.finished.connect(self.worker_done)
        self.worker.errorOccurred.connect(self.worker_error)
        self.pending = b''
        self.job = None
        self.cancelled = False
        self.result_path = pipeline.path.parent/(self.stage+'-worker-result.json')
        self.settings_path = pipeline.path.parent/(self.stage+'-settings.json')
        self.started = None
        self.revision = 0
        self.job_revision = 0
        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.player.setAudioOutput(self.audio_output)
        self.player.positionChanged.connect(self.position_changed)
        self.player.errorOccurred.connect(lambda *_: self.status.setText(self.player.errorString()))
        self.stop_at = None
        self.timer = QTimer(self, interval=500)
        self.timer.timeout.connect(self.elapsed)
        self.timer.start()
        outer = QVBoxLayout(self)
        self.info = QLabel('No denoised input. Process audio in Noise Removal or reopen processed audio.')
        self.info.setWordWrap(True)
        outer.addWidget(self.info)
        row = QHBoxLayout()
        button(row, 'Reopen Processed Audio…', self.reopen)
        self.install_button = QPushButton('Install / Verify Model')
        self.install_button.clicked.connect(self.install)
        row.addWidget(self.install_button)
        outer.addLayout(row)
        playback = QHBoxLayout()
        button(playback, 'Play', self.play)
        button(playback, 'Pause', self.player.pause)
        button(playback, 'Stop', self.stop)
        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 100000)
        self.seek_slider.sliderMoved.connect(lambda v:self.seek(v/100000*self.audio['duration']) if self.audio else None)
        playback.addWidget(self.seek_slider)
        self.clock = QLabel('0:00')
        playback.addWidget(self.clock)
        outer.addLayout(playback)

        group = QGroupBox('Detection settings · scores are not calibrated probabilities')
        grid = QGridLayout(group)
        self.checks, self.thresholds = {}, {}
        for i, category in enumerate(self.categories):
            check = QCheckBox(category)
            check.setChecked(category != 'Breathing')
            threshold = spin(.35)
            threshold.setToolTip('Advanced minimum classification score for '+category)
            self.checks[category], self.thresholds[category] = check, threshold
            grid.addWidget(check, i//4, (i%4)*2)
            grid.addWidget(threshold, i//4, (i%4)*2+1)
        self.sensitivity = spin(1., .5, 2., .1)
        self.minimum = spin(.06,.01,5.)
        self.padding = spin(.04,0,1.)
        self.merge = spin(.08,0,1.)
        for i, (label, widget) in enumerate([('Sensitivity',self.sensitivity),('Min duration (s)',self.minimum),('Padding (s)',self.padding),('Merge gap (s)',self.merge)]):
            grid.addWidget(QLabel(label),3,i*2)
            grid.addWidget(widget,3,i*2+1)
        self.auto = QCheckBox('Automatically select high-scoring detections')
        self.protect = QCheckBox('Protect regions containing speech')
        self.protect.setChecked(True)
        grid.addWidget(self.auto,4,0,1,4)
        grid.addWidget(self.protect,4,4,1,3)
        reset = QPushButton('Reset Defaults')
        reset.clicked.connect(lambda:self.apply_settings({}))
        grid.addWidget(reset,4,7)
        self.apply_settings(pipeline.data.get(self.settings_key, {}))
        for w in [*self.checks.values(),self.auto,self.protect]:
            w.toggled.connect(self.save_settings)
        for w in [*self.thresholds.values(),self.sensitivity,self.minimum,self.padding,self.merge]:
            w.valueChanged.connect(self.save_settings)
        self.detection_group = group
        if self.stage == 'unwanted':
            self.settings_dialog = QDialog(self)
            self.settings_dialog.setWindowTitle('Unwanted Sounds')
            self.settings_dialog.resize(1100, 350)
            settings_layout = QVBoxLayout(self.settings_dialog)
            settings_scroll = QScrollArea()
            settings_scroll.setWidgetResizable(True)
            settings_scroll.setWidget(group)
            settings_layout.addWidget(settings_scroll)
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
            buttons.rejected.connect(self.settings_dialog.reject)
            settings_layout.addWidget(buttons)
        else:
            outer.addWidget(group)
        controls = QHBoxLayout()
        self.detect_button = button(controls,'Detect Unwanted Sounds',self.detect)
        self.cancel_button = button(controls,'Cancel Detection',self.cancel)
        self.cancel_button.setEnabled(False)
        self.clear_button = button(controls,'Clear Results',self.clear)
        self.progress = QProgressBar()
        controls.addWidget(self.progress)
        outer.addLayout(controls)
        self.status = QLabel('Ready. Boundaries are approximate; review before editing.')
        self.status.setWordWrap(True)
        outer.addWidget(self.status)
        self.wave = Waveform()
        self.wave.events = self.events
        self.wave.seek.connect(self.seek)
        self.wave.selected.connect(self.select_id)
        outer.addWidget(self.wave)
        zoom = QHBoxLayout()
        button(zoom,'Zoom +',lambda:self.zoom(.5))
        button(zoom,'Zoom −',lambda:self.zoom(2))
        self.scroll = QSlider(Qt.Orientation.Horizontal)
        self.scroll.setRange(0,10000)
        self.scroll.valueChanged.connect(self.scroll_wave)
        zoom.addWidget(self.scroll)
        outer.addLayout(zoom)
        filters = QHBoxLayout()
        self.filter_category = QComboBox()
        self.filter_category.addItems(['All categories',*self.categories])
        self.filter_category.currentTextChanged.connect(self.filter_rows)
        filters.addWidget(self.filter_category)
        self.filter_text = QLineEdit(placeholderText='Filter text (category, time, duration, score)')
        self.filter_text.textChanged.connect(self.filter_rows)
        filters.addWidget(self.filter_text)
        self.range_field = QComboBox()
        self.range_field.addItems(['Start (s)', 'Duration (s)', 'Detection Score'])
        self.range_min = spin(0,0,999999,1)
        self.range_max = spin(999999,0,999999,1)
        for w in [self.range_field,self.range_min,self.range_max]:
            filters.addWidget(w)
        self.range_field.currentIndexChanged.connect(self.filter_rows)
        self.range_min.valueChanged.connect(self.filter_rows)
        self.range_max.valueChanged.connect(self.filter_rows)
        outer.addLayout(filters)
        self.table = QTableWidget(0,8)
        self.table.setHorizontalHeaderLabels(['Include','Sound','Start (s)','End (s)','Duration (s)','Detection Score','Speech Overlap','Action'])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSortingEnabled(True)
        self.table.itemChanged.connect(self.item_changed)
        self.table.itemSelectionChanged.connect(self.table_selected)
        self.table.cellDoubleClicked.connect(lambda *_:self.edit_selected())
        outer.addWidget(self.table,1)
        actions = QHBoxLayout()
        button(actions,'Play Selected Event',lambda:self.play_event(0))
        button(actions,'With Context',lambda:self.play_event(1.5))
        button(actions,'Select All',lambda:self.select_all(True))
        button(actions,'Deselect All',lambda:self.select_all(False))
        button(actions,'Delete Detection',self.delete)
        button(actions,'Add Manual Detection',self.add)
        button(actions,'Adjust / Action…',self.edit_selected)
        if self.stage == 'unwanted':
            button(actions,'Approve',lambda:self.review_decision(True))
            button(actions,'Reject',lambda:self.review_decision(False))
        outer.addLayout(actions)
        transfer = QHBoxLayout()
        self.transfer_layout = transfer
        button(transfer,'Export JSON…',self.export_json)
        button(transfer,'Import JSON…',self.import_json)
        self.count = QLabel()
        if self.stage == 'unwanted':
            settings_layout.insertLayout(settings_layout.count() - 1, transfer)
            outer.addWidget(self.count)
        else:
            transfer.addWidget(self.count)
            outer.addLayout(transfer)
        self.refresh()
        if self.audio:
            QTimer.singleShot(0, lambda:self.load(self.audio['path'], 'restore'))

    def show_settings(self):
        self.settings_dialog.exec()

    def settings_data(self):
        return dict(categories=[c for c,w in self.checks.items() if w.isChecked()],
            thresholds={c:w.value() for c,w in self.thresholds.items()}, sensitivity=self.sensitivity.value(),
            minimum_duration=self.minimum.value(),padding=self.padding.value(),merge_interval=self.merge.value(),
            auto_select=self.auto.isChecked(),protect_speech=self.protect.isChecked())

    def apply_settings(self, data):
        for c,w in self.checks.items():
            w.setChecked(c in data.get('categories',[c for c in self.categories if c!='Breathing']))
            self.thresholds[c].setValue(data.get('thresholds',{}).get(c,.35))
        for key,w,default in [('sensitivity',self.sensitivity,1.),('minimum_duration',self.minimum,.06),('padding',self.padding,.04),('merge_interval',self.merge,.08)]:
            w.setValue(data.get(key,default))
        self.auto.setChecked(data.get('auto_select',False))
        self.protect.setChecked(data.get('protect_speech',True))

    def save_settings(self, *_):
        self.pipeline.data[self.settings_key] = self.settings_data()
        self.pipeline.save()

    def launch(self, command, path=None, kind=None):
        # Every review tab can draw its waveform before installing analysis tools.
        preview = command == 'inspect'
        interpreter = ROOT/('.venv' if preview else self.runtime)/'bin/python'
        if command != 'install' and not os.access(interpreter, os.X_OK):
            self.status.setText('Noise Removal runtime is missing.' if preview else
                                'Install the detection runtime using Install / Verify Model.')
            return
        if self.busy():
            self.cancel()
            self.worker.waitForFinished(3000)
        self.job = (command,path,kind)
        self.job_revision = self.revision
        self.cancelled = False
        self.error = ''
        self.pending = b''
        self.started = monotonic()
        self.result_path.unlink(missing_ok=True)
        arguments = ['-m',self.worker_module,command]
        if path:
            arguments += [str(path),str(self.result_path)]
        if command == 'detect':
            self.status.setText('Starting unwanted sound detection…')
            self.pipeline.data['stages'].setdefault(self.stage,{}).update(status='analyzing', source_id=self.audio['id'])
            self.pipeline.save()
            atomic_json(self.settings_path,self.settings_data())
            arguments.append(str(self.settings_path))
        self.worker.setWorkingDirectory(str(ROOT))
        if command == 'install' and (self.stage == 'unwanted' or not interpreter.exists()):
            self.status.setText('Installing or verifying the detection runtime and model…')
            arguments = ['/bin/bash',str(ROOT/self.setup_script)]
        else:
            arguments.insert(0,str(interpreter))
        self.detect_button.setEnabled(False)
        self.install_button.setEnabled(False)
        self.clear_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.progress.setValue(0)
        self.worker.start('/usr/bin/setsid',arguments)

    def busy(self):
        return self.worker.state() != QProcess.ProcessState.NotRunning

    def cancel(self):
        self.cancelled = True
        if self.worker.processId():
            try:
                os.killpg(self.worker.processId(),signal.SIGTERM)
            except ProcessLookupError:
                pass
        self.status.setText('Cancelled. Existing reviewed decisions retained.')

    def worker_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.error = self.worker.errorString()
            self.worker_done(1,None)

    def read_worker(self):
        self.pending += bytes(self.worker.readAllStandardOutput())
        lines = self.pending.split(b'\n')
        self.pending = lines.pop()
        for line in lines:
            try:
                data = json.loads(line)
            except ValueError:
                continue
            if 'error' in data:
                self.error = data['error']
            if 'message' in data:
                self.status.setText(data['message'])
            if 'progress' in data:
                self.progress.setValue(data['progress'])

    def worker_done(self, code, _):
        self.read_worker()
        self.started = None
        self.detect_button.setEnabled(True)
        self.install_button.setEnabled(True)
        self.clear_button.setEnabled(True)
        self.cancel_button.setEnabled(False)
        if self.cancelled or code:
            if self.job and self.job[0] == 'detect':
                self.pipeline.data['stages'].setdefault(self.stage,{}).update(status='cancelled' if self.cancelled else 'failed')
                self.pipeline.save()
        if self.cancelled:
            return
        if code:
            if self.job and self.job[0] == 'inspect' and self.job[2] != 'original':
                self.audio = None
                self.events = []
                self.pipeline.invalidate('noise')
                self.pipeline.save()
                self.wave.duration = 0
                self.refresh()
            detail = self.error or bytes(self.worker.readAllStandardError()).decode(errors='replace')[-1500:]
            self.status.setText('Failed: '+detail)
            return
        command,path,kind = self.job
        try:
            if command == 'install':
                if kind == 'detect':
                    if self.revision != self.job_revision:
                        self.status.setText('Setup complete. Decisions changed during setup. Run detection again to replace them.')
                    elif self.audio and self.source_unchanged():
                        self.launch('detect', self.audio['path'])
                    return
                ring_bell()
                return
            data = json.loads(self.result_path.read_text())
            if command == 'inspect':
                if kind == 'original':
                    if self.pipeline.data['original'] != data['audio']:
                        self.invalidate()
                    self.pipeline.original(data['audio'])
                    self.inspected.emit(data['audio'],kind)
                    return
                if kind != 'restore' or not self.audio or data['audio']['id'] != self.audio['id']:
                    self.pipeline.denoised(data['audio'])
                    self.events = []
                self.audio = data['audio']
                self.wave.peaks = data['peaks']
                self.wave.duration = self.audio['duration']
                self.wave.span = max(.001,self.audio['duration'])
                self.wave.offset = 0
                self.player.setSource(QUrl.fromLocalFile(self.audio['path']))
                self.info.setText(f"{self.audio['path']}\n{self.audio['duration']:.2f} s · {self.audio['sample_rate']} Hz · {self.audio['channels']} channel(s) · Ready")
                self.status.setText('Ready. Boundaries are approximate; review before editing.')
                self.inspected.emit(self.audio,kind or 'denoised')
            elif command == 'detect':
                if self.revision != self.job_revision:
                    raise ValueError('Decisions were changed during detection; reviewed decisions retained. Run detection again to replace them.')
                if not self.audio or self.audio['id'] != data['audio']['id']:
                    raise ValueError('Input changed; stale detection results discarded.')
                events = [Event(**e) for e in data['events']]
                self.pipeline.set_events(events,self.audio['id'],self.stage)
                self.events = events
                evidence = self.pipeline.path.parent/'evidence'/f"{self.audio['id']}-{uuid.uuid4().hex}.json"
                atomic_json(evidence,data)
                self.pipeline.data['stages'][self.stage]['evidence'] = str(evidence)
                self.pipeline.save()
            self.refresh()
            if command == 'detect':
                ring_bell()
        except (ValueError,OSError,KeyError,TypeError) as exc:
            if command == 'detect':
                self.pipeline.data['stages'].setdefault(self.stage,{}).update(status='review' if self.events else 'failed')
                self.pipeline.save()
            self.status.setText(str(exc))

    def load(self, path, kind='denoised'):
        self.stop()
        if kind not in ('original','restore'):
            self.invalidate()
        if kind != 'original':
            self.info.setText('Inspecting '+str(path))
            self.detect_button.setEnabled(False)
        self.launch('inspect',path,kind)

    def invalidate(self):
        if self.busy():
            self.cancel()
            self.worker.waitForFinished(3000)
        self.stop()
        self.audio = None
        self.events = []
        self.wave.peaks = []
        self.wave.duration = 0
        self.pipeline.invalidate('noise')
        self.pipeline.save()
        self.invalidated.emit()
        self.info.setText('Upstream input changed. Process Noise Removal or reopen processed audio.')
        self.refresh()

    def reopen(self):
        path,_ = QFileDialog.getOpenFileName(self,'Open processed audio','','Audio (*.wav *.flac *.mp3 *.ogg *.aiff);;All files (*)')
        if path:
            self.load(path)

    def install(self):
        self.launch('install')

    def detect(self):
        if not self.audio:
            self.status.setText('Choose processed input audio first.')
            return
        if not self.source_unchanged():
            return
        if (not os.access(ROOT/self.runtime/'bin/python', os.X_OK)
                or any(not (model_dir()/name).is_file() for name in MODEL_FILES)):
            answer = QMessageBox.question(self, 'Set up Unwanted Sounds',
                'Download and install the missing YAMNet detection components, then analyze this audio? '
                'Your audio stays on this computer.')
            if answer == QMessageBox.StandardButton.Yes:
                self.launch('install', kind='detect')
            else:
                self.status.setText('To set up detection later, click Install / Verify Model.')
            return
        self.launch('detect', self.audio['path'])

    def elapsed(self):
        if self.started:
            self.count.setText(f'Elapsed {monotonic()-self.started:.0f} s · {len(self.events)} events')

    def seek(self, seconds):
        self.stop_at = None
        self.player.setPosition(int(seconds*1000))

    def play(self):
        self.stop_at = None
        self.player.play()

    def stop(self):
        self.stop_at = None
        self.player.stop()

    def position_changed(self, ms):
        self.wave.cursor = ms/1000
        self.wave.update()
        self.clock.setText(f'{ms//60000}:{ms/1000%60:05.2f}')
        if self.audio and not self.seek_slider.isSliderDown():
            self.seek_slider.setValue(int(ms/max(.001,self.audio['duration'])/1000*100000))
        if self.stop_at is not None and ms >= self.stop_at:
            self.player.pause()
            self.stop_at = None

    def zoom(self, factor):
        self.wave.span = min(max(.05,self.wave.span*factor),max(.05,self.wave.duration))
        self.scroll_wave()

    def scroll_wave(self, *_):
        self.wave.offset = self.scroll.value()/10000*max(0,self.wave.duration-self.wave.span)
        self.wave.update()

    def selected_event(self):
        row = self.table.currentRow()
        item = self.table.item(row,0)
        return next((e for e in self.events if item and e.id == item.data(Qt.ItemDataRole.UserRole)),None)

    def select_id(self, identifier):
        for row in range(self.table.rowCount()):
            if self.table.item(row,0).data(Qt.ItemDataRole.UserRole) == identifier:
                self.table.selectRow(row)
                self.table.scrollToItem(self.table.item(row,0))
                break

    def table_selected(self):
        event = self.selected_event()
        if event:
            self.wave.navigate(event)
            self.seek(event.start)

    def refresh(self):
        selected = self.selected_event()
        selected_id = selected.id if selected else None
        self.table.blockSignals(True)
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(self.events))
        for row,event in enumerate(self.events):
            values = ['',event.category,event.start,event.end,event.end-event.start,
                event.score if event.score is not None else 'Manual',
                ('Possible' if event.speech_overlap else 'No model evidence') + (' · Review' if event.requires_review else ''),
                event.action + (f' ({event.gain_db:g} dB)' if event.action == 'Reduce Volume' else '')]
            for col,value in enumerate(values):
                item = QTableWidgetItem()
                item.setData(Qt.ItemDataRole.DisplayRole,round(value,3) if isinstance(value,float) else value)
                item.setData(Qt.ItemDataRole.UserRole,event.id)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if col == 0:
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(Qt.CheckState.Checked if event.enabled else Qt.CheckState.Unchecked)
                self.table.setItem(row,col,item)
        self.table.setSortingEnabled(True)
        self.table.blockSignals(False)
        self.wave.events = self.events
        self.wave.update()
        self.count.setText(f'{len(self.events)} events · {sum(e.enabled for e in self.events)} included')
        self.filter_rows()
        if selected_id:
            self.select_id(selected_id)

    def source_unchanged(self):
        try:
            st = Path(self.audio['path']).stat()
            same = self.audio.get('stat') == [st.st_size,st.st_mtime_ns,st.st_ino]
        except OSError:
            same = False
        if not same:
            self.invalidate()
            self.status.setText('Audio file changed or disappeared. Reopen it before reviewing decisions.')
        return same

    def persist(self):
        self.revision += 1
        if self.audio and self.source_unchanged():
            self.pipeline.set_events(self.events,self.audio['id'],self.stage)
        self.refresh()

    def item_changed(self, item):
        if item.column() == 0:
            for e in self.events:
                if e.id == item.data(Qt.ItemDataRole.UserRole):
                    e.enabled = item.checkState() == Qt.CheckState.Checked
                    e.manually_modified = True
            self.persist()

    def filter_rows(self, *_):
        for row in range(self.table.rowCount()):
            category = self.table.item(row,1).text()
            text = ' '.join(self.table.item(row,col).text() for col in range(1,8)).lower()
            col = [2,4,5][self.range_field.currentIndex()]
            value = self.table.item(row,col).data(Qt.ItemDataRole.DisplayRole)
            outside = isinstance(value,(int,float)) and not self.range_min.value() <= value <= self.range_max.value()
            self.table.setRowHidden(row,outside or (self.filter_category.currentIndex()>0 and category!=self.filter_category.currentText()) or self.filter_text.text().lower() not in text)

    def play_event(self, context):
        event = self.selected_event()
        if event:
            self.seek(max(0,event.start-context))
            self.stop_at = min(self.audio['duration'],event.end+context)*1000
            self.player.play()

    def review_decision(self, approved):
        event = self.selected_event()
        if event:
            event.enabled = approved
            event.review_status = 'approved' if approved else 'rejected'
            event.requires_review = False
            event.manually_modified = True
            self.persist()

    def select_all(self, enabled):
        for event in self.events:
            event.enabled = enabled
            event.manually_modified = True
        self.persist()

    def clear(self):
        self.events = []
        self.persist()

    def delete(self):
        event = self.selected_event()
        if event:
            self.events.remove(event)
            self.persist()

    def add(self):
        if self.audio and self.audio['duration']>0:
            start = min(self.player.position()/1000,max(0,self.audio['duration']-.1))
            event = Event(self.audio['id'],'Coughing',start,min(self.audio['duration'],start+.25),
                          model='manual',model_version='1',method='manual',manually_modified=True)
            self.edit_event(event,True)

    def edit_selected(self):
        event = self.selected_event()
        if event:
            self.edit_event(event)

    def edit_event(self, event, new=False):
        dialog = QDialog(self)
        dialog.setWindowTitle('Manual decision · unchanged input timeline')
        form = QFormLayout(dialog)
        category = QComboBox()
        category.addItems(list(dict.fromkeys([event.category,*self.categories])))
        start = spin(event.start,0,self.audio['duration'])
        end = spin(event.end,0,self.audio['duration'])
        action = QComboBox()
        action.addItems([a for a in ACTIONS if a != 'Shorten Pause'])
        action.setCurrentText(event.action)
        gain = spin(event.gain_db,-96,0,1)
        enabled = QCheckBox('Include in future edit plan')
        enabled.setChecked(event.enabled)
        for label,w in [('Sound',category),('Start (s)',start),('End (s)',end),('Action',action),('Gain reduction (dB)',gain),('',enabled)]:
            form.addRow(label,w)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            if end.value() <= start.value():
                QMessageBox.warning(self,'Invalid boundaries','End must be after start.')
                return
            event.start,event.end,event.category = start.value(),end.value(),category.currentText()
            event.action,event.gain_db,event.enabled = action.currentText(),gain.value(),enabled.isChecked()
            event.manually_modified = True
            event.requires_review = True
            # User boundaries may extend into speech; do not imply safety.
            event.speech_overlap = True
            if new:
                self.events.append(event)
            self.persist()
            self.select_id(event.id)

    def export_json(self):
        if not self.audio or not self.source_unchanged():
            return
        path,_ = QFileDialog.getSaveFileName(self,'Export decisions','','JSON (*.json)')
        if path:
            try:
                self.pipeline.export_events(path,self.stage)
            except (OSError,ValueError) as exc:
                self.status.setText(str(exc))

    def import_json(self):
        if not self.audio or not self.source_unchanged():
            return
        path,_ = QFileDialog.getOpenFileName(self,'Import decisions','','JSON (*.json)')
        if path:
            try:
                self.pipeline.import_events(path,self.stage)
                self.events = [Event(**e) for e in self.pipeline.data.get(self.events_key, [])]
                self.refresh()
            except (OSError,ValueError,KeyError,TypeError) as exc:
                self.status.setText('Import rejected: '+str(exc))
