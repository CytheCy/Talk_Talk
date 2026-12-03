"""Qt desktop interface. The inference environment runs in a separate process."""

import json
import hashlib
import os
from pathlib import Path
import signal
import sys
import uuid
from time import monotonic

from PySide6.QtCore import QProcess, QSettings, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar,
    QPushButton, QVBoxLayout, QWidget, QTabWidget, QScrollArea,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from auk_local.editing_gui import EditingTab
from auk_local.leveling_gui import LevelingTab
from auk_local.export_gui import ExportTab, PipelineControls
from auk_local.pipeline import Pipeline
from auk_local.unwanted_gui import UnwantedTab
from auk_local.filler_gui import FillerTab
from auk_local.pause_gui import PauseTab
AUDIO_FILTER = 'Audio (*.wav *.flac *.ogg *.mp3 *.aiff *.aif);;All files (*)'
PRESETS = {
    'Remove background noise': 'Remove background noise.',
    'Reduce air conditioner noise': 'Remove steady air conditioner noise.',
    'Reduce traffic noise': 'Remove passing vehicle and traffic noise.',
    'Reduce room echo': 'Reduce room reverberation and echo.',
    'Isolate the speaker': 'Isolate the speaker and reduce environmental sounds.',
    'Improve speech clarity': 'Enhance speech clarity.',
    'Custom instruction': '',
}
PROFILES = {
    'Hybrid · Intel GPU and NPU': ['--device', 'hybrid', '--gpu-backend', 'vulkan'],
    'Integrated GPU': ['--device', 'gpu', '--gpu-backend', 'vulkan'],
    'NPU prioritized': ['--device', 'npu-prioritized', '--gpu-backend', 'vulkan'],
    'CPU + GPU + NPU · OpenVINO reference': ['--device', 'hybrid', '--gpu-backend', 'openvino', '--quality', 'reference'],
    'CPU + GPU + NPU · NPU generator': ['--device', 'hybrid', '--gpu-backend', 'openvino', '--quality', 'reference', '--component', 'generator=NPU'],
    'CPU reference': ['--device', 'cpu', '--gpu-backend', 'openvino', '--quality', 'reference'],
}


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Talk Talk')
        self.setWindowIcon(QIcon.fromTheme('audio-x-generic'))
        self.resize(1180, 980)
        self.settings = QSettings('AuK Local', 'Audio Editor')
        self.process = QProcess(self)
        self.process.readyReadStandardError.connect(self.read_progress)
        self.process.readyReadStandardOutput.connect(self.read_result)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        self.pending = b''
        self.error_text = ''
        self.output_path = None
        self.started_at = None
        self.eta_deadline = None
        self.cancelling = False
        self.generator_step = 0
        self.timer = QTimer(self, interval=1000)
        self.timer.timeout.connect(self.update_timing)

        state_dir = Path(os.environ.get('XDG_STATE_HOME', str(Path.home()/'.local/state'))) / 'auk-local'
        self.pipeline = Pipeline(state_dir/'pipeline.json')
        from auk_local.automation import GUIProjectLease
        self.project_lease = GUIProjectLease(self.pipeline)
        outer = QVBoxLayout(self)
        self.tabs = QTabWidget()
        outer.addWidget(self.tabs)
        noise = QWidget()
        self.tabs.addTab(noise, 'Noise Removal')
        layout = QVBoxLayout(noise)
        layout.setContentsMargins(22, 20, 22, 20)
        files = QGroupBox('Files')
        file_form = QFormLayout(files)
        self.source = QLineEdit(placeholderText='Choose an audio recording')
        self.source.editingFinished.connect(self.inspect_input)
        file_form.addRow('Input audio', self.file_row(self.source, self.choose_input))
        self.format = QComboBox()
        self.format.addItems(['WAV', 'FLAC'])
        self.format.setCurrentText(self.settings.value('format', 'WAV'))
        file_form.addRow('Output format', self.format)
        file_form.addRow(QLabel('Processed audio is saved automatically and used in Unwanted Sounds.'))
        layout.addWidget(files)
        self.input_metadata = QLabel('No input selected.')
        layout.addWidget(self.input_metadata)

        editing = QGroupBox('Editing')
        form = QFormLayout(editing)
        self.preset = QComboBox()
        self.preset.addItems(PRESETS)
        self.preset.currentTextChanged.connect(self.fill_instruction)
        self.instruction = QPlainTextEdit()
        self.instruction.setPlaceholderText('Describe what you want done to the audio')
        self.instruction.setFixedHeight(72)
        self.fill_instruction(self.preset.currentText())
        self.profile = QComboBox()
        self.profile.addItems(PROFILES)
        saved_profile = self.settings.value('profile', next(iter(PROFILES)))
        if saved_profile == 'OpenVINO · reference precision':
            saved_profile = 'CPU + GPU + NPU · OpenVINO reference'
        self.profile.setCurrentText(saved_profile)
        for name, description in {
            'CPU + GPU + NPU · OpenVINO reference': 'CPU runs instruction conditioning and audio decoding. GPU runs generator blocks. GPU and NPU share audio encoding.',
            'CPU + GPU + NPU · NPU generator': 'NPU runs trained generator feed-forward layers. CPU runs attention, instruction conditioning, and audio decoding. GPU and NPU share audio encoding.',
        }.items():
            self.profile.setItemData(self.profile.findText(name), description, Qt.ItemDataRole.ToolTipRole)
        self.quality = QComboBox()
        self.quality.addItems(['Compact (Q8)', 'Higher precision (F16)'])
        self.profile.currentTextChanged.connect(self.update_quality)
        self.resume = QCheckBox('Reuse completed chunks')
        self.resume.setChecked(True)
        form.addRow('Task', self.preset)
        form.addRow('Instruction', self.instruction)
        form.addRow('Processing device', self.profile)
        form.addRow('Vulkan precision', self.quality)
        form.addRow('', self.resume)
        self.update_quality()
        layout.addWidget(editing)

        self.status = QLabel('Choose a recording to begin.')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.bar = QProgressBar()
        self.bar.setValue(0)
        layout.addWidget(self.bar)
        self.timing = QLabel()
        layout.addWidget(self.timing)
        actions = QHBoxLayout()
        self.open_output = QPushButton('Open Output')
        self.open_output.setEnabled(False)
        self.open_output.clicked.connect(self.play_output)
        self.cancel = QPushButton('Cancel')
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(self.cancel_job)
        self.start = QPushButton('Process Audio')
        self.start.setDefault(True)
        self.start.clicked.connect(self.start_job)
        actions.addWidget(self.open_output)
        actions.addStretch()
        actions.addWidget(self.cancel)
        actions.addWidget(self.start)
        layout.addLayout(actions)
        self.forms = (files, editing)
        self.unwanted = UnwantedTab(self.pipeline)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.unwanted)
        self.tabs.addTab(scroll, 'Unwanted Sounds')
        self.unwanted.inspected.connect(self.audio_inspected)
        self.fillers = FillerTab(self.pipeline)
        filler_scroll = QScrollArea()
        filler_scroll.setWidgetResizable(True)
        filler_scroll.setWidget(self.fillers)
        self.tabs.addTab(filler_scroll, 'Filler Words')
        self.pauses = PauseTab(self.pipeline)
        pause_scroll = QScrollArea()
        pause_scroll.setWidgetResizable(True)
        pause_scroll.setWidget(self.pauses)
        self.tabs.addTab(pause_scroll, 'Pauses')
        self.editing = EditingTab(self.pipeline, self)
        editing_scroll = QScrollArea()
        editing_scroll.setWidgetResizable(True)
        editing_scroll.setWidget(self.editing)
        self.tabs.addTab(editing_scroll, 'Audio Editing')
        self.leveling = LevelingTab(self.pipeline)
        leveling_scroll = QScrollArea()
        leveling_scroll.setWidgetResizable(True)
        leveling_scroll.setWidget(self.leveling)
        self.tabs.addTab(leveling_scroll, 'Voice Leveling')
        self.export = ExportTab(self.pipeline, self)
        export_scroll = QScrollArea(); export_scroll.setWidgetResizable(True); export_scroll.setWidget(self.export)
        self.tabs.addTab(export_scroll, 'Export')
        self.pipeline_controls = PipelineControls(self)
        outer.addWidget(self.pipeline_controls)
        self.unwanted.invalidated.connect(self.pauses.invalidate)
        self.unwanted.inspected.connect(lambda audio, kind: self.pauses.load(audio['path']) if kind != 'original' else None)

        self.unwanted.invalidated.connect(self.fillers.invalidate)
        self.unwanted.inspected.connect(lambda audio, kind: self.fillers.load(audio['path']) if kind != 'original' else None)
        original = self.pipeline.data['original']
        if original:
            self.source.setText(original['path'])
            self.audio_inspected(original, 'original')
        if self.pipeline.active:
            self.output_path = Path(self.pipeline.active['path'])
            self.open_output.setEnabled(self.output_path.is_file())
        self.source.textChanged.connect(self.upstream_changed)
        saved = self.pipeline.data.get('noise_settings', {})
        if saved:
            self.preset.setCurrentText(saved.get('preset', self.preset.currentText()))
            self.instruction.setPlainText(saved.get('instruction', self.instruction.toPlainText()))
            self.quality.setCurrentIndex(saved.get('quality', 0))
            self.resume.setChecked(saved.get('resume', True))

    def upstream_changed(self):
        self.unwanted.invalidate()
        self.pipeline.data['original'] = None
        self.pipeline.save()
        self.input_metadata.setText('Input changed · awaiting inspection')

    def audio_inspected(self, audio, kind):
        if kind == 'original':
            self.input_metadata.setText(f"{audio['path']} · {audio['duration']:.2f} s · {audio['sample_rate']} Hz · {audio['channels']} channel(s) · Ready")

    def file_row(self, field, select):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        button = QPushButton('Browse…')
        button.clicked.connect(select)
        layout.addWidget(field, 1)
        layout.addWidget(button)
        return row

    def fill_instruction(self, preset):
        instruction = PRESETS[preset]
        if instruction:
            instruction += ' Preserve the original voice, spoken words, pronunciation, timing, and delivery.'
        self.instruction.setPlainText(instruction)

    def suffix(self):
        return '.' + self.format.currentText().lower()

    def choose_input(self):
        name, _ = QFileDialog.getOpenFileName(self, 'Open Audio', self.settings.value('folder', str(Path.home())), AUDIO_FILTER)
        if name:
            self.source.setText(name)
            self.settings.setValue('folder', str(Path(name).parent))
            self.inspect_input()

    def inspect_input(self):
        source = Path(self.source.text().strip()).expanduser()
        if source.is_file():
            self.unwanted.load(str(source), 'original')

    def intermediate_output(self, source, instruction):
        # Reuse unfinished work for the same input/settings, including after restart.
        stat = source.stat()
        signature = hashlib.sha256(json.dumps([
            str(source.resolve()), stat.st_size, stat.st_mtime_ns,
            instruction, self.profile.currentText(), self.quality.currentIndex(), self.suffix(),
        ]).encode()).hexdigest()
        directory = self.pipeline.path.parent / 'intermediates'
        previous = self.pipeline.data.get('noise_job', {})
        candidate = Path(previous.get('output', ''))
        if (self.resume.isChecked() and previous.get('signature') == signature
                and candidate.parent.resolve() == directory.resolve()
                and candidate.suffix == self.suffix() and not candidate.exists()):
            output = candidate
        else:
            output = directory / (source.stem + '-' + uuid.uuid4().hex + self.suffix())
        self.pipeline.data['noise_job'] = {'signature': signature, 'output': str(output)}
        return output.absolute()

    def update_quality(self):
        self.quality.setEnabled('vulkan' in PROFILES[self.profile.currentText()])

    def start_job(self):
        source = Path(self.source.text().strip()).expanduser()
        instruction = self.instruction.toPlainText().strip()
        if not source.is_file() or not instruction:
            QMessageBox.warning(self, 'Missing information', 'Choose an input file and an editing instruction.')
            return
        output = self.intermediate_output(source, instruction)
        original = self.pipeline.data.get('original')
        protected = [source] + [Path(a['path']) for a in self.pipeline.data['originals']] + ([Path(original['path'])] if original else [])
        if any(output.resolve() == p.resolve() or (output.exists() and p.exists() and output.samefile(p)) for p in protected) or output.is_dir():
            QMessageBox.warning(self, 'Invalid output', 'Choose an output filename different from the input.')
            return

        if self.unwanted.busy() or self.fillers.busy() or self.pauses.busy():
            QMessageBox.warning(self, 'Analysis active', 'Wait for input inspection or cancel detection before starting AuK.')
            return
        output.parent.mkdir(parents=True, exist_ok=True)
        self.unwanted.invalidate()
        self.pipeline.data['stages']['noise'] = {'status': 'processing', 'input_path': str(source)}
        self.pipeline.data['noise_settings'] = dict(preset=self.preset.currentText(), instruction=instruction,
            quality=self.quality.currentIndex(), resume=self.resume.isChecked())
        self.pipeline.save()
        profile = self.profile.currentText()
        self.settings.setValue('profile', profile)
        self.settings.setValue('format', self.format.currentText())
        arguments = ['edit', '--input', str(source.absolute()), '--output', str(output), '--instruction', instruction, *PROFILES[profile]]
        if self.quality.isEnabled():
            arguments += ['--quality', 'compact' if self.quality.currentIndex() == 0 else 'balanced']
        if self.resume.isChecked():
            arguments.append('--resume')
        self.output_path = output
        self.pending = b''
        self.error_text = ''
        self.set_running(True)
        self.started_at = monotonic()
        self.eta_deadline = None
        self.cancelling = False
        self.generator_step = 0
        self.bar.setFormat('%p% of audio processed')
        self.update_timing()
        self.timer.start()
        self.status.setText('Starting AuK and loading models…')
        self.bar.setRange(0, 0)
        self.process.start(str(ROOT / 'auk-local'), arguments)

    def set_running(self, running):
        for section in self.forms:
            section.setEnabled(not running)
        self.start.setEnabled(not running)
        self.cancel.setEnabled(running)
        self.open_output.setEnabled(False)

    @staticmethod
    def duration(seconds):
        minutes, seconds = divmod(int(max(0, seconds)), 60)
        return f'{minutes}m {seconds:02d}s' if minutes else f'{seconds}s'

    def update_timing(self):
        if self.started_at is None:
            return
        now = monotonic()
        message = f'Elapsed {self.duration(now - self.started_at)}'
        if self.eta_deadline is not None and not self.cancelling:
            remaining = self.eta_deadline - now
            if remaining > 0:
                message += f'  ·  About {self.duration(remaining)} left'
        self.timing.setText(message)

    def show_stage_log(self, message):
        if self.cancelling:
            return
        if message.startswith('Waiting for'):
            self.status.setText('Waiting for the current AuK hardware job to finish…')
        elif message.endswith('Starting vae_encode'):
            self.generator_step = 0
            self.status.setText('Encoding audio…')
        elif message.endswith('Starting qwen_conditioning'):
            self.status.setText('Reading the instruction and audio context…')
        elif message.endswith('Starting generator_step'):
            self.generator_step += 1
            self.status.setText(f'Editing audio · generation step {self.generator_step} of 4…')
        elif message.endswith('Starting vae_decode'):
            self.status.setText('Decoding edited audio…')

    def read_result(self):
        self.process.readAllStandardOutput()

    def read_progress(self):
        self.pending += bytes(self.process.readAllStandardError())
        lines = self.pending.split(b'\n')
        self.pending = lines.pop()
        for line in lines:
            message = line.decode(errors='replace').strip()
            try:
                event = json.loads(message)
            except ValueError:
                self.show_stage_log(message)
                if message:
                    self.error_text = (self.error_text + '\n' + message)[-3500:]
                continue
            if not isinstance(event, dict):
                continue
            if event.get('error'):
                self.error_text = str(event['error'])
            elif self.cancelling:
                continue
            elif event.get('event') == 'recovery_checked':
                total = event['total']
                reused = event['reused_chunks']
                self.status.setText(f'Reusing {reused} of {total} chunks…' if reused else f'Loading models for {total} audio chunks…')
                if reused == total:
                    self.status.setText('Saving audio from completed chunks…')
            elif event.get('event') == 'reference_prepared':
                chunk, total = event['chunk'], event['total']
                self.bar.setRange(0, total)
                self.bar.setValue(chunk)
                self.bar.setFormat('Preparing audio · %v of %m')
                if chunk == total:
                    self.bar.setRange(0, 0)
                    self.status.setText('Loading the Vulkan models and editing the first pending chunk…')
                else:
                    self.status.setText(f'Preparing audio chunk {chunk} of {total}…')
            elif 'completed' in event and 'total' in event:
                completed, total = event['completed'], event['total']
                self.bar.setRange(0, 100)
                self.bar.setValue(min(99, completed * 100 // total))
                self.bar.setFormat('%p% of audio processed')
                if completed == total:
                    self.eta_deadline = None
                    self.status.setText('Saving edited audio…')
                else:
                    eta = event.get('estimated_remaining_seconds')
                    self.eta_deadline = monotonic() + eta if eta else None
                    self.status.setText(f'Processed {completed} of {total} chunks')
                self.update_timing()

    def cancel_job(self):
        pid = self.process.processId()
        if pid:
            try:
                os.kill(pid, signal.SIGINT)
            except ProcessLookupError:
                return
            self.cancelling = True
            self.cancel.setEnabled(False)
            self.status.setText('Cancelling… Completed chunks will be kept.')

    def process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.pipeline.data['stages']['noise'] = {'status': 'failed'}
            self.pipeline.save()
            self.timer.stop()
            self.set_running(False)
            self.bar.setRange(0, 100)
            self.status.setText(f'Could not start AuK. {self.process.errorString()}')

    def finished(self, code, _exit_status):
        self.read_progress()
        self.read_result()
        self.eta_deadline = None
        self.update_timing()
        self.timer.stop()
        self.set_running(False)
        self.bar.setRange(0, 100)
        self.bar.setFormat('%p%')
        self.pipeline.data['stages']['noise'] = {'status': 'cancelled' if self.cancelling else 'failed'}
        self.pipeline.save()
        if code in (130, -signal.SIGINT):
            self.bar.setValue(0)
            self.status.setText('Cancelled. Process the same file and settings to resume.')
            return
        if code == 0 and self.output_path.is_file():
            self.bar.setValue(100)
            self.status.setText('Noise removal complete. Loading audio into Unwanted Sounds…')
            self.open_output.setEnabled(True)
            self.unwanted.load(str(self.output_path))
        else:
            self.bar.setValue(0)
            self.status.setText('Processing failed.')
            box = QMessageBox(QMessageBox.Icon.Critical, 'AuK processing failed',
                              'The recording could not be processed.', parent=self)
            box.setDetailedText(self.error_text.strip() or f'AuK exited with status {code}.')
            box.exec()

    def play_output(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output_path)))

    def closeEvent(self, event):
        if self.pipeline_controls.job:
            self.pipeline_controls.process.terminate();self.pipeline_controls.process.waitForFinished(10000)
        if self.export.job:
            self.export.cancel();self.export.worker.waitForFinished(10000)
        self.export.player.stop()
        if self.process.state() != QProcess.ProcessState.NotRunning:
            event.ignore()
            self.status.setText('Cancel the active job before closing the window.')
        else:
            if self.unwanted.busy():
                self.unwanted.cancel()
                self.unwanted.worker.waitForFinished(3000)
            self.unwanted.save_settings()
            self.unwanted.stop()
            if self.fillers.busy():
                self.fillers.cancel()
                self.fillers.worker.waitForFinished(3000)
            self.fillers.save_settings()
            self.fillers.stop()
            if self.pauses.busy():
                self.pauses.cancel()
                self.pauses.worker.waitForFinished(3000)
            self.pauses.stop()
            if self.editing.job:
                self.editing.cancel()
                if not self.editing.worker.waitForFinished(5000):
                    event.ignore()
                    return
            if self.leveling.job:
                self.leveling.cancel()
                if not self.leveling.worker.waitForFinished(5000):
                    event.ignore()
                    return
            self.leveling.player.stop()
            self.editing.player.stop()
            self.project_lease.close()
            event.accept()


def main():
    app = QApplication(sys.argv)
    app.setDesktopFileName('auk-local')
    window = Window()
    window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
