"""Qt desktop interface. The inference environment runs in a separate process."""

import json
import os
from pathlib import Path
import signal
import sys

from PySide6.QtCore import QProcess, QSettings, QUrl
from PySide6.QtGui import QDesktopServices, QIcon
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar,
    QPushButton, QVBoxLayout, QWidget,
)

ROOT = Path(__file__).resolve().parents[1]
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
    'OpenVINO · reference precision': ['--device', 'hybrid', '--gpu-backend', 'openvino', '--quality', 'reference'],
    'CPU reference': ['--device', 'cpu', '--gpu-backend', 'openvino', '--quality', 'reference'],
}


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('AuK Audio Editor')
        self.setWindowIcon(QIcon.fromTheme('audio-x-generic'))
        self.resize(680, 555)
        self.settings = QSettings('AuK Local', 'Audio Editor')
        self.process = QProcess(self)
        self.process.readyReadStandardError.connect(self.read_progress)
        self.process.readyReadStandardOutput.connect(self.read_result)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(self.process_error)
        self.pending = b''
        self.error_text = ''
        self.output_path = None
        self.last_suggestion = ''

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        files = QGroupBox('Files')
        file_form = QFormLayout(files)
        self.source = QLineEdit(placeholderText='Choose an audio recording')
        self.destination = QLineEdit(placeholderText='Choose where to save the result')
        self.source.editingFinished.connect(self.suggest_output)
        file_form.addRow('Input audio', self.file_row(self.source, self.choose_input))
        file_form.addRow('Save as', self.file_row(self.destination, self.choose_output))
        self.format = QComboBox()
        self.format.addItems(['WAV', 'FLAC'])
        self.format.setCurrentText(self.settings.value('format', 'WAV'))
        self.format.currentTextChanged.connect(self.change_format)
        file_form.addRow('Output format', self.format)
        layout.addWidget(files)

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
        self.profile.setCurrentText(self.settings.value('profile', next(iter(PROFILES))))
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
            self.suggest_output()

    def suggest_output(self):
        if self.source.text().strip():
            source = Path(self.source.text().strip()).expanduser()
            suggestion = str(source.with_name(source.stem + '-edited' + self.suffix()))
            if self.destination.text() in ('', self.last_suggestion):
                self.destination.setText(suggestion)
            self.last_suggestion = suggestion

    def change_format(self):
        if self.destination.text():
            auto = self.destination.text() == self.last_suggestion
            self.destination.setText(str(Path(self.destination.text()).with_suffix(self.suffix())))
            if auto:
                self.last_suggestion = self.destination.text()

    def choose_output(self):
        name, _ = QFileDialog.getSaveFileName(
            self, 'Save Edited Audio', self.destination.text(),
            f'{self.format.currentText()} (*{self.suffix()})',
            options=QFileDialog.Option.DontConfirmOverwrite,
        )
        if name:
            self.destination.setText(str(Path(name).with_suffix(self.suffix())))

    def update_quality(self):
        self.quality.setEnabled('vulkan' in PROFILES[self.profile.currentText()])

    def start_job(self):
        source = Path(self.source.text().strip()).expanduser()
        output = Path(self.destination.text().strip()).expanduser()
        instruction = self.instruction.toPlainText().strip()
        if not source.is_file() or not instruction or not self.destination.text().strip():
            QMessageBox.warning(self, 'Missing information', 'Choose an input file, an output path, and an editing instruction.')
            return
        output = output.with_suffix(self.suffix()).absolute()
        if output.resolve() == source.resolve() or output.is_dir():
            QMessageBox.warning(self, 'Invalid output', 'Choose an output filename different from the input.')
            return
        if output.exists() and QMessageBox.question(self, 'Replace existing output?', f'Replace {output.name}?') != QMessageBox.StandardButton.Yes:
            return

        self.destination.setText(str(output))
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
        self.status.setText('Starting AuK and loading models…')
        self.bar.setRange(0, 0)
        self.process.start(str(ROOT / 'auk-local'), arguments)

    def set_running(self, running):
        for section in self.forms:
            section.setEnabled(not running)
        self.start.setEnabled(not running)
        self.cancel.setEnabled(running)
        self.open_output.setEnabled(False)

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
                if message.startswith('Waiting for'):
                    self.status.setText('Waiting for the current AuK hardware job to finish…')
                if message:
                    self.error_text = (self.error_text + '\n' + message)[-3500:]
                continue
            if not isinstance(event, dict):
                continue
            if event.get('error'):
                self.error_text = str(event['error'])
            elif event.get('event') == 'reference_prepared':
                self.status.setText(f"Preparing audio chunk {event['chunk']} of {event['total']}…")
            elif 'completed' in event and 'total' in event:
                self.bar.setRange(0, event['total'])
                self.bar.setValue(event['completed'])
                eta = event.get('estimated_remaining_seconds', 0)
                remaining = f' · about {max(1, round(eta / 60))} min left' if eta >= 30 else ''
                self.status.setText(f"Processed {event['completed']} of {event['total']} chunks{remaining}")

    def cancel_job(self):
        pid = self.process.processId()
        if pid:
            try:
                os.kill(pid, signal.SIGINT)
            except ProcessLookupError:
                return
            self.cancel.setEnabled(False)
            self.status.setText('Cancelling… Completed chunks will be kept.')

    def process_error(self, error):
        if error == QProcess.ProcessError.FailedToStart:
            self.set_running(False)
            self.bar.setRange(0, 100)
            self.status.setText(f'Could not start AuK. {self.process.errorString()}')

    def finished(self, code, _exit_status):
        self.read_progress()
        self.read_result()
        self.set_running(False)
        self.bar.setRange(0, 100)
        if code in (130, -signal.SIGINT):
            self.bar.setValue(0)
            self.status.setText('Cancelled. Process the same file and settings to resume.')
            return
        if code == 0 and self.output_path.is_file():
            self.bar.setValue(100)
            self.status.setText(f'Saved {self.output_path.name}')
            self.open_output.setEnabled(True)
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
        if self.process.state() != QProcess.ProcessState.NotRunning:
            event.ignore()
            self.status.setText('Cancel the active job before closing the window.')
        else:
            event.accept()


def main():
    app = QApplication(sys.argv)
    app.setDesktopFileName('auk-local')
    window = Window()
    window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
