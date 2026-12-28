"""Qt desktop interface. The inference environment runs in a separate process."""

import json
import hashlib
import os
from pathlib import Path
import signal
import sys
import uuid
from time import monotonic

from PySide6.QtCore import QProcess, QRectF, QSettings, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QFileDialog, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar,
    QPushButton, QVBoxLayout, QWidget, QTabWidget, QScrollArea, QSplitter,
    QToolButton, QDialog, QDialogButtonBox,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from auk_local.notifications import ring_bell
from auk_local.editing_gui import EditingTab
from auk_local.leveling_gui import LevelingTab
from auk_local.stills_gui import StillsTab
from auk_local.video_gui import VideoTab
from auk_local.export_gui import ExportTab, PipelineControls
from auk_local.pipeline import Pipeline
from auk_local.unwanted_gui import UnwantedTab
from auk_local.filler_gui import FillerTab
from auk_local.pause_gui import PauseTab
from auk_local.window_chrome import FramelessWindow, WindowMenuBar
AUDIO_FILTER = 'Audio (*.wav *.flac *.ogg *.mp3 *.m4a *.M4A *.aiff *.aif);;All files (*)'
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


class Window(FramelessWindow):
    def __init__(self, project_path=None):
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
        # The old global pipeline is deliberately not restored: audio belongs to a project.
        startup_error = ''
        remembered = self.settings.value('last_project', '') if project_path is None else ''
        from auk_local.automation import GUIProjectLease
        try:
            selected = Path(project_path or remembered).expanduser().resolve() if project_path or remembered else None
            if remembered and not selected.is_file():
                raise ValueError(f'Project file is missing: {selected}')
            self.pipeline = Pipeline(selected) if selected is not None else Pipeline(state_dir/'welcome.json', load=False)
            self.project_lease = GUIProjectLease(self.pipeline)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            if project_path is not None:
                raise
            startup_error = f'Could not reopen the last project: {exc}. Use File → Open Project or New Project.'
            selected = None
            self.pipeline = Pipeline(state_dir/'welcome.json', load=False)
            self.project_lease = GUIProjectLease(self.pipeline)
        self.is_project = selected is not None
        if self.is_project:
            self.setWindowTitle(f'Talk Talk · {self.pipeline.path.parent.name}')
        outer = QVBoxLayout(self)
        self.menu_bar = WindowMenuBar(self)
        outer.setMenuBar(self.menu_bar)
        file_menu = self.menu_bar.addMenu('&File')
        project_action = file_menu.addAction('&New Project…')
        project_action.triggered.connect(self.show_project)
        open_action = file_menu.addAction('&Open Project…')
        open_action.setShortcut('Ctrl+O')
        open_action.triggered.connect(self.open_project)
        audio_action = file_menu.addAction('&Import Source Audio…')
        audio_action.setShortcut('Ctrl+Shift+O')
        audio_action.triggered.connect(self.choose_input)
        file_menu.aboutToShow.connect(lambda: [action.setEnabled(not self.project_busy())
                                             for action in (project_action, open_action, audio_action)])
        file_menu.addSeparator()
        export_action = file_menu.addAction('&Export Audio…')
        export_action.triggered.connect(self.show_export)
        export_action.setEnabled(self.is_project)
        file_menu.addSeparator()
        exit_action = file_menu.addAction('E&xit')
        exit_action.setShortcut('Ctrl+Q')
        exit_action.triggered.connect(self.close)
        settings_menu = self.menu_bar.addMenu('&Settings')
        if self.is_project:
            self.menu_bar.title.setToolTip(f'Folder: {self.pipeline.path.parent}')
        else:
            welcome = QLabel('No project open. Choose File → New Project or Open Project to begin.')
            welcome.setWordWrap(True)
            welcome.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            outer.addWidget(welcome)
        self.workspace = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(self.workspace)
        self.tabs = QTabWidget()
        self.workspace.addWidget(self.tabs)
        self.panel_toggle = QToolButton()
        self.panel_toggle.setCheckable(True)
        self.panel_toggle.setAccessibleName('Toggle pipeline panel')
        self.panel_toggle.setToolTip('Show pipeline panel')
        self.panel_toggle.setIconSize(QSize(24, 24))
        svg = '''<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="18" height="18" x="3" y="3" rx="2"/><path d="M15 3v18"/></svg>'''
        svg = svg.replace('currentColor', self.panel_toggle.palette().buttonText().color().name())
        pixmap = QPixmap(QSize(24, 24) * self.devicePixelRatioF())
        pixmap.setDevicePixelRatio(self.devicePixelRatioF())
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        # Render in logical coordinates; the painter applies display scaling.
        QSvgRenderer(svg.encode()).render(painter, QRectF(0, 0, 24, 24))
        painter.end()
        self.panel_toggle.setIcon(QIcon(pixmap))
        self.tabs.setCornerWidget(self.panel_toggle, Qt.Corner.TopRightCorner)
        noise = QWidget()
        self.tabs.addTab(noise, 'Noise Removal')
        layout = QVBoxLayout(noise)
        layout.setContentsMargins(22, 20, 22, 20)
        self.source = QLineEdit(self)
        self.source.hide()
        self.input_metadata = QLabel('No source audio in this project. Choose File → Import Source Audio.'
                                     if self.is_project else 'Create or open a project before importing source audio.')
        self.input_metadata.setWordWrap(True)
        layout.addWidget(self.input_metadata)

        editing = QGroupBox('AuK AI')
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

        self.status = QLabel()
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
        self.forms = (editing,)
        self.unwanted = UnwantedTab(self.pipeline)
        unwanted_settings_action = settings_menu.addAction('&Unwanted Sounds…')
        unwanted_settings_action.triggered.connect(self.unwanted.show_settings)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.unwanted)
        self.tabs.addTab(scroll, 'Unwanted Sounds')
        self.unwanted.inspected.connect(self.audio_inspected)
        self.fillers = FillerTab(self.pipeline)
        filler_settings_action = settings_menu.addAction('&Filter Words…')
        filler_settings_action.triggered.connect(self.fillers.show_settings)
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
        leveling_settings_action = settings_menu.addAction('&Voice Leveling…')
        leveling_settings_action.triggered.connect(self.leveling.show_settings)
        leveling_scroll = QScrollArea()
        leveling_scroll.setWidgetResizable(True)
        leveling_scroll.setWidget(self.leveling)
        self.tabs.addTab(leveling_scroll, 'Voice Leveling')
        self.stills = StillsTab(self.pipeline)
        stills_settings_action = settings_menu.addAction('&Stills…')
        stills_settings_action.triggered.connect(self.stills.show_settings)
        stills_scroll = QScrollArea()
        stills_scroll.setWidgetResizable(True)
        stills_scroll.setWidget(self.stills)
        self.tabs.addTab(stills_scroll, 'Stills')
        self.tabs.currentChanged.connect(lambda _: self.stills.refresh())
        self.video = VideoTab(self.pipeline)
        self.tabs.addTab(self.video, 'Video')
        self.tabs.currentChanged.connect(lambda _: self.video.refresh())
        self.export = ExportTab(self.pipeline, self)
        self.export_dialog = QDialog(self)
        self.export_dialog.setWindowTitle('Export Audio')
        self.export_dialog.resize(1100, 800)
        export_layout = QVBoxLayout(self.export_dialog)
        export_scroll = QScrollArea()
        export_scroll.setWidgetResizable(True)
        export_scroll.setWidget(self.export)
        export_layout.addWidget(export_scroll)
        export_buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        export_buttons.rejected.connect(self.export_dialog.reject)
        export_layout.addWidget(export_buttons)
        self.pipeline_controls = PipelineControls(self)
        self.pipeline_panel = QScrollArea()
        self.pipeline_panel.setWidgetResizable(True)
        self.pipeline_panel.setMinimumWidth(300)
        self.pipeline_panel.setWidget(self.pipeline_controls)
        self.workspace.addWidget(self.pipeline_panel)
        self.workspace.setCollapsible(0, False)
        self.workspace.setCollapsible(1, False)
        self.workspace.setStretchFactor(0, 1)
        self.workspace.setStretchFactor(1, 0)
        self.workspace.setSizes([800, 340])
        self.pipeline_panel.hide()
        self.panel_toggle.toggled.connect(self.toggle_pipeline_panel)
        panel_action = settings_menu.addAction('Show &Pipeline Panel')
        panel_action.setCheckable(True)
        panel_action.toggled.connect(self.panel_toggle.setChecked)
        self.panel_toggle.toggled.connect(panel_action.setChecked)
        self.unwanted.invalidated.connect(self.pauses.invalidate)
        self.unwanted.inspected.connect(lambda audio, kind: self.pauses.load(audio['path']) if kind != 'original' else None)

        self.unwanted.invalidated.connect(self.fillers.invalidate)
        self.unwanted.inspected.connect(lambda audio, kind: self.fillers.load(audio['path']) if kind != 'original' else None)
        self.start.setEnabled(False)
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
            self.profile.setCurrentText(saved.get('profile', self.profile.currentText()))
        if not any(Path('/dev/accel').glob('accel*')):
            self.profile.setCurrentText('CPU reference')
            self.status.setText('No Intel NPU detected. CPU reference is selected for Noise Removal.')
        for control, signal in ((self.preset, 'currentTextChanged'), (self.instruction, 'textChanged'),
                                (self.profile, 'currentTextChanged'), (self.quality, 'currentIndexChanged'),
                                (self.resume, 'toggled')):
            getattr(control, signal).connect(self.save_noise_settings)
        self.tabs.setEnabled(self.is_project)
        self.panel_toggle.setEnabled(self.is_project)
        self.pipeline_controls.setEnabled(self.is_project)
        if startup_error:
            self.status.setText(startup_error)
        if self.is_project:
            self.settings.setValue('last_project', str(self.pipeline.path))
            self.settings.sync()

    def save_noise_settings(self, *_):
        self.pipeline.data['noise_settings'] = dict(
            preset=self.preset.currentText(), instruction=self.instruction.toPlainText(),
            profile=self.profile.currentText(), quality=self.quality.currentIndex(),
            resume=self.resume.isChecked())
        self.pipeline.save()

    def project_busy(self):
        return (self.process.state() != QProcess.ProcessState.NotRunning
                or any(tab.busy() for tab in (self.unwanted, self.fillers, self.pauses))
                or bool(self.editing.job or self.leveling.job or self.stills.job or self.video.job or self.export.job or self.pipeline_controls.job))

    def show_project(self):
        if not self.project_busy():
            ProjectDialog(self).exec()

    def show_export(self):
        self.export.refresh()
        self.export_dialog.exec()

    def open_project(self):
        folder = QFileDialog.getExistingDirectory(self, 'Open Project',
                                                  str(self.pipeline.path.parent))
        if folder:
            self.load_project(Path(folder) / 'pipeline.json')

    def load_project(self, path):
        if self.project_busy():
            QMessageBox.warning(self, 'Project busy', 'Wait for the active operation before changing projects.')
            return None
        path = Path(path).resolve()
        if self.is_project and path == self.pipeline.path:
            return self
        try:
            if not path.is_file():
                raise ValueError('This folder does not contain a Talk Talk project (pipeline.json).')
            replacement = Window(path)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
            QMessageBox.warning(self, 'Cannot open project', str(exc))
            return None
        # Keep the new top-level window alive after the original launcher closes.
        app = QApplication.instance()
        windows = getattr(app, 'project_windows', [])
        windows.append(replacement)
        app.project_windows = windows
        replacement.show()
        self.close()
        return replacement

    def import_project_audio(self, path):
        from auk_local.project import import_source
        if not self.is_project:
            raise ValueError('Create or open a project before importing source audio.')
        if self.project_busy():
            raise ValueError('Wait for the active operation before importing audio.')
        audio = import_source(self.pipeline, path)
        self.source.setText(audio['path'])
        self.pipeline.original(audio)
        self.audio_inspected(audio, 'original')
        self.output_path = None
        self.open_output.setEnabled(False)
        self.status.setText('Source imported. Changes are saved automatically.')

    def toggle_pipeline_panel(self, visible):
        self.pipeline_panel.setVisible(visible)
        self.panel_toggle.setToolTip('Hide pipeline panel' if visible else 'Show pipeline panel')

    def upstream_changed(self):
        self.unwanted.invalidate()
        self.pipeline.data['original'] = None
        self.pipeline.save()
        self.input_metadata.setText('Input changed · awaiting inspection')
        self.start.setEnabled(False)

    def audio_inspected(self, audio, kind):
        if kind == 'original':
            available = Path(audio['path']).is_file()
            state = 'Ready' if available else 'Missing file · restore the project copy or import source audio again'
            self.input_metadata.setText(f"Source audio: {audio['path']}\n{audio['duration']:.2f} s · {audio['sample_rate']} Hz · {audio['channels']} channel(s) · {state}")
            self.start.setEnabled(available)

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

    def choose_input(self):
        if not self.is_project:
            self.show_project()
            return
        name, _ = QFileDialog.getOpenFileName(self, 'Import Source Audio', self.settings.value('folder', str(Path.home())), AUDIO_FILTER)
        if name:
            self.settings.setValue('folder', str(Path(name).parent))
            try:
                self.import_project_audio(name)
            except (OSError, ValueError, RuntimeError) as exc:
                QMessageBox.warning(self, 'Import Source Audio', str(exc))

    def inspect_input(self):
        source = Path(self.source.text().strip()).expanduser()
        if source.is_file():
            self.unwanted.load(str(source), 'original')

    def intermediate_output(self, source, instruction):
        # Reuse unfinished work for the same input/settings, including after restart.
        suffix = '.wav'
        stat = source.stat()
        signature = hashlib.sha256(json.dumps([
            str(source.resolve()), stat.st_size, stat.st_mtime_ns,
            instruction, self.profile.currentText(), self.quality.currentIndex(), suffix,
        ]).encode()).hexdigest()
        directory = self.pipeline.path.parent / 'intermediates'
        previous = self.pipeline.data.get('noise_job', {})
        candidate = Path(previous.get('output', ''))
        if (self.resume.isChecked() and previous.get('signature') == signature
                and candidate.parent.resolve() == directory.resolve()
                and candidate.suffix == suffix and not candidate.exists()):
            output = candidate
        else:
            output = directory / (source.stem + '-' + uuid.uuid4().hex + suffix)
        self.pipeline.data['noise_job'] = {'signature': signature, 'output': str(output)}
        return output.absolute()

    def update_quality(self):
        self.quality.setEnabled('vulkan' in PROFILES[self.profile.currentText()])

    def start_job(self):
        source = Path(self.source.text().strip()).expanduser()
        instruction = self.instruction.toPlainText().strip()
        if not source.is_file() or not instruction:
            QMessageBox.warning(self, 'Missing information', 'Import source audio into the project and enter an editing instruction.')
            return
        if not os.access(ROOT / '.venv/bin/python', os.X_OK):
            message = f'Noise Removal is not installed. Run {ROOT / "scripts/setup_all.sh"} in a terminal, then try again.'
            self.status.setText(message)
            QMessageBox.warning(self, 'Noise Removal setup required', message)
            return
        if 'NPU' in self.profile.currentText() and not any(Path('/dev/accel').glob('accel*')):
            message = 'This profile requires an Intel NPU, which this computer does not have. Select CPU reference.'
            self.status.setText(message)
            QMessageBox.warning(self, 'Processing device unavailable', message)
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
            quality=self.quality.currentIndex(), resume=self.resume.isChecked(), profile=self.profile.currentText())
        self.pipeline.save()
        profile = self.profile.currentText()
        self.settings.setValue('profile', profile)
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
            if not self.cancelling:
                ring_bell()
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
        if self.video.job:
            self.video.cancel_job()
            event.ignore()
            return
        self.video.player.stop()
        if self.stills.job:
            self.stills.cancel_job()
            self.stills.status.setText('Stopping generation. Close again after the active request finishes and saves its result.')
            event.ignore()
            return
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
            for timer in self.findChildren(QTimer):
                timer.stop()
            self.project_lease.close()
            event.accept()


class ProjectDialog(QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.setWindowTitle('New Project')
        self.resize(640, 220)
        layout = QVBoxLayout(self)
        form = QFormLayout()
        layout.addLayout(form)
        self.folder = QLineEdit()
        form.addRow('Project folder', window.file_row(self.folder, self.choose_folder))
        self.source = QLineEdit()
        self.source.setPlaceholderText('Optional — you can import audio after creating the project')
        self.source_row = window.file_row(self.source, self.choose_source)
        self.source_row.setEnabled(False)
        self.folder.textChanged.connect(lambda text: self.source_row.setEnabled(bool(text.strip())))
        form.addRow('Source audio', self.source_row)
        note = QLabel('1. Choose a folder for the new project.\n2. Select source audio (optional).\n3. Create Project. Audio is copied into that folder; all changes save automatically.')
        note.setWordWrap(True)
        layout.addWidget(note)
        row = QHBoxLayout()
        layout.addLayout(row)
        create = QPushButton('Create Project')
        create.setDefault(True)
        create.clicked.connect(lambda: self.apply(bool(self.source.text().strip())))
        row.addWidget(create)
        close = QPushButton('Close')
        close.clicked.connect(self.reject)
        row.addWidget(close)

    def choose_folder(self):
        folder = QFileDialog.getExistingDirectory(self, 'Choose Project Folder', self.folder.text())
        if folder:
            self.folder.setText(folder)

    def choose_source(self):
        source, _ = QFileDialog.getOpenFileName(self, 'Import Source Audio', self.source.text(), AUDIO_FILTER)
        if source:
            self.source.setText(source)

    def apply(self, with_audio):
        from auk_local.project import create_project, import_source
        created = None
        try:
            if not self.folder.text().strip():
                raise ValueError('Choose a project folder first.')
            if with_audio and not Path(self.source.text()).is_file():
                raise ValueError('Choose a source audio file first.')
            folder = Path(self.folder.text().strip()).expanduser().resolve()
            if (folder / 'pipeline.json').exists():
                raise ValueError('This folder already contains a project. Use File → Open Project to load it.')
            path = create_project(folder)
            created = Pipeline(path)
            if with_audio:
                created.original(import_source(created, self.source.text().strip()))
            target = self.window.load_project(path)
            if target is None:
                return
            self.window = target
            self.accept()
        except (OSError, ValueError, RuntimeError) as exc:
            # Leave a failed import retryable without switching away from the current project.
            if created is not None and created.data['original'] is None:
                created.path.unlink(missing_ok=True)
            QMessageBox.warning(self, 'Project', str(exc))


def main():
    app = QApplication(sys.argv)
    app.setDesktopFileName('auk-local')
    window = Window()
    window.show()
    return app.exec()


if __name__ == '__main__':
    sys.exit(main())
