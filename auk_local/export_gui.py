"""Seventh tab and global orchestration controls; CPU work stays in subprocesses."""
import json
from pathlib import Path
import sys
import uuid
from PySide6.QtCore import QProcess,QTimer,QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtMultimedia import QMediaPlayer,QAudioOutput
from PySide6.QtWidgets import QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QComboBox,QLineEdit,QPushButton,QCheckBox,QPlainTextEdit,QFileDialog,QInputDialog,QMessageBox,QProgressBar,QGroupBox,QSizePolicy
from .exporting import ExportSettings,Presets,capabilities,BUILTINS,warnings_for,summary,estimate_size
from .pipeline import atomic_json
ROOT=Path(__file__).resolve().parents[1]

def button(text,fn,row):
    b=QPushButton(text);b.clicked.connect(fn);row.addWidget(b);return b

class ExportTab(QWidget):
    def __init__(self,pipeline,window=None):
        super().__init__();self.window=window;self.pipeline=pipeline;self.job=None;self.available=capabilities();self.presets=Presets(pipeline);self.source=None;self.last=None
        self.player=QMediaPlayer(self);self.audio=QAudioOutput(self);self.player.setAudioOutput(self.audio)
        layout=QVBoxLayout(self);form=QFormLayout();layout.addLayout(form)
        self.source_kind=QComboBox();self.source_kind.addItems(['leveled','edited','denoised','original']);self.source_kind.setCurrentText(pipeline.data.get('export_source','leveled'));form.addRow('Source artifact (explicit selection)',self.source_kind)
        self.info=QLabel();self.info.setWordWrap(True);form.addRow(self.info)
        self.preset=QComboBox();self.preset.addItems(self.presets.values);self.preset.setCurrentText(pipeline.data.get('export_preset','Master Recording'));form.addRow('Export preset',self.preset)
        row=QHBoxLayout();layout.addLayout(row)
        for text,fn in [('Save / Edit',self.save_preset),('Rename',self.rename_preset),('Duplicate',self.duplicate),('Delete custom',self.delete),('Import',self.import_presets),('Export presets',self.export_presets),('Restore defaults',self.restore)]:button(text,fn,row)
        self.options={};self.labels={}
        for key,value in self.presets.values[self.preset.currentText()].items():
            if key=='metadata':continue
            if key in ('format','codec','mode','corrective_peak'):
                w=QComboBox();w.addItems({'format':list(self.available),'codec':sum(self.available.values(),[]),'mode':['cbr','vbr'],'corrective_peak':['False','True']}[key]);w.setCurrentText(str(value))
                w.currentTextChanged.connect(self.options_changed)
            else:w=QLineEdit(str(value));w.editingFinished.connect(self.options_changed)
            label=QLabel(key.replace('_',' ').title()+(' (0 = preserve)' if key in ('sample_rate','channels') else ''));self.options[key]=w;self.labels[key]=label;form.addRow(label,w)
        self.destination=QLineEdit(pipeline.data.get('export_destination',str(Path.home()/'Music')));form.addRow('Output folder',self.destination);button('Choose output folder',self.choose_folder,row)
        self.filename=QLineEdit(pipeline.data.get('export_filename','recording'));form.addRow('Bundle / filename',self.filename)
        self.estimate=QLabel('Estimated size: unavailable');form.addRow(self.estimate)
        self.metadata={}
        metadata=QGroupBox('Optional metadata (saved with project)');mf=QFormLayout(metadata);layout.addWidget(metadata)
        for key in ('title','artist','album','track','date','genre','description','copyright'):
            w=QLineEdit(pipeline.data.get('export_metadata',{}).get(key,''));self.metadata[key]=w;mf.addRow(key,w)
        self.subtitle_words=QLineEdit(str(pipeline.data.get('subtitle_settings',{}).get('max_words',10)));form.addRow('Subtitle maximum words',self.subtitle_words)
        self.subtitle_seconds=QLineEdit(str(pipeline.data.get('subtitle_settings',{}).get('max_seconds',5)));form.addRow('Subtitle maximum seconds',self.subtitle_seconds)
        self.companions={};group=QGroupBox('Portable bundle companions');r=QHBoxLayout(group);layout.addWidget(group)
        for item in ('txt','md','timestamped.txt','words.json','srt','vtt','timeline.json','edits.json','original.json','original.txt','original.md','original.srt','original.vtt','original.words.json','leveling.json','measurements.json','report.md'):
            w=QCheckBox(item);self.companions[item]=w;r.addWidget(w)
        self.standalone=QCheckBox('Standalone audio file (one format, no companions)');layout.addWidget(self.standalone)
        self.formats={};r=QHBoxLayout();layout.addLayout(r)
        for fmt in self.available:
            w=QCheckBox('Also '+fmt);self.formats[fmt]=w;r.addWidget(w)
        self.confirm_quality=QCheckBox('Explicitly accept reported quality warnings on this export');layout.addWidget(self.confirm_quality)
        self.status=QLabel('Ready');self.status.setWordWrap(True);layout.addWidget(self.status);self.progress=QProgressBar();layout.addWidget(self.progress)
        r=QHBoxLayout();layout.addLayout(r)
        button('Export Audio',self.launch,r);button('Cancel Export',self.cancel,r);button('Validate Export',self.validate,r);button('Open Output Folder',self.open_folder,r);button('Play Exported Audio',self.play,r);button('Export Again',self.launch,r)
        self.report=QPlainTextEdit();self.report.setReadOnly(True);self.report.setMaximumHeight(240);layout.addWidget(self.report)
        self.history=QGroupBox('Processing history and summary');self.history.setCheckable(True);self.history.setChecked(False);hl=QVBoxLayout(self.history);self.details=QPlainTextEdit();self.details.setReadOnly(True);hl.addWidget(self.details);self.details.hide();self.history.toggled.connect(self.details.setVisible);layout.addWidget(self.history)
        self.worker=QProcess(self);self.worker.finished.connect(self.finished);self.worker.errorOccurred.connect(lambda _:self.status.setText(self.worker.errorString()))
        self.preset.currentTextChanged.connect(self.apply_preset);self.source_kind.currentTextChanged.connect(self.refresh)
        self.timer=QTimer(self);self.timer.timeout.connect(self.refresh);self.timer.start(1000);self.refresh()
        # Preserve editable fields immediately, including partially typed numeric values.
        self.project_fields = {**{'option.'+k: w for k, w in self.options.items()},
                               **{'metadata.'+k: w for k, w in self.metadata.items()},
                               **{'companion.'+k: w for k, w in self.companions.items()},
                               **{'format.'+k: w for k, w in self.formats.items()},
                               'destination': self.destination, 'filename': self.filename,
                               'subtitle_words': self.subtitle_words, 'subtitle_seconds': self.subtitle_seconds,
                               'standalone': self.standalone, 'source': self.source_kind}
        stored = pipeline.data.get('export_ui', {})
        for key, widget in self.project_fields.items():
            if key in stored:
                widget.blockSignals(True)
                if isinstance(widget, QCheckBox): widget.setChecked(stored[key])
                elif isinstance(widget, QComboBox): widget.setCurrentText(stored[key])
                else: widget.setText(stored[key])
                widget.blockSignals(False)
        self.options_changed()
        for widget in self.project_fields.values():
            signal = widget.toggled if isinstance(widget, QCheckBox) else widget.currentTextChanged if isinstance(widget, QComboBox) else widget.textChanged
            signal.connect(self.persist_project_fields)
        self.refresh()

    def persist_project_fields(self, *_):
        self.pipeline.data['export_ui'] = {
            key: widget.isChecked() if isinstance(widget, QCheckBox) else widget.currentText() if isinstance(widget, QComboBox) else widget.text()
            for key, widget in self.project_fields.items()}
        self.pipeline.save()

    def values(self):
        result={}
        defaults=ExportSettings()
        for k,w in self.options.items():
            value=w.currentText() if isinstance(w,QComboBox) else w.text()
            typ=type(getattr(defaults,k));result[k]=value=='True' if typ is bool else typ(value)
        result['metadata']={k:w.text() for k,w in self.metadata.items() if w.text()};return result
    def options_changed(self,*_):
        fmt=self.options['format'].currentText()
        codec=self.options['codec']
        current=codec.currentText();codec.blockSignals(True);codec.clear();codec.addItems(self.available[fmt]);codec.setCurrentText(current if current in self.available[fmt] else self.available[fmt][0]);codec.blockSignals(False)
        mode=self.options['mode'];old_mode=mode.currentText();mode.blockSignals(True);mode.clear();mode.addItems(['vbr'] if fmt=='ogg' else ['cbr'] if fmt=='m4a' else ['cbr','vbr']);mode.setCurrentText(old_mode if old_mode in [mode.itemText(i) for i in range(mode.count())] else mode.itemText(0));mode.blockSignals(False)
        for k in self.options:
            visible=k not in ('bit_depth','bitrate','quality','compression','mode','artwork') or k=='bit_depth' and fmt in ('wav','flac') or k=='bitrate' and fmt not in ('wav','flac') or k in ('quality','mode') and fmt in ('mp3','ogg','opus') or k=='compression' and fmt in ('flac','opus') or k=='artwork' and fmt in ('mp3','flac','m4a')
            self.options[k].setVisible(visible);self.labels[k].setVisible(visible)
    def apply_preset(self,name):
        for k,v in self.presets.values[name].items():
            if k in self.options:
                w=self.options[k];w.blockSignals(True);w.setCurrentText(str(v)) if isinstance(w,QComboBox) else w.setText(str(v));w.blockSignals(False)
        self.pipeline.data['export_preset']=name;self.pipeline.save();self.options_changed()
        if hasattr(self, 'project_fields'): self.persist_project_fields()
    def save_preset(self):
        try:self.presets.save(self.preset.currentText(),self.values())
        except Exception as exc:self.status.setText(str(exc))
    def duplicate(self):
        name,ok=QInputDialog.getText(self,'Duplicate preset','New name')
        if ok:
            try:self.presets.save(name,self.values());self.reload(name)
            except Exception as exc:self.status.setText(str(exc))
    def rename_preset(self):
        name,ok=QInputDialog.getText(self,'Rename preset','New name')
        if ok:
            try:self.presets.save(name,self.values(),self.preset.currentText());self.reload(name)
            except Exception as exc:self.status.setText(str(exc))
    def reload(self,name='Master Recording'):
        self.preset.blockSignals(True);self.preset.clear();self.preset.addItems(self.presets.values);self.preset.setCurrentText(name);self.preset.blockSignals(False);self.apply_preset(self.preset.currentText())
    def delete(self):
        try:self.presets.delete(self.preset.currentText());self.reload()
        except Exception as exc:self.status.setText(str(exc))
    def restore(self):self.presets.restore();self.reload()
    def import_presets(self):
        path,_=QFileDialog.getOpenFileName(self,'Import presets','','JSON (*.json)')
        if path:
            try:self.presets.import_file(path);self.reload()
            except Exception as exc:self.status.setText(str(exc))
    def export_presets(self):
        path,_=QFileDialog.getSaveFileName(self,'Export presets','','JSON (*.json)')
        if path:self.presets.export_file(path)
    def choose_folder(self):
        path=QFileDialog.getExistingDirectory(self,'Output directory',self.destination.text())
        if path:self.destination.setText(path)
    def refresh(self,*_):
        # Hash/decoded validation runs in worker; GUI only displays persisted validity.
        kind=self.source_kind.currentText();p=self.pipeline
        self.source={'leveled':p.export_input,'edited':p.leveling_input,'denoised':p.active,'original':p.data.get('original')}.get(kind)
        if self.source:
            s=self.source;m=s.get('output_measurements',{});self.info.setText(f"{kind}: {s['path']}\n{s['duration']:.3f} s · {s['sample_rate']} Hz · {s['channels']} channels · {s.get('pcm_format','sample format not measured')}\nLoudness: {m.get('integrated_lufs','Not measured')} LUFS · true peak: {m.get('true_peak_db','Not measured')} dBTP · speech variation: {m.get('speech_variation_db','Not measured')} dB\nRegistered current; integrity will be checked before export. Stages incorporated: {'Noise / reviewed edits / leveling' if kind=='leveled' else kind}")
            try:
                size=estimate_size(s,ExportSettings(**self.values()));self.estimate.setText('Estimated size: '+(f'{size/1e6:.1f} MB (VBR estimates approximate)' if size else 'variable lossless compression'))
            except ValueError:pass
        else:self.info.setText(kind+' unavailable or stale. Select an earlier source explicitly if desired.')
        if self.job:self.status.setText(f'{self.job} running · elapsed {self.elapsed.elapsed()/1000:.1f} s')
    def launch(self):
        if self.job:return
        if self.window and (self.window.process.state()!=QProcess.ProcessState.NotRunning or any(t.busy() for t in (self.window.unwanted,self.window.fillers,self.window.pauses)) or self.window.editing.job or self.window.leveling.job or self.window.pipeline_controls.job):
            self.status.setText('Finish or cancel the current operation first');return
        try:
            if not self.source:raise ValueError('Selected artifact unavailable or stale')
            settings=ExportSettings(**self.values()).validate(self.available);warnings=warnings_for(self.pipeline,{**self.source,'export_stage':self.source_kind.currentText()},settings)
            confirm=self.confirm_quality.isChecked()
            if warnings:
                confirm=QMessageBox.question(self,'Export quality warnings','\n'.join(warnings)+'\nExport with these warnings?')==QMessageBox.StandardButton.Yes
                if not confirm:return
            collision='cancel'
            target=Path(self.destination.text())/(self.filename.text()+('.'+settings.format if self.standalone.isChecked() else ''))
            if target.exists():
                dialog=QMessageBox(self);dialog.setWindowTitle('Output already exists');dialog.setText('Choose how to handle the existing output. Overwrite retains the previous output with a .previous suffix.')
                rename=dialog.addButton('Rename',QMessageBox.ButtonRole.AcceptRole);overwrite=dialog.addButton('Overwrite',QMessageBox.ButtonRole.DestructiveRole);dialog.addButton(QMessageBox.StandardButton.Cancel);dialog.exec()
                if dialog.clickedButton()==rename:collision='rename'
                elif dialog.clickedButton()==overwrite:collision='overwrite'
                else:return
            settings_list=[self.values()]
            for fmt,w in self.formats.items():
                if w.isChecked() and fmt!=settings.format:
                    extra=dict(self.values(),format=fmt,codec=self.available[fmt][0]);extra['mode']='vbr' if fmt=='ogg' else 'cbr' if fmt=='m4a' else extra['mode'];settings_list.append(extra)
            subtitle_settings=dict(max_words=int(self.subtitle_words.text()),max_seconds=float(self.subtitle_seconds.text()))
            if not 1<=subtitle_settings['max_words']<=100 or not .1<=subtitle_settings['max_seconds']<=30:raise ValueError('Invalid subtitle segmentation')
            self.pipeline.data['subtitle_settings']=subtitle_settings
            self.pipeline.data.update(export_settings=self.values(),export_metadata=self.values()['metadata'],export_source=self.source_kind.currentText(),export_destination=self.destination.text(),export_filename=self.filename.text());self.pipeline.save()
            work=self.pipeline.path.parent/'export-jobs';work.mkdir(exist_ok=True);ident=str(uuid.uuid4());request=work/(ident+'.request.json');self.result=work/(ident+'.result.json')
            atomic_json(request,dict(destination=self.destination.text(),name=self.filename.text(),source=self.source_kind.currentText(),standalone=self.standalone.isChecked(),settings=settings_list,companions=[k for k,w in self.companions.items() if w.isChecked()],confirm=confirm,collision=collision))
            self.start_worker('export',['export','--request',str(request)])
        except Exception as exc:self.status.setText(str(exc))
    def start_worker(self,job,args):
        from PySide6.QtCore import QElapsedTimer
        self.pipeline.save();self.job=job;
        if self.window:
            for i in range(6):self.window.tabs.setTabEnabled(i,False)
            self.window.pipeline_controls.setEnabled(False)
        self.elapsed=QElapsedTimer();self.elapsed.start();self.progress.setRange(0,0)
        self.worker.setWorkingDirectory(str(ROOT));self.worker.start(str(ROOT/'.venv/bin/python'),['-m','auk_local.cleanup_cli',*args,'--project',str(self.pipeline.path),'--output',str(self.result)])
    def finished(self,code,status):
        if self.window:
            for i in range(6):self.window.tabs.setTabEnabled(i,True)
            self.window.pipeline_controls.setEnabled(True)
        self.job=None;self.progress.setRange(0,100);self.progress.setValue(100 if code==0 else 0)
        if self.result.exists():
            result=json.loads(self.result.read_text());self.report.setPlainText(json.dumps(result,indent=2));self.last=result.get('directory',result.get('path',self.last));self.status.setText('Completed' if code==0 else result.get('error',result.get('status','Failed')))
            if code==0:
                self.pipeline.data.update(json.loads(self.pipeline.path.read_text()));self.details.setPlainText(json.dumps(summary(self.pipeline),indent=2))
        else:self.status.setText(bytes(self.worker.readAllStandardOutput()).decode()[-3000:]+bytes(self.worker.readAllStandardError()).decode()[-3000:])
    def cancel(self):
        if self.job:self.worker.terminate()
    def validate(self):
        if self.job or not self.last:return
        path=Path(self.last) if Path(self.last).is_file() else next((p for p in Path(self.last).iterdir() if p.suffix[1:] in self.available),None)
        if path:
            self.result=self.pipeline.path.parent/('validation-'+str(uuid.uuid4())+'.json');self.start_worker('validate',['validate','--file',str(path),'--source',self.source_kind.currentText()])
    def open_folder(self):QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(self.last).parent) if self.last and Path(self.last).is_file() else self.last or self.destination.text()))
    def play(self):
        if self.last:
            path=Path(self.last) if Path(self.last).is_file() else next((p for p in Path(self.last).iterdir() if p.suffix[1:] in self.available),None)
            if path:self.player.setSource(QUrl.fromLocalFile(str(path)));self.player.play()

class PipelineControls(QWidget):
    def __init__(self,window):
        super().__init__();self.window=window;self.p=window.pipeline;self.job=False;self.process=QProcess(self);self.process.finished.connect(self.finished)
        layout=QVBoxLayout(self)
        layout.addWidget(QLabel('Pipeline'))
        row=QVBoxLayout();layout.addLayout(row)
        self.mode=QComboBox();self.mode.addItems(['manual','assisted','automatic']);self.mode.setCurrentText(self.p.data.get('automation_config',{}).get('mode','manual'));row.addWidget(self.mode)
        button('Run Pipeline',lambda:self.run(False),row);button('Pause After Current Stage',self.pause,row);button('Resume Pipeline',lambda:self.run(True),row);button('Cancel Pipeline',self.process.terminate,row);button('Restart Failed Stage',lambda:self.run(True),row)
        layout.addWidget(QLabel('Settings'))
        self.settings=QPlainTextEdit()
        from .automation import DEFAULTS
        self.settings.setPlainText(self.p.data.get('automation_settings_text', json.dumps(self.p.data.get('automation_config',DEFAULTS),indent=2)));layout.addWidget(self.settings,1)
        self.mode.setCurrentText(self.p.data.get('automation_mode', self.mode.currentText()))
        self.mode.currentTextChanged.connect(self.persist)
        self.settings.textChanged.connect(self.persist)
        self.status=QLabel('Pipeline: '+json.dumps(self.p.data.get('automation',{}).get('stages',{})));self.status.setWordWrap(True);self.status.setSizePolicy(QSizePolicy.Policy.Ignored,QSizePolicy.Policy.Preferred);layout.addWidget(self.status)
        self.process.readyReadStandardError.connect(self.progress)
    def persist(self, *_):
        self.p.data['automation_settings_text'] = self.settings.toPlainText()
        self.p.data['automation_mode'] = self.mode.currentText()
        self.p.save()

    def run(self,resume):
        if self.job:return
        if self.window.process.state()!=QProcess.ProcessState.NotRunning or any(t.busy() for t in (self.window.unwanted,self.window.fillers,self.window.pauses)) or self.window.editing.job or self.window.leveling.job or self.window.export.job:
            self.status.setText('Finish or cancel the current operation first');return
        try:
            config=json.loads(self.settings.toPlainText());config['mode']=self.mode.currentText();self.p.data['automation_config']=config;self.p.save();work=self.p.path.parent/'automation-work';work.mkdir(exist_ok=True);atomic_json(work/'config.json',config)
            self.result=work/'result.json';self.job=True;self.window.tabs.setEnabled(False);self.settings.setEnabled(False)
            self.process.setWorkingDirectory(str(ROOT));self.process.start(str(ROOT/'.venv/bin/python'),['-m','auk_local.cleanup_cli','run','--project',str(self.p.path),'--config',str(work/'config.json'),'--output',str(self.result),*(['--resume'] if resume else [])])
        except Exception as exc:self.status.setText(str(exc))
    def progress(self):self.status.setText(bytes(self.process.readAllStandardError()).decode()[-3000:])
    def pause(self):
        path=self.p.path.parent/'automation-work/pause';path.parent.mkdir(exist_ok=True);path.touch()
    def finished(self,code,status):
        self.job=False;self.window.tabs.setEnabled(True);self.settings.setEnabled(True);self.p.data.update(json.loads(self.p.path.read_text()));self.status.setText(json.dumps(self.p.data.get('automation',{}).get('stages',{})))
        self.window.export.refresh()
