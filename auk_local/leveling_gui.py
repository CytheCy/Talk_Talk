"""Voice Leveling controls, shared waveforms, synchronized A/B and analysis graphs."""
import json
from pathlib import Path
from time import monotonic
import uuid
from PySide6.QtCore import Qt,QProcess,QTimer,QUrl,Signal
from PySide6.QtGui import QColor,QPainter,QDesktopServices
from PySide6.QtMultimedia import QMediaPlayer,QAudioOutput
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QCheckBox,QGroupBox,QFormLayout,QTableWidget,QTableWidgetItem,QProgressBar,QSlider,QFileDialog,QInputDialog,QDialog,QDialogButtonBox,QScrollArea)
from auk_local.notifications import ring_bell
from .unwanted_gui import Waveform,button,spin
from .pipeline import atomic_json
from .leveling import Settings,PRESETS,METHODS,preset_save,regions
from .edit_plan import digest
ROOT=Path(__file__).resolve().parents[1]

class RegionWaveform(Waveform):
    regionSelected=Signal(float,float)
    def mousePressEvent(self,event):
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.selection_start=max(0,min(self.duration,self.offset+event.position().x()/max(1,self.width())*self.span));return
        super().mousePressEvent(event)
    def mouseReleaseEvent(self,event):
        if hasattr(self,'selection_start'):
            end=max(0,min(self.duration,self.offset+event.position().x()/max(1,self.width())*self.span))
            self.regionSelected.emit(*sorted((self.selection_start,end)));del self.selection_start

def plot_points(rows,limit=4000):
    return rows[::max(1,len(rows)//limit)]

class TimelineGraph(QWidget):
    seek=Signal(float)
    def __init__(self,gain=False):
        super().__init__();self.setMinimumHeight(140);self.gain=gain;self.before=[];self.after=[];self.protected=[];self.speech=[];self.target=-19;self.limit=12;self.offset=0;self.span=1;self.cursor=0
    def paintEvent(self,event):
        p=QPainter(self);p.fillRect(self.rect(),QColor('#17212b'));w=self.width();h=self.height()-22
        lo,hi=(-24,24) if self.gain else (-70,0)
        def x(t):return int((t-self.offset)/max(.01,self.span)*w)
        def y(v):return int((hi-max(lo,min(hi,v)))/(hi-lo)*h)
        for a,b in self.protected:p.fillRect(x(a),0,max(1,x(b)-x(a)),h,QColor('#3c3445'))
        for a,b,*_ in self.speech:p.fillRect(x(a),h-6,max(1,x(b)-x(a)),6,QColor('#467452'))
        p.setPen(QColor('#8899aa'));p.drawLine(0,y(0 if self.gain else self.target),w,y(0 if self.gain else self.target))
        if self.gain:
            p.setPen(QColor('#e58f8f'));p.drawLine(0,y(self.limit),w,y(self.limit))
        for rows,color in ((self.before,'#73b5e8'),(self.after,'#efbf60')):
            p.setPen(QColor(color));last=None
            for t,v in rows:
                if v is None:last=None;continue
                point=(x(t),y(v))
                if last:p.drawLine(*last,*point)
                last=point
        p.setPen(QColor('white'));p.drawLine(x(self.cursor),0,x(self.cursor),h)
        p.drawText(5,self.height()-5,'Applied gain dB · above zero: amplification · below: attenuation' if self.gain else 'Momentary LUFS: blue input / gold output · line target · green speech · shaded protected')
    def mousePressEvent(self,event):self.seek.emit(self.offset+event.position().x()/self.width()*self.span)

class LevelingTab(QWidget):
    def __init__(self,pipeline):
        super().__init__();self.pipeline=pipeline;self.job=None;self.output=None;self.analysis=None;self.input_id=None;self.pending_seek=None;self.stop_at=None;self.loading=True
        self.worker=QProcess(self);self.worker.finished.connect(self.finished);self.worker.readyReadStandardOutput.connect(self.read_progress);self.worker.errorOccurred.connect(self.worker_error)
        self.player=QMediaPlayer(self);self.audio=QAudioOutput(self);self.player.setAudioOutput(self.audio);self.player.positionChanged.connect(self.position);self.player.mediaStatusChanged.connect(self.ready)
        layout=QVBoxLayout(self);self.info=QLabel();self.info.setWordWrap(True);layout.addWidget(self.info)
        self.settings_dialog=QDialog(self);self.settings_dialog.setWindowTitle('Voice Leveling');self.settings_dialog.resize(1000,800)
        dialog_layout=QVBoxLayout(self.settings_dialog)
        settings_scroll=QScrollArea();settings_scroll.setWidgetResizable(True)
        settings_widget=QWidget();settings_layout=QVBoxLayout(settings_widget);settings_scroll.setWidget(settings_widget);dialog_layout.addWidget(settings_scroll)
        row=QHBoxLayout();self.preset=QComboBox();self.custom=pipeline.data.setdefault('leveling_presets',{});self.preset.addItems([*PRESETS,*self.custom,'Custom']);row.addWidget(self.preset)
        for label,slot in [('Save Preset',self.save_preset),('Rename',self.rename_preset),('Delete',self.delete_preset),('Import',self.import_preset),('Export',self.export_preset)]:button(row,label,slot)
        settings_layout.addLayout(row);self.options={};saved=Settings(**pipeline.data.get('leveling_settings',{}));self.preset.setCurrentText(saved.preset)
        sections=[('Leveling method',['method'],[]),('Experimental Phrase-Aware Leveling',['target_speech_db','phrase_amplification_db','phrase_attenuation_db','minimum_phrase_seconds','transition_seconds','natural_emphasis'],[]),('Dynamic Voice Normalization',['dynamic','max_gain_db','rms_db'],['leveling_strength','frame_ms','smoothing','threshold_db','headroom_db','coupling']),('Compression',['compression','compressor_db','ratio'],['attack_ms','release_ms','knee_db','makeup_db','detection']),('Loudness Normalization',['loudness','target_lufs','true_peak'],['lra','policy','pcm']),('Speech and non-speech protection',['protect_non_speech','protect_reduced'],['speech_gain_db','noise_gain_db','activity_threshold','boundary_ms','fallback'])]
        descriptions={
            'leveling_strength':('Phrase leveling strength','Zero retains the FFmpeg candidate; one fully attenuates loud phrases toward the attainable quiet-speech reference.'),
            'dynamic':('Enable dynamic voice normalization','Local dynaudnorm gain follows phrases; smoothing retains syllabic expression.'),
            'max_gain_db':('Maximum amplification (dB)','Upper amplification requested from dynaudnorm.'),'rms_db':('Target RMS (dBFS)','Phrase RMS target before compression and integrated normalization.'),
            'frame_ms':('Analysis frame (ms)','Shorter frames follow faster changes.'),'smoothing':('Smoothing frames (odd)','Gaussian gain smoothing; larger values retain longer phrase dynamics.'),'threshold_db':('Minimum signal (dBFS)','Avoid amplifying frames below this energy threshold.'),'headroom_db':('Peak headroom (dBFS)','Maximum dynaudnorm frame peak.'),'coupling':('Couple channels','Use linked gain to preserve the stereo image.'),
            'compression':('Enable compression','Downward compression reduces loud peaks.'),'compressor_db':('Threshold (dBFS)','Compression starts above this level.'),'ratio':('Ratio','Larger ratios reduce loud sections more.'),'attack_ms':('Attack (ms)','Time to respond to loud sounds.'),'release_ms':('Release (ms)','Time to recover after loud sounds.'),'knee_db':('Knee (dB)','Width of soft transition into compression.'),'makeup_db':('Makeup gain (dB)','Additional gain after compression; protection still applies.'),'detection':('Detection','RMS follows energy; peak responds to transients.'),
            'loudness':('Normalize integrated loudness','Use the selected method and independent loudness measurement; speech protection takes priority.'),'target_lufs':('Integrated target (LUFS)','Default narration target: mono -19, stereo -16.'),'true_peak':('True peak ceiling (dBTP)','Independently measured after final speech protection.'),'lra':('Loudness range (LU)','Linear mode requires measured range to fit this target.'),'policy':('Normalization policy','Prefer linear or explicitly allow dynamic loudnorm. Fallback is reported.'),'pcm':('Output PCM','Lossless WAV precision; floating point avoids intermediate quantization.'),
            'protect_non_speech':('Protect non-speech','Caps gain in regions without mapped speech evidence.'),'protect_reduced':('Protect previously reduced sounds','Never amplify mapped Stage 5 reductions; widen protection near boundaries.'),'speech_gain_db':('Quiet speech maximum gain (dB)','Final total gain bound after all operations.'),'noise_gain_db':('Non-speech maximum gain (dB)','Zero preserves residual noise and pauses at or below their edited level.'),'activity_threshold':('Minimum speech activity','Minimum cached VAD probability; no new inference runs.'),'boundary_ms':('Boundary smoothing (ms)','Smooth gain changes and expand protection at speech boundaries.')}
        descriptions.update(dict(method=('Leveling method','Independent method; existing presets and defaults are retained.'),target_speech_db=('Target speech level (dBFS)','Robust speech-active phrase RMS target.'),phrase_amplification_db=('Maximum phrase amplification (dB)','Total phrase boost is also bounded by speech protection.'),phrase_attenuation_db=('Maximum phrase attenuation (dB)','Bound downward gain for ordinary phrases.'),minimum_phrase_seconds=('Minimum active phrase duration (s)','Short uncertain fragments are never amplified.'),transition_seconds=('Gain transition duration (s)','Anticipate boundaries and protected sounds.'),natural_emphasis=('Natural emphasis preservation','Zero approaches the target fully; one preserves measured phrase differences.')))
        ranges_extra=dict(target_speech_db=(-60,-5,.5),phrase_amplification_db=(0,24,.5),phrase_attenuation_db=(0,30,.5),minimum_phrase_seconds=(.1,5,.1),transition_seconds=(.02,2,.02),natural_emphasis=(0,1,.05))
        descriptions['fallback']=('Quality regression fallback','Explicit opt-in: retain Stage 5 audio if speech variation materially worsens. Recorded in output manifest.')
        ranges=dict(leveling_strength=(0,1,.05),max_gain_db=(0,40,1),rms_db=(-70,0,.5),frame_ms=(10,8000,10),smoothing=(3,301,2),threshold_db=(-96,0,1),headroom_db=(-20,0,.1),compressor_db=(-60,0,.5),ratio=(1,20,.1),attack_ms=(.01,2000,1),release_ms=(.01,9000,10),knee_db=(0,18,.5),makeup_db=(0,36,.5),target_lufs=(-70,-5,.5),true_peak=(-9,0,.1),lra=(1,50,1),speech_gain_db=(0,40,1),noise_gain_db=(0,12,1),activity_threshold=(0,1,.05),boundary_ms=(10,2000,10))
        ranges.update(ranges_extra)
        self.method_groups={}
        for title,basic,advanced in sections:
            group=QGroupBox(title);form=QFormLayout(group);settings_layout.addWidget(group);self.method_groups[title]=group
            advanced_group=QGroupBox('Advanced settings');advanced_form=QFormLayout(advanced_group);advanced_group.setVisible(False)
            for key in basic+advanced:
                value=getattr(saved,key);label,tip=descriptions[key]
                if type(value) is bool:w=QCheckBox();w.setChecked(value);signal=w.toggled
                elif key in ('method','detection','policy','pcm','fallback'):
                    w=QComboBox();w.addItems({'method':list(METHODS)+['Automatic Selection'],'fallback':['none','retain-edited'],'detection':['rms','peak'],'policy':['linear','dynamic'],'pcm':['FLOAT','DOUBLE','PCM_24']}[key]);w.setCurrentText(value);signal=w.currentTextChanged
                else:
                    w=spin(value,*ranges[key]);signal=w.valueChanged
                w.setToolTip(tip);self.options[key]=w;signal.connect(self.changed);(form if key in basic else advanced_form).addRow(label,w)
            toggle=QCheckBox('Show advanced settings');toggle.toggled.connect(advanced_group.setVisible);form.addRow(toggle);form.addRow(advanced_group)
        self.authorization_group=QGroupBox('Methods authorized for automatic selection');authorization_layout=QVBoxLayout(self.authorization_group);self.authorized={}
        for method in METHODS:
            control=QCheckBox(method);control.setChecked(method in saved.authorized_methods);control.toggled.connect(self.changed);authorization_layout.addWidget(control);self.authorized[method]=control
        settings_layout.addWidget(self.authorization_group)
        self.options['method'].currentTextChanged.connect(self.show_method_settings);self.show_method_settings()
        self.preset.currentTextChanged.connect(self.choose_preset)
        row=QHBoxLayout();button(row,'Reset Settings',lambda:self.apply(PRESETS['Balanced Narration']));settings_layout.addLayout(row);settings_layout.addStretch()
        dialog_layout.addWidget(QLabel('Changes are saved automatically.'))
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Close);buttons.rejected.connect(self.settings_dialog.reject);dialog_layout.addWidget(buttons)
        row=QHBoxLayout()
        for label,command in [('Analyze Input Audio','analyze'),('Preview Voice Leveling','preview'),('Render Leveled Audio','render')]:button(row,label,lambda checked=False,c=command:self.launch(c))
        button(row,'Cancel Processing',self.cancel);layout.addLayout(row)
        row=QHBoxLayout();button(row,'Clear Rendered Output',self.clear_output);button(row,'Open Output Folder',lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(pipeline.path.parent/'leveling'))));layout.addLayout(row)
        self.status=QLabel('Waiting for Stage 5 edited audio.');self.status.setWordWrap(True);layout.addWidget(self.status);self.progress=QProgressBar();layout.addWidget(self.progress)
        self.table=QTableWidget(0,5);self.table.setHorizontalHeaderLabels(['Measurement','Before','After','Change','Target']);layout.addWidget(self.table)
        layout.addWidget(QLabel('Edited input · fixed ±1 amplitude'));self.source_wave=RegionWaveform();layout.addWidget(self.source_wave)
        layout.addWidget(QLabel('Leveled output · fixed ±1 amplitude'));self.output_wave=RegionWaveform();layout.addWidget(self.output_wave)
        self.loudness_graph=TimelineGraph();layout.addWidget(self.loudness_graph);self.gain_graph=TimelineGraph(True);layout.addWidget(self.gain_graph)
        self.source_wave.seek.connect(lambda t:self.wave_seek('input',t))
        self.output_wave.seek.connect(lambda t:self.wave_seek('output',t))
        for graph in (self.loudness_graph,self.gain_graph):graph.seek.connect(self.seek)
        row=QHBoxLayout();self.side=QComboBox();self.side.addItems(['input','output']);self.side.currentTextChanged.connect(self.switch);row.addWidget(self.side)
        self.match=QCheckBox('Loudness-matched comparison');self.match.toggled.connect(self.set_volume);row.addWidget(self.match)
        button(row,'Play',self.player.play);button(row,'Pause',self.player.pause);button(row,'Zoom +',lambda:self.zoom(.5));button(row,'Zoom −',lambda:self.zoom(2));layout.addLayout(row)
        self.scroll=QSlider(Qt.Orientation.Horizontal);self.scroll.setRange(0,10000);self.scroll.valueChanged.connect(self.scroll_to);layout.addWidget(self.scroll)
        row=QHBoxLayout();self.region=QComboBox();self.region.addItems(['Entire recording','Selected region','Current playback region','Quiet speech','Loud speech','Reduced breaths','Quiet/loud transition']);row.addWidget(self.region)
        self.start=spin(0,0,1e7,.1);self.end=spin(5,0,1e7,.1);row.addWidget(self.start);row.addWidget(self.end);button(row,'Audition Region',self.audition);layout.addLayout(row)
        for wave in (self.source_wave,self.output_wave):wave.regionSelected.connect(self.select_region)
        self.source_wave.setToolTip('Click to seek; Shift-drag to select an audition region.')
        self.output_wave.setToolTip('Click to seek; Shift-drag to select an audition region.')
        self.loading=False;self.timer=QTimer(self);self.timer.timeout.connect(self.refresh);self.timer.start(500);self.refresh()
    def show_settings(self):
        self.settings_dialog.exec()
    def show_method_settings(self,*_):
        method=self.options['method'].currentText()
        self.method_groups['Experimental Phrase-Aware Leveling'].setVisible(method in ('Phrase-Aware Leveling','Automatic Selection'))
        for title in ('Dynamic Voice Normalization','Compression'):self.method_groups[title].setVisible(method in ('Existing Dynamic Normalization','Automatic Selection'))
        self.authorization_group.setVisible(method=='Automatic Selection')
    def select_region(self,a,b):
        self.start.setValue(a);self.end.setValue(b);self.region.setCurrentText('Selected region')
    def settings(self):
        values={k:w.isChecked() if isinstance(w,QCheckBox) else w.currentText() if isinstance(w,QComboBox) else w.value() for k,w in self.options.items()};values['preset']=self.preset.currentText();values['authorized_methods']=[m for m,w in self.authorized.items() if w.isChecked()]
        from dataclasses import asdict
        return asdict(Settings(**values))
    def changed(self,*_):
        if self.loading:return
        self.preset.blockSignals(True);self.preset.setCurrentText('Custom');self.preset.blockSignals(False);self.persist()
    def persist(self):
        self.pipeline.data['leveling_settings']=self.settings();stage=self.pipeline.data['stages'].get('leveling')
        if stage and stage.get('output',{}).get('settings')!=self.settings():stage['status']='stale'
        self.pipeline.save();self.refresh()
    def apply(self,value):
        from dataclasses import asdict
        value=asdict(Settings(**value));self.loading=True
        for k,w in self.options.items():
            v=value[k]
            if isinstance(w,QCheckBox):w.setChecked(v)
            elif isinstance(w,QComboBox):w.setCurrentText(v)
            else:w.setValue(v)
        for method,control in self.authorized.items():control.setChecked(method in value['authorized_methods'])
        self.preset.setCurrentText(value['preset']);self.loading=False;self.persist()
    def choose_preset(self,name):
        if not self.loading and name!='Custom':
            value=dict(PRESETS.get(name,self.custom.get(name)))
            if name in PRESETS and (self.pipeline.leveling_input or {}).get('channels')==2:value['target_lufs']=-16
            self.apply(value)
    def save_preset(self):
        name,ok=QInputDialog.getText(self,'Save preset','Name')
        if ok:
            try:preset_save(self.custom,name,self.settings());self.reload_presets(name)
            except Exception as exc:self.status.setText(str(exc))
    def reload_presets(self,name):
        self.preset.blockSignals(True);self.preset.clear();self.preset.addItems([*PRESETS,*self.custom,'Custom']);self.preset.setCurrentText(name);self.preset.blockSignals(False);self.pipeline.save();self.persist()
    def rename_preset(self):
        old=self.preset.currentText()
        if old not in self.custom:return
        name,ok=QInputDialog.getText(self,'Rename preset','New name',text=old)
        if ok:
            try:preset_save(self.custom,name,self.custom[old],old);self.reload_presets(name)
            except Exception as exc:self.status.setText(str(exc))
    def delete_preset(self):
        self.custom.pop(self.preset.currentText(),None);self.reload_presets('Custom')
    def import_preset(self):
        path,_=QFileDialog.getOpenFileName(self,'Import preset','','JSON (*.json)')
        if path:
            try:
                value=json.loads(Path(path).read_text());preset_save(self.custom,value['name'],value['settings']);self.reload_presets(value['name']);self.apply(self.custom[value['name']])
            except Exception as exc:self.status.setText(str(exc))
    def export_preset(self):
        path,_=QFileDialog.getSaveFileName(self,'Export preset','','JSON (*.json)')
        if path:
            if Path(path).exists():self.status.setText('Choose a new preset filename');return
            atomic_json(path,dict(name=self.preset.currentText()+' copy',settings=self.settings()))
    def signature(self):return digest([self.pipeline.leveling_input,self.settings(),self.pipeline.data.get('vad')])
    def refresh(self):
        source=self.pipeline.leveling_input
        ident=source['id'] if source else None
        if ident!=self.input_id:
            self.input_id=ident;self.output=None;self.analysis=None;self.source_wave.peaks=[];self.output_wave.peaks=[]
            stage=self.pipeline.data['stages'].get('leveling',{})
            if stage and (not source or stage.get('source_id')!=ident):
                stage['status']='stale';self.pipeline.save()
            if source and stage.get('source_id')==ident:
                self.output=stage.get('output');self.analysis=self.output.get('input_measurements') if self.output else stage.get('analysis')
            if source and not self.pipeline.data.get('leveling_settings') and source['channels']==2:
                self.loading=True;self.options['target_lufs'].setValue(-16);self.loading=False
                self.pipeline.data['leveling_settings']=self.settings();self.pipeline.save()
            if source:
                from .audio_editing import waveform
                # Waveform decoding stays in the worker, including restored outputs.
                if not self.job:self.launch('analyze')
        stage=self.pipeline.data['stages'].get('leveling',{})
        if source:self.info.setText(f"Input: {source['path']} · {source['duration']:.3f} s · {source['sample_rate']} Hz · {source['channels']} ch · LUFS: {(self.analysis or {}).get('integrated_lufs','unavailable')}\nOutput: {(self.output or {}).get('path','none')} · {stage.get('status','ready')}")
        else:self.info.setText('Render current edited audio in Stage 5 to begin.')
        if self.output and self.output['settings']!=self.settings():self.info.setText(self.info.text()+' · OUTPUT STALE (settings changed)')
        if self.job:self.status.setText(f'{self.job} · elapsed {monotonic()-self.started:.1f} s · {getattr(self,"message","")}')
    def launch(self,command):
        source=self.pipeline.leveling_input
        if self.job or not source:return
        try:Settings(**self.settings()).validate()
        except Exception as exc:self.status.setText(str(exc));return
        self.job=command;self.started=monotonic();self.cancelled=False;self.job_signature=self.signature();self.pending=b'';self.message=''
        directory=self.pipeline.path.parent/'leveling';directory.mkdir(parents=True,exist_ok=True);self.request=directory/(str(uuid.uuid4())+'.request.json');self.result=self.request.with_suffix('.result.json')
        atomic_json(self.request,dict(command=command,source=source,output=self.output,settings=self.settings(),vad=self.pipeline.data.get('vad'),directory=str(directory),result=str(self.result)))
        self.worker.setWorkingDirectory(str(ROOT));self.worker.start(str(ROOT/'.venv/bin/python'),['-m','auk_local.leveling_worker',str(self.request)])
    def read_progress(self):
        self.pending+=bytes(self.worker.readAllStandardOutput())
        while b'\n' in self.pending:
            line,self.pending=self.pending.split(b'\n',1)
            try:
                value=json.loads(line);self.progress.setValue(int(value['progress']*100));self.message=value['message']
            except (ValueError,KeyError):pass
    def worker_error(self,*_):
        if self.job and self.worker.state()==QProcess.ProcessState.NotRunning:self.finished(1)
    def finished(self,code,*_):
        if not self.job:return
        command=self.job;self.job=None
        try:
            if self.cancelled:raise ValueError('Cancelled; previous artifacts retained.')
            if code:raise ValueError(bytes(self.worker.readAllStandardError()).decode(errors='replace')[-3000:])
            result=json.loads(self.result.read_text())
            if self.signature()!=self.job_signature:raise ValueError('Source/settings changed; result retained on disk but not activated.')
            source=self.pipeline.leveling_input;self.source_wave.peaks=result['source_peaks']
            if command=='analyze':
                self.analysis=result['analysis'];self.output_wave.peaks=result.get('output_peaks',[]);self.pipeline.data['leveling_analysis']=dict(source_id=source['id'],analysis=self.analysis)
            else:
                self.output=result['manifest'];self.analysis=self.output['input_measurements'];self.output_wave.peaks=result['output_peaks']
                if command=='render':
                    previous=self.pipeline.data['stages'].get('leveling',{}).get('output')
                    if previous:self.pipeline.data.setdefault('leveling_history',[]).append(previous)
                    self.pipeline.data['stages']['leveling']=dict(status='complete',source_id=source['id'],output=self.output)
                else:self.pipeline.data.setdefault('leveling_previews',{})[self.output['cache_key']]=self.output
            self.pipeline.save();self.display();self.progress.setValue(100);self.status.setText('Input analyzed.' if command=='analyze' else ('Verified leveled render. ' if command=='render' else 'Full-recording preview; region audition uses full filter context. ')+ '; '.join(self.output['warnings']))
            if self.output:self.seek(0)
            if command!='preview':ring_bell()
        except Exception as exc:self.status.setText(str(exc))
        finally:self.request.unlink(missing_ok=True);self.result.unlink(missing_ok=True)
        self.refresh()
    def display(self):
        source=self.pipeline.leveling_input
        if not source:return
        speech,protected,_=regions(source,self.pipeline.data.get('vad'));duration=source['duration'];after=(self.output or {}).get('output_measurements',{})
        for wave in (self.source_wave,self.output_wave):wave.duration=duration;wave.span=duration;wave.update()
        self.loudness_graph.before=plot_points([(r[0],r[1]) for r in (self.analysis or {}).get('loudness_timeline',[])]);self.loudness_graph.after=plot_points([(r[0],r[1]) for r in after.get('loudness_timeline',[])])
        self.gain_graph.after=[]
        if self.output:
            gain=json.loads(Path(self.output['gain_path']).read_text());self.gain_graph.after=plot_points([(t,g+gain['final_correction_db']) for t,g in zip(gain['times'],gain['gain_db']) if g is not None]);self.gain_graph.limit=self.options['speech_gain_db'].value()
        for graph in (self.loudness_graph,self.gain_graph):graph.span=duration;graph.speech=speech;graph.protected=protected;graph.target=self.options['target_lufs'].value();graph.update()
        rows=[('integrated_lufs','Integrated LUFS',self.options['target_lufs'].value()),('true_peak_db','True peak dBTP',self.options['true_peak'].value()),('lra','Loudness range LU',self.options['lra'].value()),('speech_variation_db','Speech P90−P10 dB','lower'),('speech_loudness_variation_lu','Speech loudness P90−P10 LU','lower'),('speech_window_variation_db','400 ms speech RMS P90−P10 dB','lower'),('sample_peak_db','Sample peak dBFS',0),('rms_db','RMS dBFS','—'),('clipped_samples','Clipped samples',0),('sample_count','Sample count',source['sample_count'])]
        self.table.setRowCount(len(rows))
        for i,(key,label,target) in enumerate(rows):
            a=(self.analysis or {}).get(key);b=after.get(key);delta=b-a if a is not None and b is not None else None
            for j,v in enumerate((label,a,b,delta,target)):self.table.setItem(i,j,QTableWidgetItem('unavailable' if v is None else f'{v:.3f}' if isinstance(v,float) else str(v)))
            if b is not None and key in ('true_peak_db','clipped_samples','integrated_lufs'):
                good=abs(b-target)<=.5 if key=='integrated_lufs' else b<=target+.03
                self.table.item(i,2).setBackground(QColor('#285c38' if good else '#803b35'))
    def cancel(self):
        if self.job:self.cancelled=True;self.worker.terminate()
    def clear_output(self):
        self.player.stop();old=self.pipeline.data['stages'].pop('leveling',{}).get('output')
        if old:self.pipeline.data.setdefault('leveling_history',[]).append(old)
        self.output=None;self.output_wave.peaks=[];self.pipeline.save();self.display();self.refresh()
    def wave_seek(self,side,t):
        self.side.blockSignals(True);self.side.setCurrentText(side);self.side.blockSignals(False);self.seek(t)
    def seek(self,t):
        source=self.pipeline.leveling_input;artifact=source if self.side.currentText()=='input' else self.output
        if not artifact:return
        url=QUrl.fromLocalFile(artifact['path']);self.pending_seek=round(t*1000)
        if self.player.source()!=url:self.player.setSource(url)
        else:
            self.player.setPosition(self.pending_seek)
            if self.player.mediaStatus() in (QMediaPlayer.MediaStatus.LoadedMedia,QMediaPlayer.MediaStatus.BufferedMedia):self.pending_seek=None
        self.set_volume()
    def ready(self,status):
        if status in (QMediaPlayer.MediaStatus.LoadedMedia,QMediaPlayer.MediaStatus.BufferedMedia) and self.pending_seek is not None:self.player.setPosition(self.pending_seek);self.pending_seek=None
    def switch(self,*_):
        t=(self.pending_seek if self.pending_seek is not None else self.player.position())/1000;playing=self.player.playbackState()==QMediaPlayer.PlaybackState.PlayingState;self.seek(t)
        if playing:self.player.play()
    def set_volume(self,*_):
        before=(self.analysis or {}).get('integrated_lufs');after=(self.output or {}).get('output_measurements',{}).get('integrated_lufs');volume=1
        if self.match.isChecked() and before is not None and after is not None:
            current=before if self.side.currentText()=='input' else after;volume=10**((min(before,after)-current)/20)
        self.audio.setVolume(volume)
    def position(self,ms):
        for wave in (self.source_wave,self.output_wave,self.loudness_graph,self.gain_graph):wave.cursor=ms/1000;wave.update()
        if self.stop_at is not None and ms/1000>=self.stop_at:self.player.pause();self.stop_at=None
    def zoom(self,factor):
        self.source_wave.span=max(.1,min(self.source_wave.duration,self.source_wave.span*factor));self.scroll_to(self.scroll.value())
    def scroll_to(self,value):
        span=self.source_wave.span;offset=max(0,self.source_wave.duration-span)*value/10000
        for wave in (self.source_wave,self.output_wave,self.loudness_graph,self.gain_graph):wave.span=span;wave.offset=offset;wave.update()
    def audition(self):
        source=self.pipeline.leveling_input
        if not source:return
        mode=self.region.currentText();a=0;b=source['duration'];windows=[w for w in (self.analysis or {}).get('speech_windows',[]) if w[3]]
        if mode=='Selected region':a,b=self.start.value(),self.end.value()
        elif mode=='Current playback region':a=self.player.position()/1000;b=min(b,a+10)
        elif mode in ('Quiet speech','Loud speech') and windows:
            w=sorted(windows,key=lambda w:w[2],reverse=mode=='Loud speech')[0];a=max(0,w[0]-2);b=min(b,w[1]+2)
        elif mode=='Quiet/loud transition' and len(windows)>1:
            i=max(range(1,len(windows)),key=lambda i:abs(windows[i][2]-windows[i-1][2]));a=max(0,windows[i-1][0]-2);b=min(b,windows[i][1]+2)
        elif mode=='Reduced breaths':
            protected=(self.output or {}).get('protected_regions',[])
            if not protected:self.status.setText('No mapped reduced regions available.');return
            a=max(0,protected[0][0]-2);b=min(b,protected[0][1]+2)
        self.seek(a);self.stop_at=b;self.player.play()
