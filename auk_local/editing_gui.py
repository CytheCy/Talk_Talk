"""Stage 5 master review and two-timeline transport using shared Qt components."""
import json
from pathlib import Path
from time import monotonic
import uuid
from PySide6.QtCore import Qt,QProcess,QTimer,QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtMultimedia import QMediaPlayer,QAudioOutput
from PySide6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QLabel,QComboBox,QCheckBox,
    QTableWidget,QTableWidgetItem,QLineEdit,QProgressBar,QSlider,QFileDialog)
from auk_local.notifications import ring_bell
from .unwanted_gui import Waveform,button,spin
from .pipeline import Event,atomic_json
from .edit_plan import RenderSettings,inputs_signature,Timeline,derive_transcript

ROOT=Path(__file__).resolve().parents[1]
class EditingTab(QWidget):
    def __init__(self,pipeline,window=None):
        super().__init__();self.pipeline=pipeline;self.window=window
        self.plan=pipeline.data.get('editing_plan');self.job=None;self.output=None;self.started=None;self.stop_at=None;self.queue=[];self.error=''
        self.excluded=set(pipeline.data.get('editing_excluded',[]));self.worker=QProcess(self)
        self.worker.finished.connect(self.finished);self.worker.errorOccurred.connect(self.worker_error)
        self.worker.readyReadStandardOutput.connect(self.progress_read)
        self.player=QMediaPlayer(self);self.audio_output=QAudioOutput(self);self.player.setAudioOutput(self.audio_output)
        self.pending_seek=None;self.player.mediaStatusChanged.connect(self.media_ready)
        self.player.positionChanged.connect(self.position);self.player.errorOccurred.connect(lambda *_:self.status.setText(self.player.errorString()))
        layout=QVBoxLayout(self);self.info=QLabel();self.info.setWordWrap(True);layout.addWidget(self.info)
        row=QHBoxLayout();self.preset=QComboBox();self.preset.addItems(['Conservative','Standard','Custom']);row.addWidget(self.preset)
        self.options={};settings=RenderSettings(**pipeline.data.get('editing_settings',{}))
        self.preset.setCurrentText(settings.preset)
        for key,label,high in [('crossfade_ms','Crossfade ms',50),('fade_in_ms','Fade in ms',1000),('fade_out_ms','Fade out ms',1000),('gain_transition_ms','Gain ramp ms',1000),('speech_margin_ms','Speech margin ms',1000)]:
            row.addWidget(QLabel(label));w=spin(getattr(settings,key),0,high,1);self.options[key]=w;row.addWidget(w);w.valueChanged.connect(self.settings_changed)
        layout.addLayout(row)
        row=QHBoxLayout();self.curve=QComboBox();self.curve.addItems(['linear','equal-power']);self.curve.setCurrentText(settings.curve);row.addWidget(self.curve)
        self.curve.currentTextChanged.connect(self.settings_changed)
        self.zero=QCheckBox('Adjust transition windows toward zero crossings');self.zero.setChecked(settings.zero_crossing);self.zero.toggled.connect(self.settings_changed);row.addWidget(self.zero)
        self.preset.currentTextChanged.connect(self.choose_preset)
        self.context=spin(1.5,.1,30,.1);row.addWidget(QLabel('Junction context seconds'));row.addWidget(self.context)
        layout.addLayout(row)
        row=QHBoxLayout()
        for label,slot in [('Build Edit Plan',self.build),('Refresh Edit Plan',self.build),('Validate Edit Plan',self.build)]:button(row,label,slot)
        self.preview_button=button(row,'Preview All Edits',lambda:self.launch('preview'))
        self.render_button=button(row,'Render Edited Audio',lambda:self.launch('render'))
        self.cancel_button=button(row,'Cancel Rendering',self.cancel);layout.addLayout(row)
        row=QHBoxLayout();button(row,'Clear Rendered Output',self.clear_output);button(row,'Open Output Folder',self.open_folder)
        button(row,'Export Plan JSON',self.export_plan);button(row,'Import Plan Overrides',self.import_plan);layout.addLayout(row)
        self.status=QLabel('Build a master edit plan to begin.');self.status.setWordWrap(True);layout.addWidget(self.status)
        self.progress=QProgressBar();layout.addWidget(self.progress)
        self.summary=QLabel();self.summary.setWordWrap(True);layout.addWidget(self.summary)
        self.filter=QLineEdit(placeholderText='Filter stage, category, action, timestamp, conflict or review status');self.filter.textChanged.connect(self.filter_rows);layout.addWidget(self.filter)
        self.table=QTableWidget(0,11);self.table.setHorizontalHeaderLabels(['Include','Source Stage','Category','Source Start','Source End','Duration','Proposed Action','Output Position','Time Saved (union share)','Conflict Status','Review Status'])
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows);self.table.setSortingEnabled(True);self.table.itemChanged.connect(self.include_changed);self.table.itemSelectionChanged.connect(self.selected);layout.addWidget(self.table)
        row=QHBoxLayout();button(row,'Exclude Selected / Resolve by Exclusion',self.exclude_selected);button(row,'Open Originating Event',self.open_origin)
        button(row,'Play Selected in Context',self.play_selected);button(row,'Review Consecutive Junctions',self.review_junctions);layout.addLayout(row)
        layout.addWidget(QLabel('Denoised source · unchanged timeline'));self.source_wave=Waveform();layout.addWidget(self.source_wave)
        self.output_label=QLabel('Projected output · build plan (waveform available after preview)');layout.addWidget(self.output_label);self.output_wave=Waveform();layout.addWidget(self.output_wave)
        self.source_wave.seek.connect(lambda t:self.seek('source',t));self.output_wave.seek.connect(lambda t:self.seek('output',t))
        row=QHBoxLayout();self.side=QComboBox();self.side.addItems(['source','output']);self.side.currentTextChanged.connect(self.switch)
        row.addWidget(self.side);button(row,'Play',self.play);button(row,'Pause',self.player.pause);button(row,'Stop',self.player.stop)
        self.clock=QLabel();row.addWidget(self.clock);button(row,'Zoom In',lambda:self.zoom(.5));button(row,'Zoom Out',lambda:self.zoom(2))
        self.scroll=QSlider(Qt.Orientation.Horizontal);self.scroll.setRange(0,10000);self.scroll.valueChanged.connect(self.scroll_to);row.addWidget(self.scroll);layout.addLayout(row)
        self.timer=QTimer(self,interval=500);self.timer.timeout.connect(self.refresh);self.timer.start()
        stage=pipeline.data['stages'].get('editing',{})
        if stage.get('output') and Path(stage['output']['path']).exists():self.output=stage['output']
        self.refresh();self.populate()
        if self.current():QTimer.singleShot(0,self.build)
    def settings(self):return dict(**{k:w.value() for k,w in self.options.items()},curve=self.curve.currentText(),preset=self.preset.currentText(),zero_crossing=self.zero.isChecked())
    def signature(self):return inputs_signature(self.pipeline.data,self.settings(),sorted(self.excluded))
    def current(self):return self.plan and self.pipeline.data.get('editing_signature')==self.signature()
    def settings_changed(self,*args):
        if args:
            self.preset.blockSignals(True);self.preset.setCurrentText('Custom');self.preset.blockSignals(False)
        self.pipeline.data['editing_settings']=self.settings();self.pipeline.invalidate_editing();self.pipeline.save();self.refresh()
    def choose_preset(self,name):
        if name!='Custom':
            values=RenderSettings(preset=name,speech_margin_ms=60 if name=='Conservative' else 30)
            for k,w in self.options.items():w.blockSignals(True);w.setValue(getattr(values,k));w.blockSignals(False)
        self.settings_changed()
    def refresh(self):
        source=self.pipeline.active;stage=self.pipeline.data['stages'].get('editing',{})
        if self.plan and not self.current() and stage.get('status')=='complete':self.pipeline.invalidate_editing();self.pipeline.save()
        valid=bool(self.current() and self.plan['valid'] and source)
        self.render_button.setEnabled(valid and not self.job);self.preview_button.setEnabled(valid and not self.job);self.cancel_button.setEnabled(bool(self.job))
        original=self.pipeline.data.get('original') or {}
        self.info.setText('No denoised audio' if not source else f"Source: {source['path']} | original {original.get('duration','?')} s | denoised {source['duration']:.3f} s | {source['sample_rate']} Hz · {source['channels']} channels\nEstimated: {self.plan['output_samples']/source['sample_rate']:.3f} s" if self.plan and source else f"Source: {source['path']} · {source['duration']:.3f} s · {source['sample_rate']} Hz · {source['channels']} channels")
        if self.output:self.info.setText(self.info.text()+f"\nOutput: {self.output['path']} · actual {self.output['duration']:.3f} s · {'temporary preview' if self.output.get('temporary_preview') else stage.get('status','stale')}")
        if self.plan and not self.current() and not self.job:self.status.setText('OUTDATED plan/output: source, decisions or settings changed. Refresh Edit Plan.'+(' Last error: '+self.error if self.error else ''))
        if self.job:self.status.setText(f'{self.job} · elapsed {monotonic()-self.started:.1f} s')
    def build(self):self.launch('build')
    def launch(self,command):
        if self.job or not self.pipeline.active:return
        if command!='build' and not(self.current() and self.plan['valid']):return
        self.error='';self.job=command;self.started=monotonic();self.job_signature=self.signature();self.cancelled=False;self.progress.setValue(0)
        directory=self.pipeline.path.parent/'editing';directory.mkdir(parents=True,exist_ok=True)
        self.result_path=directory/('result-'+str(uuid.uuid4())+'.json');self.request_path=self.result_path.with_suffix('.request.json')
        request=dict(command=command,result=str(self.result_path),directory=str(directory),source=self.pipeline.active,events=sum([self.pipeline.data.get(k,[]) for k in ('events','filler_events','pause_events')],[]),transcript=self.pipeline.data.get('transcript'),vad=self.pipeline.data.get('vad'),settings=self.settings(),excluded=sorted(self.excluded),plan=self.plan,output=self.output)
        atomic_json(self.request_path,request);self.pending=b''
        self.worker.setWorkingDirectory(str(ROOT));self.worker.start(str(ROOT/'.venv/bin/python'),['-m','auk_local.editing_worker',str(self.request_path)]);self.refresh()
    def progress_read(self):
        self.pending+=bytes(self.worker.readAllStandardOutput())
        while b'\n' in self.pending:
            line,self.pending=self.pending.split(b'\n',1)
            try:self.progress.setValue(int(json.loads(line)['progress']*100))
            except (ValueError,KeyError):pass
    def worker_error(self,*_):
        if self.worker.state()==QProcess.ProcessState.NotRunning and self.job:self.finished(1,None)
    def finished(self,code,*_):
        if not self.job:return
        command=self.job;self.job=None
        try:
            if self.cancelled:raise ValueError('Cancelled; previous output retained.')
            if code:raise ValueError(bytes(self.worker.readAllStandardError()).decode(errors='replace')[-2000:])
            result=json.loads(self.result_path.read_text())
            if self.job_signature!=self.signature():raise ValueError('Inputs changed during processing; result retained on disk but not activated.')
            if command=='build':
                if self.output and self.output['plan_hash']!=result['plan']['hash']:self.output=None
                self.plan=result['plan'];self.pipeline.data['editing_plan']=self.plan;self.pipeline.data['editing_signature']=self.job_signature
                self.source_wave.peaks=result['source_peaks'];self.source_wave.duration=self.pipeline.active['duration'];self.source_wave.span=self.source_wave.duration
                self.output_wave.duration=self.plan['output_samples']/self.pipeline.active['sample_rate'];self.output_wave.span=self.output_wave.duration;self.output_wave.peaks=result.get('output_peaks',[])
                self.output_label.setText('Actual edited audio' if result.get('output_peaks') else 'Projected output timeline · preview to display rendered waveform');self.populate()
            else:
                self.output=result['manifest'];self.output_wave.peaks=result['output_peaks'];self.output_wave.duration=self.output['duration'];self.output_wave.span=self.output['duration']
                self.output_label.setText('Temporary preview' if command=='preview' else 'Actual edited audio')
                if command=='render':
                    previous=self.pipeline.data['stages'].get('editing',{}).get('output')
                    if previous:self.pipeline.data.setdefault('editing_history',[]).append(previous)
                    self.pipeline.data['stages']['editing']=dict(status='complete',output=self.output,source_id=self.pipeline.active['id'])
                self.side.setCurrentText('output');self.seek('output',0)
            self.pipeline.save();self.progress.setValue(100);self.status.setText('Plan ready' if command=='build' else 'Audio verified and ready for playback')
            if command!='preview':ring_bell()
        except Exception as exc:self.error=str(exc);self.status.setText(self.error)
        finally:
            self.request_path.unlink(missing_ok=True);self.result_path.unlink(missing_ok=True)
        self.refresh()
    def cancel(self):
        if self.job:self.cancelled=True;self.worker.terminate()
    def populate(self):
        if not self.plan:return
        self.table.blockSignals(True);self.table.setSortingEnabled(False);self.table.setRowCount(len(self.plan['rows']));timeline=Timeline(self.plan);rate=timeline.rate
        counts={k:0 for k in ('unwanted','fillers','pauses')};accounted=[]
        from .pauses import subtract,union
        for i,r in enumerate(self.plan['rows']):
            e=r['event'];conf=[c['kind'] for c in self.plan['conflicts'] if e['id'] in c['event_ids']]
            if r['included'] and e['action'] in ('Silence','Reduce Volume') and not any(e['id'] in op['event_ids'] for op in self.plan['operations']):conf.append('redundant within removal')
            if r['included']:counts[e['stage']]+=1
            # Attribute savings once, in deterministic row order, including crossfade
            # savings separately in the global total.
            cuts=[[max(r['start'],a),min(r['end'],b)] for a,b in self.plan['removed'] if a<r['end'] and r['start']<b] if r['included'] and e['action'] in ('Remove','Shorten Pause') else []
            saving=sum(b-a for a,b in subtract(cuts,accounted));accounted=union(accounted+cuts)
            mapped=timeline.source_to_output(r['start'])
            vals=['',e['stage'],e['category'],f"{e['start']:.4f}",f"{e['end']:.4f}",f"{e['end']-e['start']:.4f}",e['action'],f'{mapped[0]/rate:.4f}' if mapped else 'removed',f'{saving/rate:.4f}','; '.join(conf) or 'clear',e['review_status']+(' · review required' if e['requires_review'] else '')]
            for j,v in enumerate(vals):
                item=QTableWidgetItem(v)
                if j in (3,4,5,7,8):
                    try:item.setData(Qt.ItemDataRole.DisplayRole,float(v))
                    except ValueError:pass
                item.setData(Qt.ItemDataRole.UserRole,e['id']);item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if j==0:item.setFlags(item.flags()|Qt.ItemFlag.ItemIsUserCheckable);item.setCheckState(Qt.CheckState.Unchecked if e['id'] in self.excluded else Qt.CheckState.Checked)
                self.table.setItem(i,j,item)
        self.table.setSortingEnabled(True);self.table.blockSignals(False)
        derived=derive_transcript(self.plan,self.pipeline.data.get('transcript'))
        self.summary.setText(f"Proposed decisions {len(self.plan['rows'])} · approved included decisions: {counts} · total {sum(counts.values())} | removal unions {len(self.plan['removed'])} | rendering operations {len(self.plan['operations'])} | unresolved conflicts {len(self.plan['conflicts'])}\nRemoved {sum(b-a for a,b in self.plan['removed'])/rate:.3f} s · time saved incl. crossfades {(self.plan['source_samples']-self.plan['output_samples'])/rate:.3f} s · retained words requiring review {sum(w['requires_edit_review'] for w in derived['words'])}")
        self.source_wave.conflict_regions=[(c['start']/rate,c['end']/rate) for c in self.plan['conflicts']]
        self.output_wave.junctions=[s['output_start']/rate for s in self.plan['segments'][1:]]
        self.source_wave.events=[Event(**r['event']) for r in self.plan['rows'] if r['included']];self.source_wave.update();self.filter_rows()
    def filter_rows(self,*_):
        needle=self.filter.text().lower()
        for r in range(self.table.rowCount()):self.table.setRowHidden(r,needle not in ' '.join(self.table.item(r,c).text() for c in range(1,11)).lower())
    def include_changed(self,item):
        if item.column()!=0:return
        ident=item.data(Qt.ItemDataRole.UserRole)
        if item.checkState()==Qt.CheckState.Checked:self.excluded.discard(ident)
        else:self.excluded.add(ident)
        self.pipeline.data['editing_excluded']=sorted(self.excluded);self.pipeline.invalidate_editing();self.pipeline.save();self.refresh()
    def selected_event(self):
        row=self.table.currentRow()
        if row<0 or not self.plan:return None
        ident=self.table.item(row,0).data(Qt.ItemDataRole.UserRole)
        return next(r['event'] for r in self.plan['rows'] if r['event']['id']==ident)
    def selected(self):
        e=self.selected_event()
        if e:self.source_wave.navigate(Event(**e));self.sync_view()
    def exclude_selected(self):
        for row in {i.row() for i in self.table.selectedItems()}:self.table.item(row,0).setCheckState(Qt.CheckState.Unchecked)
        self.build()
    def open_origin(self):
        e=self.selected_event()
        if e and self.window:
            tab=getattr(self.window,{'unwanted':'unwanted','fillers':'fillers','pauses':'pauses'}[e['stage']]);self.window.tabs.setCurrentIndex({'unwanted':1,'fillers':2,'pauses':3}[e['stage']]);tab.select_id(e['id'])
    def seek(self,side,t):
        path=self.pipeline.active['path'] if side=='source' and self.pipeline.active else self.output['path'] if self.output else None
        if not path:return
        self.side.blockSignals(True);self.side.setCurrentText(side);self.side.blockSignals(False)
        url=QUrl.fromLocalFile(path)
        if self.player.source()!=url:
            self.pending_seek=round(t*1000);self.player.setSource(url)
        else:self.player.setPosition(round(t*1000))
    def media_ready(self,status):
        if status in (QMediaPlayer.MediaStatus.LoadedMedia,QMediaPlayer.MediaStatus.BufferedMedia) and self.pending_seek is not None:
            pos=self.pending_seek;self.pending_seek=None;self.player.setPosition(pos)
    def switch(self,side):
        t=(self.pending_seek if self.pending_seek is not None else self.player.position())/1000;playing=self.player.playbackState()==QMediaPlayer.PlaybackState.PlayingState
        if self.plan:
            mapped=Timeline(self.plan).source_time(t) if side=='output' else Timeline(self.plan).output_time(t)
            if mapped:t=mapped[0]
            elif side=='output':
                following=[s for s in self.plan['segments'] if s['source_start']/self.plan['source']['sample_rate']>=t]
                t=following[0]['output_start']/self.plan['source']['sample_rate'] if following else self.plan['output_samples']/self.plan['source']['sample_rate']
        self.seek(side,t)
        if playing:self.player.play()
    def position(self,ms):
        t=ms/1000;side=self.side.currentText();mapped=[]
        if self.plan:mapped=Timeline(self.plan).source_time(t) if side=='source' else Timeline(self.plan).output_time(t)
        wave=self.source_wave if side=='source' else self.output_wave;other=self.output_wave if side=='source' else self.source_wave
        wave.cursor=t;wave.update()
        if mapped:other.cursor=mapped[0];other.update()
        self.clock.setText(f'{side} {t:.3f} s · corresponding {mapped}')
        if self.stop_at is not None and t>=self.stop_at:
            self.player.pause();self.stop_at=None
            if self.queue:
                start,end=self.queue.pop(0);self.seek('output',start);self.stop_at=end;self.player.play()
    def play(self):
        if self.player.source().isEmpty():self.seek(self.side.currentText(),0)
        self.player.play()
    def play_selected(self):
        e=self.selected_event()
        if not e:return
        a=max(0,e['start']-self.context.value());b=e['end']+self.context.value();side=self.side.currentText()
        if side=='output' and self.plan:
            timeline=Timeline(self.plan);x=timeline.source_time(a);y=timeline.source_time(min(b,self.plan['source']['duration']-1/self.plan['source']['sample_rate']))
            if not x or not y:return
            a,b=x[0],y[0]
        self.seek(side,a);self.stop_at=b;self.player.play()
    def review_junctions(self):
        if not self.plan or not self.output:return
        rate=self.plan['source']['sample_rate'];c=self.context.value()
        self.queue=[(max(0,s['output_start']/rate-c),min(self.output['duration'],s['output_start']/rate+c)) for s in self.plan['segments'][1:]]
        if self.queue:
            a,b=self.queue.pop(0);self.seek('output',a);self.stop_at=b;self.player.play()
    def zoom(self,factor):
        self.source_wave.span=max(.1,min(self.source_wave.duration,self.source_wave.span*factor));self.sync_view()
    def scroll_to(self,v):self.source_wave.offset=max(0,self.source_wave.duration-self.source_wave.span)*v/10000;self.sync_view()
    def sync_view(self):
        if self.plan:
            timeline=Timeline(self.plan);a=timeline.source_time(self.source_wave.offset);b=timeline.source_time(min(self.source_wave.duration-1/timeline.rate,self.source_wave.offset+self.source_wave.span))
            if a:self.output_wave.offset=a[0]
            if a and b:self.output_wave.span=max(.1,b[0]-a[0])
        self.source_wave.update();self.output_wave.update()
    def clear_output(self):
        self.player.stop();stage=self.pipeline.data['stages'].pop('editing',{})
        if stage.get('output'):self.pipeline.data.setdefault('editing_history',[]).append(stage['output'])
        self.output=None;self.output_wave.peaks=[];self.pipeline.save();self.refresh();self.status.setText('Current output cleared. Prior artifact retained in history.')
    def open_folder(self):QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.pipeline.path.parent/'editing')))
    def export_plan(self):
        if not self.plan or self.job:return
        path,_=QFileDialog.getSaveFileName(self,'Export master plan','','JSON (*.json)')
        if path:
            if Path(path).exists():self.status.setText('Choose a new export filename');return
            atomic_json(path,dict(version=1,source_id=self.plan['source']['id'],excluded=sorted(self.excluded),settings=self.settings(),plan=self.plan))
    def import_plan(self):
        path,_=QFileDialog.getOpenFileName(self,'Import plan overrides','','JSON (*.json)')
        if not path:return
        try:
            data=json.loads(Path(path).read_text())
            if data.get('version')!=1 or data['source_id']!=self.pipeline.active['id']:raise ValueError('Wrong source or version')
            if not isinstance(data['excluded'],list) or any(not isinstance(i,str) for i in data['excluded']):raise ValueError('Invalid exclusions')
            restored=RenderSettings(**data.get('settings',self.settings()));restored.validate()
            for k,w in self.options.items():w.blockSignals(True);w.setValue(getattr(restored,k));w.blockSignals(False)
            for w,value in ((self.curve,restored.curve),(self.preset,restored.preset)):
                w.blockSignals(True);w.setCurrentText(value);w.blockSignals(False)
            self.zero.blockSignals(True);self.zero.setChecked(restored.zero_crossing);self.zero.blockSignals(False)
            self.pipeline.data['editing_settings']=self.settings()
            self.excluded=set(data['excluded']);self.pipeline.data['editing_excluded']=sorted(self.excluded);self.pipeline.save();self.build()
        except Exception as exc:self.status.setText(str(exc))
