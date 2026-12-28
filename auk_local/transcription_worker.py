"""Isolated offline speech worker. Network access only during explicit installation."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request
from .pipeline import atomic_json, audio_info, fingerprint
from .transcription import parse_words, owned_words, validate_transcript, merge_blocks

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT/'config/transcription-models.json').read_text())


def emit(**data):
    print(json.dumps(data),flush=True)


def cache_root():
    return Path(os.environ.get('XDG_CACHE_HOME',str(Path.home()/'.cache')))/'auk-local/crisperwhisper'


def model_files_present(settings):
    """Cheap GUI preflight. The worker verifies hashes before inference."""
    size = settings['model']
    directory = cache_root()/size
    files = [directory/name for name in MANIFEST[size]['files']]
    if settings['backend'] == 'ct2':
        files.extend([directory/'ct2-integrity.json', directory/'ct2-int8'/'model.bin'])
    if settings.get('timing') == 'forced_aligner':
        from . import alignment_provider as alignment
        files.extend(alignment.root()/key/name for key, meta in alignment.MANIFEST.items()
                     for name in meta['files'])
    return all(path.is_file() for path in files)


def verify(size, converted=False):
    directory=cache_root()/size
    for name, meta in MANIFEST[size]['files'].items():
        path=directory/name
        if not path.exists() or path.stat().st_size != meta['size']:
            raise ValueError('Missing transcription model; Install / Verify Model first.')
        if meta['sha256']:
            valid=fingerprint(path)==meta['sha256']
        else:
            data=path.read_bytes()
            valid=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==meta['git_sha1']
        if not valid:
            raise ValueError('Corrupt transcription model: '+name)
    if converted:
        hashes=json.loads((directory/'ct2-integrity.json').read_text())
        for name,digest in hashes.items():
            if fingerprint(directory/'ct2-int8'/name)!=digest:
                raise ValueError('Corrupt converted transcription model: '+name)
    return directory


def install(size='small'):
    directory=cache_root()/size
    directory.mkdir(parents=True,exist_ok=True)
    meta=MANIFEST[size]
    for name,entry in meta['files'].items():
        path=directory/name
        if path.exists() and path.stat().st_size==entry['size']:
            continue
        emit(message='Downloading '+size+'/'+name)
        part=path.with_suffix('.part')
        try:
            with urllib.request.urlopen(f"https://huggingface.co/{meta['repo']}/resolve/{meta['revision']}/{name}",timeout=120) as response, part.open('wb') as out:
                while block:=response.read(1024*1024):
                    out.write(block)
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
    verify(size)
    # The official specialized converter retains CrisperWhisper's tokenizer and timing heads.
    from crisperwhisper.converter import ensure_ct2_model
    converted=ensure_ct2_model(str(directory),quantization='int8',cache_dir=cache_root()/'conversion')
    import shutil
    target=directory/'ct2-int8'
    if not (target/'model.bin').is_file() or not (directory/'ct2-integrity.json').is_file():
        # An interrupted setup may have left a partially copied directory.
        shutil.copytree(converted,target,dirs_exist_ok=True)
    atomic_json(directory/'ct2-integrity.json',{p.name:fingerprint(p) for p in target.iterdir() if p.is_file()})
    atomic_json(directory/'provenance.json',{**meta,'download_sha256':{n:fingerprint(directory/n) for n in meta['files']},'conversion':'crisperwhisper 2.1.0 / ctranslate2-crisperwhisper 4.7.1.post4 / int8'})
    verify(size,True)
    emit(message=size+' installed and integrity verified; offline CPU transcription ready.')


class CrisperProvider:
    def transcribe(self, source, settings, progress=emit, checkpoint=None):
        import soundfile as sf
        import torch
        from crisperwhisper import CrisperWhisperModel
        size=settings.get('model','small')
        backend=settings.get('backend','ct2')
        if size not in MANIFEST or backend not in ('ct2','transformers'):
            raise ValueError('Unsupported local transcription configuration.')
        torch.set_num_threads(4)
        model_path=verify(size,backend=='ct2')
        if backend=='ct2':
            model_path=model_path/'ct2-int8'
        os.environ['HF_HUB_OFFLINE']='1'
        os.environ['TRANSFORMERS_OFFLINE']='1'
        started=time.monotonic()
        progress(message='Loading '+size+' on CPU ('+backend+')…',progress=0)
        timing=settings.get('timing','attention')
        aligner=None
        if timing=='forced_aligner':
            if settings.get('language','en')!='en':raise ValueError('Forced alignment currently supports English only.')
            from .alignment_provider import load
            aligner=load()
        model=CrisperWhisperModel(str(model_path),backend=backend,device='cpu',compute_type='int8' if backend=='ct2' else 'float32',forced_aligner=aligner)
        key={'source_id':source['id'],'settings':settings,'revision':MANIFEST[size]['revision']}
        state={'key':key,'blocks':[]}
        if checkpoint and Path(checkpoint).exists():
            saved=json.loads(Path(checkpoint).read_text())
            if saved.get('key')==key:
                state=saved
        # Bounded decoding. Each block uses upstream continuation with overlap-aware
        # word timing internally; a 4 s overlap also protects checkpoint boundaries.
        with tempfile.TemporaryDirectory(prefix='auk-transcribe-') as tmp:
            wav=Path(tmp)/'analysis.wav'
            subprocess.run(['ffmpeg','-v','error','-y','-i',source['path'],'-vn','-ac','1','-ar','16000','-c:a','pcm_f32le',str(wav)],check=True)
            with sf.SoundFile(wav) as audio:
                total=len(audio)
                step=120*16000
                for index,offset in enumerate(range(0,total,step)):
                    if index<len(state['blocks']):
                        continue
                    begin=max(0,offset-2*16000)
                    end=min(total,offset+step+2*16000)
                    audio.seek(begin)
                    samples=audio.read(end-begin,dtype='float32')
                    result=model.transcribe(samples,sr=16000,language=settings.get('language','en'),mode='verbatim',
                        word_timestamps=True,word_confidence=True,longform_strategy='continuation',timing_method=timing)
                    words=parse_words(result.words,source,MANIFEST[size]['repo'],MANIFEST[size]['revision'],index,begin/16000)
                    words=owned_words(words,offset/16000,min(total,offset+step)/16000,end==total)
                    state['blocks'].append({'words':words,'verbatim_text':result.text})
                    if checkpoint:
                        atomic_json(checkpoint,state)
                    progress(progress=round(100*min(total,offset+step)/total),message=f'Transcribed {min(total,offset+step)/16000:.1f} / {total/16000:.1f} seconds; checkpoint saved.')
        words=merge_blocks(state['blocks'])
        data=dict(version=1,source_id=source['id'],words=words,text=' '.join(w['text'] for w in words),
            blocks=state['blocks'],settings=settings,model=MANIFEST[size],metrics=dict(audio_seconds=source['duration'],
            processing_seconds=time.monotonic()-started,backend=backend,device='cpu',quantization='int8' if backend=='ct2' else 'float32',
            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
        data['metrics']['real_time_factor']=data['metrics']['processing_seconds']/source['duration']
        validate_transcript(data,source)
        return data


def main():
    os.environ.setdefault('OMP_NUM_THREADS','4')
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        command=sys.argv[1]
        if command=='install':
            install(sys.argv[2] if len(sys.argv)>2 else 'small')
            if 'forced_aligner' in sys.argv[3:]:
                from .alignment_provider import install as install_alignment
                install_alignment(emit)
        elif command=='inspect':
            from .detection_worker import run
            run(*sys.argv[1:])
        elif command=='preview':
            from .preview import render_preview
            from .pipeline import Event
            data=json.loads(Path(sys.argv[2]).read_text())
            render_preview(data['source'],Event(**data['event']),sys.argv[3])
            emit(message='Temporary preview ready.')
        elif command=='transcribe':
            source=audio_info(sys.argv[2]);settings=json.loads(Path(sys.argv[4]).read_text())
            data=CrisperProvider().transcribe(source,settings,emit,sys.argv[3]+'.checkpoint.json')
            if fingerprint(sys.argv[2])!=source['id']:
                raise ValueError('Source changed during transcription; results discarded.')
            atomic_json(sys.argv[3],data)
        else:
            raise ValueError('Unknown transcription command.')
        return 0
    except KeyboardInterrupt:
        emit(message='Cancelled; completed transcription blocks retained.')
        return 130
    except Exception as exc:
        emit(error=str(exc))
        return 1


if __name__=='__main__':
    sys.exit(main())
