"""JSON-lines subprocess API. Only explicit install accesses the network."""
from dataclasses import asdict
from pathlib import Path
import csv
import json
import os
import subprocess
import sys
import signal
import tempfile
import urllib.request
from .pipeline import audio_info, fingerprint, atomic_json, CATEGORIES

MODEL_FILES = {
    'yamnet.tflite': ('https://storage.googleapis.com/audioset/yamnet.tflite', 'e193da5676a2fdb7a3702c10fba62aa27d76f64e4534467443811c1a2ff1667d'),
    'yamnet_class_map.csv': ('https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv', 'cdf24d193e196d9e95912a2667051ae203e92a2ba09449218ccb40ef787c6df2'),
}


def model_dir():
    return Path(os.environ.get('XDG_CACHE_HOME', str(Path.home()/'.cache'))) / 'auk-local/yamnet'


def emit(**value):
    print(json.dumps(value), flush=True)


def verify_models():
    for name, (_, digest) in MODEL_FILES.items():
        path = model_dir()/name
        if not path.is_file() or fingerprint(path) != digest:
            raise ValueError('Missing or corrupt YAMNet model. Click Install / Verify Model or run scripts/setup_detection.sh.')
    with (model_dir()/'yamnet_class_map.csv').open() as stream:
        labels = list(csv.DictReader(stream))
    expected = {42:'Cough',45:'Sniff',44:'Sneeze',43:'Throat clearing',36:'Breathing',39:'Gasp',40:'Pant',37:'Wheeze',41:'Snort',53:'Burping, eructation',34:'Grunt',33:'Groan'}
    if len(labels) != 521 or any(labels[i]['display_name'] != label for i,label in expected.items()):
        raise ValueError('Unexpected model class map.')


def install():
    model_dir().mkdir(parents=True, exist_ok=True)
    for name, (url, digest) in MODEL_FILES.items():
        target = model_dir()/name
        if target.exists() and fingerprint(target) == digest:
            continue
        emit(message='Downloading ' + name)
        part = target.with_suffix('.part')
        try:
            with urllib.request.urlopen(url, timeout=60) as response, part.open('wb') as out:
                while block := response.read(1024*1024):
                    out.write(block)
            if fingerprint(part) != digest:
                raise ValueError('Model integrity check failed: ' + name)
            part.replace(target)
        finally:
            part.unlink(missing_ok=True)
    verify_models()
    emit(message='YAMNet installed and verified. Offline detection is ready.')


def review_message(count, windows, settings):
    if not settings.categories:
        return 'No sound categories selected. Choose categories in Settings → Unwanted Sounds.'
    message = f"{count} {'event' if count == 1 else 'events'} ready for review."
    if not count:
        message = 'No events matched. Check categories and sensitivity in Settings → Unwanted Sounds.'
    if 'Breathing' not in settings.categories:
        cutoff = settings.thresholds['Breathing'] / settings.sensitivity
        if any(w['scores'][str(CATEGORIES['Breathing'])] >= cutoff for w in windows):
            message += ' Possible breathing was excluded. Enable Breathing in Settings → Unwanted Sounds to check it.'
    return message


def run(command, source, output, settings_path=None):
    import numpy as np
    import soundfile as sf
    from .detection import DetectionSettings, YamnetDetector, refine_events
    info = audio_info(source)
    if command == 'inspect':
        # Decode bounded blocks; retain at most 12,000 min/max pairs.
        peaks = []
        block_size = max(1, int(info['sample_rate'] * info['duration'] / 12000))
        proc = subprocess.Popen(['ffmpeg','-v','error','-i',source,'-vn','-ac','1','-f','f32le','-'], stdout=subprocess.PIPE)
        try:
            while raw := proc.stdout.read(block_size*4):
                a = np.frombuffer(raw, dtype='<f4')
                peaks.append([float(a.min()),float(a.max())])
            if proc.wait():
                raise ValueError('Audio preview decoding failed.')
        finally:
            proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        atomic_json(output, {'audio': info, 'peaks': peaks})
        return
    verify_models()
    settings = DetectionSettings(**json.loads(Path(settings_path).read_text()))
    settings.validate()
    detector = YamnetDetector(model_dir()/'yamnet.tflite')
    with tempfile.TemporaryDirectory(prefix='auk-analysis-') as tmp:
        analysis = Path(tmp)/'mono.wav'
        emit(progress=0, message='Preparing temporary 16 kHz mono analysis audio…')
        subprocess.run(['ffmpeg','-v','error','-y','-i',source,'-vn','-ac','1','-ar','16000','-c:a','pcm_f32le',str(analysis)], check=True)
        energy, crossings, windows = [], [], []
        with sf.SoundFile(analysis) as audio:
            for block in audio.blocks(blocksize=160, dtype='float32'):
                energy.append(float(np.sqrt(np.mean(block**2))))
                crossings.append(float(np.mean(np.diff(np.signbit(block)))))
            count = len(audio)
            for offset in range(0, count, 3840):
                audio.seek(offset)
                samples = audio.read(detector.window_samples, dtype='float32')
                scores = detector.classify(np.pad(samples, (0, detector.window_samples-len(samples))))
                windows.append({'start': offset/16000, 'end': min(count, offset+detector.window_samples)/16000,
                    'scores': {str(i): float(scores[i]) for i in CATEGORIES.values()},
                    'speech': float(max(scores[:6].max(), scores[12]))})
                if len(windows) % 20 == 0:
                    emit(progress=round(100*offset/count), message='Classifying overlapping windows…')
        events = refine_events(windows, energy, crossings, info['duration'], info['id'], settings)
        if fingerprint(source) != info['id']:
            raise ValueError('Input changed during analysis; results discarded.')
        atomic_json(output, {'audio': info, 'events': [asdict(e) for e in events], 'windows': windows,
            'settings': asdict(settings), 'model': detector.version})
        emit(progress=100, message=review_message(len(events), windows, settings))


def main():
    def terminate(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, terminate)
    try:
        if sys.argv[1] == 'install':
            install()
        else:
            run(*sys.argv[1:])
    except KeyboardInterrupt:
        emit(message='Cancelled')
        return 130
    except Exception as exc:
        emit(error=str(exc))
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
