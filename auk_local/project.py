"""Project folders and owned, non-overwriting source imports."""
from pathlib import Path
import shutil
import subprocess

from .pipeline import Pipeline, audio_info

PROJECT_FILE = 'pipeline.json'


def create_project(folder):
    folder = Path(folder).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / PROJECT_FILE
    if not path.exists():
        pipeline = Pipeline(path)
        pipeline.data['project'] = {'name': folder.name}
        pipeline.save()
    return path


def import_source(pipeline, source):
    source = Path(source).expanduser().resolve(strict=True)
    try:
        audio = audio_info(source)  # Reject invalid audio before changing state.
    except (subprocess.SubprocessError, KeyError, IndexError, ValueError) as exc:
        raise ValueError('The selected file could not be read as audio.') from exc
    folder = pipeline.path.parent
    if source.parent == folder:
        destination = source
    else:
        destination = folder / source.name
        number = 1
        while True:
            try:
                stream = destination.open('xb')
                break
            except FileExistsError:
                destination = folder / f'{source.stem}-{number}{source.suffix}'
                number += 1
        try:
            with stream, source.open('rb') as incoming:
                shutil.copyfileobj(incoming, stream)
            shutil.copystat(source, destination)
        except BaseException:
            destination.unlink(missing_ok=True)
            raise
    stat = destination.stat()
    audio.update(path=str(destination), stat=[stat.st_size, stat.st_mtime_ns, stat.st_ino])
    return audio
