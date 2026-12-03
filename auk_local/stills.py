"""Transcript storyboards and versioned image files, independent of audio rendering."""
import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import uuid

from .storyboard.direction import NO_TEXT, PEOPLE_STYLE
from .storyboard.provider import Connection, GenerationError


def read_api_key(filename):
    """Load credentials at request time; persist only the configured file path."""
    if not filename.strip():
        return os.environ.get('OPENAI_API_KEY', '').strip()
    try:
        with Path(filename).expanduser().open(encoding='utf-8-sig') as stream:
            key = stream.read(65537).strip()
    except (OSError, ValueError, UnicodeError) as exc:
        raise ValueError('Cannot read the API key file. Choose a readable text file in Settings → Stills.') from exc
    if not key or len(key) > 65536 or any(char.isspace() for char in key):
        raise ValueError('The API key file must contain only one API key, with no other text.')
    return key


def transcript_text(transcript):
    return ' '.join(word['text'].strip() for word in (transcript or {}).get('words', [])).strip()


def source_key(transcript):
    return hashlib.sha256(json.dumps([ (transcript or {}).get('source_id'),
                                     transcript_text(transcript)], ensure_ascii=False).encode()).hexdigest()


def prompt_key(source, settings):
    return hashlib.sha256(json.dumps([source, settings], sort_keys=True).encode()).hexdigest()


def image_prompt(shot):
    return shot['prompt'].strip() + '\n\n' + PEOPLE_STYLE + '\n\n' + NO_TEXT


def image_exists(images, source, shot):
    return any(image['source'] == source and image['sentence_id'] == shot['sentence_id']
               and image['prompt'] == image_prompt(shot) and Path(image['path']).is_file()
               for image in images)


def generate_image(shot, source, directory, api_key, model='gpt-image-1.5',
                   endpoint='https://api.openai.com/v1', size='1536x1024', quality='medium'):
    """Use the Images API; keep credentials in memory and retain every version."""
    Connection(api_key=api_key, model=model, endpoint=endpoint).validate()
    prompt = image_prompt(shot)
    body = dict(model=model, prompt=prompt, n=1, size=size, quality=quality, output_format='png')
    request = Request(endpoint.rstrip('/') + '/images/generations',
                      data=json.dumps(body).encode(), method='POST',
                      headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + api_key.strip()})
    try:
        with urlopen(request, timeout=300) as response:
            result = json.load(response)
        data = base64.b64decode(result['data'][0]['b64_json'], validate=True)
        if not data.startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError('Not PNG')
    except HTTPError as exc:
        exc.close()
        raise GenerationError(f'Image service returned HTTP {exc.code}. Check API key, model access, quota and image settings.') from exc
    except (URLError, TimeoutError, socket.timeout, OSError) as exc:
        raise GenerationError('Image service could not be reached or timed out. Completed stills are saved.') from exc
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        raise GenerationError('Image service did not return a valid base64 PNG image.') from exc
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"still-{shot['sentence_id']:04d}-{uuid.uuid4().hex}.png"
    temporary = path.with_suffix('.tmp')
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return dict(source=source, sentence_id=shot['sentence_id'], prompt=prompt,
                path=str(path.resolve()), model=model, size=size, quality=quality,
                created=datetime.now(timezone.utc).isoformat(timespec='seconds'))
