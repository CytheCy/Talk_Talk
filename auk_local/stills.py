"""Transcript storyboards and versioned image files, independent of audio rendering."""
import base64
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import uuid

from .edit_plan import included_in_edit
from .pipeline import Event
from .storyboard.direction import NO_TEXT, PEOPLE_STYLE
from .storyboard.provider import Connection, GenerationError
from .storyboard.text import parse_document


DEFAULT_IMAGE_MODEL = 'gpt-image-2'


def image_service_error(error, api_key, prompt):
    """Read bounded JSON diagnostics, without echoing credentials or the prompt."""
    hints = {400: 'Check the image model, size and quality in Settings → Stills.',
             401: 'Check the API key file in Settings → Stills.',
             403: 'Check image model access and account permissions.',
             404: 'Check the image model and service base URL.',
             429: 'Check billing, quota and rate limits before trying again.'}
    detail = ''
    try:
        raw = error.read(65537)
        if len(raw) <= 65536:
            result = json.loads(raw)
            info = result.get('error') if isinstance(result, dict) else None
            message = info.get('message') if isinstance(info, dict) else None
            if isinstance(message, str):
                for private in (api_key.strip(), prompt):
                    if private:
                        message = message.replace(private, '[redacted]')
                detail = ' '.join(message.split())[:1000]
    except (OSError, ValueError, TypeError):
        pass
    finally:
        error.close()
    parts = [f'Image service returned HTTP {error.code}.']
    if detail:
        parts.append(detail)
    parts.append(hints.get(error.code, 'Try again later.'))
    parts.append('Completed stills are saved.')
    return ' '.join(parts)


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


def stills_transcript(data):
    """Apply current word removals even before audio rendering, preserving IDs for video timing."""
    transcript = data.get('transcript')
    if not transcript:
        return transcript
    preset = data.get('editing_settings', {}).get('preset', 'Standard')
    excluded = set(data.get('editing_excluded', []))
    removed = set()
    for key in ('events', 'filler_events', 'pause_events'):
        for raw in data.get(key, []):
            if raw.get('action') != 'Remove' or not raw.get('word_ids'):
                continue
            if raw['source_id'] == transcript['source_id'] and included_in_edit(Event(**raw), preset, excluded):
                removed.update(raw['word_ids'])
    if not removed:
        return transcript
    return dict(transcript, words=[w for w in transcript['words'] if w['id'] not in removed])


def transcript_text(transcript):
    return ' '.join(word['text'].strip() for word in (transcript or {}).get('words', [])).strip()


def source_key(transcript):
    return hashlib.sha256(json.dumps([ (transcript or {}).get('source_id'),
                                     transcript_text(transcript)], ensure_ascii=False).encode()).hexdigest()


def prompt_key(source, settings):
    return hashlib.sha256(json.dumps([source, settings], sort_keys=True).encode()).hexdigest()


def still_sentences(transcript, state):
    """Keep original sentence IDs while displaying saved consecutive groups."""
    sentences = parse_document(transcript_text(transcript))
    groups = state.get('groups', {}).get(source_key(transcript), [])
    by_start = {group[0]: group for group in groups if group}
    result = []
    index = 0
    while index < len(sentences):
        first = sentences[index]
        ids = by_start.get(first.id, [first.id])
        members = sentences[index:index + len(ids)]
        if [s.id for s in members] != ids:
            raise ValueError('Saved stills must group consecutive sentences.')
        result.append(replace(first, text=' '.join(s.text for s in members)))
        index += len(ids)
    return result


def image_prompt(shot):
    return shot['prompt'].strip() + '\n\n' + PEOPLE_STYLE + '\n\n' + NO_TEXT


def image_exists(images, source, shot):
    return any(image['source'] == source and image['sentence_id'] == shot['sentence_id']
               and image.get('sentence_ids', [image['sentence_id']]) == shot.get('sentence_ids', [shot['sentence_id']])
               and image['prompt'] == image_prompt(shot) and Path(image['path']).is_file()
               for image in images)


def generate_image(shot, source, directory, api_key, model=DEFAULT_IMAGE_MODEL,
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
        raise GenerationError(image_service_error(exc, api_key, prompt)) from exc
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
                sentence_ids=shot.get('sentence_ids', [shot['sentence_id']]),
                path=str(path.resolve()), model=model, size=size, quality=quality,
                created=datetime.now(timezone.utc).isoformat(timespec='seconds'))
