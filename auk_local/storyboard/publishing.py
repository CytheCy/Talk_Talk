"""Validated, copy-ready video titles and description from the prompt model."""

from .direction import STRING, obj
from .provider import Client, Connection, GenerationError


SCHEMA = obj({
    'titles': {'type': 'array', 'items': STRING, 'minItems': 5, 'maxItems': 5},
    'about': STRING,
})

TASK = """Write posting copy for the narrated video in the reference data.
Return five distinct, engaging title options that accurately reflect its content.
Also write an About description. There is no required word count.
Write one natural prose paragraph ready to paste into an online
video description. Describe the video's subject and appeal without inventing
facts, links, credits or claims. Preserve hypothetical premises and caveats.
Do not include headings, lists, hashtags or word counts inside the About text.
These are posting titles and prose, not illustration prompts."""


def validate_copy(value):
    titles = value.get('titles')
    if (not isinstance(titles, list) or len(titles) != 5 or
            not all(isinstance(t, str) and t.strip() and '\n' not in t.strip()
                    and '\r' not in t.strip() for t in titles)):
        raise GenerationError('Posting copy must contain exactly five nonempty title options.')
    titles = [t.strip() for t in titles]
    if len({t.casefold() for t in titles}) != 5:
        raise GenerationError('The five title options must be distinct.')
    about = value.get('about')
    if not isinstance(about, str) or not about.strip():
        raise GenerationError('The About paragraph must contain nonempty text.')
    return dict(titles=titles, about=' '.join(about.split()))


def generate_copy(narration, connection: Connection | None = None, *, client=None,
                  check_cancel=lambda: None, progress=lambda message: None):
    check_cancel()
    client = client or Client(connection or Connection())
    data = {'video_narration': narration}
    for attempt in range(2):
        check_cancel()
        progress('Writing five title options and an About paragraph…')
        result = client.generate(TASK, data, SCHEMA, 'video_posting_copy')
        check_cancel()
        try:
            copy = validate_copy(result)
            lines = ['Title options', '']
            lines += [f'{i}. {title}' for i, title in enumerate(copy['titles'], 1)]
            return '\n'.join(lines + ['', 'About', '', copy['about'], ''])
        except GenerationError as exc:
            if attempt:
                raise
            data = {**data, 'previous_output': result, 'correction_required': str(exc)}
            progress('Correcting title options or About text…')
