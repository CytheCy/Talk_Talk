"""Full-context planning, validated shot generation and resumable Markdown export."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from threading import Event
from typing import Callable

from .direction import (ANALYSIS_SCHEMA, ANALYSIS_TASK, DEFAULT_STYLE, NO_TEXT, PEOPLE_STYLE,
                        SHOT_SCHEMA, SHOT_TASK)
from .provider import Client, Connection, GenerationError
from .text import Sentence, parse_document

FORMAT_VERSION = 2


class Cancelled(GenerationError):
    pass


@dataclass(frozen=True)
class Options:
    style: str = DEFAULT_STYLE
    batch_size: int = 4


def atomic_write(path: Path, text: str):
    """Replace only after a complete write, on the same filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix="." + path.name, delete=False) as handle:
            temporary = handle.name
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)


def validate_analysis(value: dict):
    for field in ("title", "premise", "narrative_arc", "visual_style"):
        if not isinstance(value.get(field), str) or not value[field].strip():
            raise GenerationError(f"Production bible is missing {field}.")
    for field in ("recurring_elements", "context_notes"):
        if not isinstance(value.get(field), list) or not value[field] or not all(isinstance(v, str) and v.strip() for v in value[field]):
            raise GenerationError(f"Production bible needs a nonempty {field} list.")


def validate_shots(value: dict, sentences: list[Sentence]) -> list[dict]:
    shots = value.get("shots")
    if not isinstance(shots, list) or len(shots) != len(sentences):
        raise GenerationError("The model must return exactly one shot per requested sentence.")
    for shot, sentence in zip(shots, sentences):
        if not isinstance(shot, dict) or type(shot.get("sentence_id")) is not int or shot["sentence_id"] != sentence.id:
            raise GenerationError("The model skipped, duplicated or reordered a sentence ID.")
        for field in ("intent", "prompt", "continuity", "animation"):
            if not isinstance(shot.get(field), str) or not shot[field].strip():
                raise GenerationError(f"Shot {sentence.id} is missing {field}.")
        if len(shot["prompt"].split()) < 90:
            raise GenerationError(f"Shot {sentence.id} is too brief; provide a fully developed illustration prompt.")
    return shots


def markdown(state: dict, sentences: list[Sentence], complete: bool) -> str:
    bible = state["analysis"]
    lines = [f"# {bible['title']}", "", "Illustration prompts for review. No images have been generated.", "",
             f"**Status:** {'Complete' if complete else 'In progress'} · {len(state['shots'])}/{len(sentences)} sentences", "",
             f"**Model:** {state['provider']} / {state['model']}", "",
             f"**Created:** {state['created']}", "", "## Production bible", "",
             "### Premise and context", "", bible["premise"], "", "### Narrative arc", "", bible["narrative_arc"], "",
             "### Art direction", "", state["style"], "", bible["visual_style"], "",
             "### Recurring designs", ""]
    lines.extend("- " + value for value in bible["recurring_elements"])
    lines += ["", "### Context and interpretation notes", ""]
    lines.extend("- " + value for value in bible["context_notes"])
    lines += ["", "### Constraint for every image", "", PEOPLE_STYLE, "", NO_TEXT, "", "---", ""]
    for shot in state["shots"]:
        sentence = next(s for s in sentences if s.id == shot['sentence_id'])
        lines += [f"## Shot {sentence.id:03d} · {sentence.section}", "", "**Source sentence**", "",
                  "> " + sentence.text, "", "**Visual explanation**", "", shot["intent"], "",
                  "**Text-to-image prompt — copy this entire block**", "",
                  shot["prompt"].strip() + "\n\n" + PEOPLE_STYLE + "\n\n" + NO_TEXT, "",
                  "**Continuity**", "", shot["continuity"], "", "**Animation cue**", "", shot["animation"], "", "---", ""]
    return "\n".join(lines)


def generate(source: str, output: Path, connection: Connection, options: Options = Options(),
             progress: Callable[[str, int, int], None] = lambda *_: None,
             cancel: Event | None = None, resume: bool = True, client=None,
             sentences: list[Sentence] | None = None) -> dict:
    sentences = parse_document(source) if sentences is None else sentences
    if not sentences:
        raise GenerationError("Enter prose containing at least one sentence.")
    if len(source) > 100_000:
        raise GenerationError("This version accepts up to 100,000 characters. Split a longer work into chapters.")
    if not 1 <= options.batch_size <= 8:
        raise GenerationError("Batch size must be between 1 and 8.")
    if not options.style.strip():
        raise GenerationError("Enter an art direction.")
    output = Path(output).expanduser().resolve()
    if output.suffix.lower() != ".md":
        raise GenerationError("Choose an output filename ending in .md.")
    checkpoint = output.with_suffix(".checkpoint.json")
    partial = output.with_suffix(".partial.md")
    identity = {"version": FORMAT_VERSION, "source": source, "options": asdict(options),
                "provider": connection.provider, "model": connection.model, "endpoint": connection.endpoint}
    if sentences != parse_document(source):
        identity['sentence_map'] = [s.to_dict() for s in sentences]
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cancel = cancel or Event()

    def check_cancel():
        if cancel.is_set():
            raise Cancelled("Stopped. Completed batches are saved; generate again to resume.")

    def save():
        atomic_write(checkpoint, json.dumps(state, ensure_ascii=False, indent=2) + "\n")
        atomic_write(partial, markdown(state, sentences, False))

    def ask(task, data, schema, name, validate):
        for attempt in range(2):
            check_cancel()
            # Transport failures are not retried automatically to avoid hidden charges.
            result = client.generate(task, data, schema, name)
            try:
                validated = validate(result)
                return result if validated is None else validated
            except GenerationError as exc:
                if attempt:
                    raise
                progress("Repairing incomplete model output…", len(state["shots"]), len(sentences))
                data = {**data, "correction_required": str(exc)}
        raise AssertionError("unreachable")

    state = {"fingerprint": fingerprint, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
             "provider": connection.provider, "model": connection.model, "endpoint": connection.endpoint,
             "style": options.style,
             "analysis": None, "shots": []}
    if resume and checkpoint.exists():
        try:
            cached = json.loads(checkpoint.read_text(encoding="utf-8"))
            if cached.get("fingerprint") == fingerprint:
                validate_analysis(cached["analysis"])
                validate_shots({"shots": cached["shots"]}, sentences[:len(cached["shots"])])
                state = cached
        except (OSError, ValueError, TypeError, KeyError, AttributeError, GenerationError) as exc:
            raise GenerationError("The saved checkpoint is invalid. Choose a new output filename or start a fresh run.") from exc
    check_cancel()
    client = client or Client(connection)
    reference = {"full_document": source, "sentence_map": [s.to_dict() for s in sentences],
                 "user_art_direction": options.style, "mandatory_image_constraint": NO_TEXT,
                 "mandatory_people_constraint": PEOPLE_STYLE}
    if state["analysis"] is None:
        progress("Analyzing the full document and planning visual continuity…", 0, len(sentences))
        state["analysis"] = ask(ANALYSIS_TASK, reference, ANALYSIS_SCHEMA, "production_bible", validate_analysis)
        save()
    else:
        progress("Resuming saved production bible and completed shots…", len(state["shots"]), len(sentences))
    for start in range(len(state["shots"]), len(sentences), options.batch_size):
        check_cancel()
        batch = sentences[start:start + options.batch_size]
        progress(f"Writing shots {batch[0].id}–{batch[-1].id} with full document context…", start, len(sentences))
        data = {**reference, "production_bible": state["analysis"],
                "requested_sentences": [s.to_dict() for s in batch],
                "preceding_shots": state["shots"][-2:]}
        shots = ask(SHOT_TASK, data, SHOT_SCHEMA, "illustration_shots", lambda value: validate_shots(value, batch))
        state["shots"].extend(shots)
        save()
        progress("Saved completed shots…", len(state["shots"]), len(sentences))
    check_cancel()
    atomic_write(output, markdown(state, sentences, True))
    partial.unlink(missing_ok=True)
    progress(f"Saved {len(sentences)} prompts to {output.name}", len(sentences), len(sentences))
    return state
