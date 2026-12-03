"""Small, deterministic English prose segmenter; no downloaded language models."""

from dataclasses import asdict, dataclass
import re


@dataclass(frozen=True)
class Sentence:
    id: int
    section: str
    paragraph: int
    text: str

    def to_dict(self):
        return asdict(self)


def plain(text: str) -> str:
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"(\*\*|__|`)", "", text)
    return text.strip()


def split_sentences(paragraph: str) -> list[str]:
    """Preserve prose, decimals, initials and common English abbreviations.

    This is a heuristic, with a visible sentence preview in the UI. Ambiguous
    abbreviations and languages without English punctuation may need editing.
    """
    paragraph = re.sub(r"\s+", " ", plain(paragraph)).strip()
    pieces, start = [], 0
    for match in re.finditer(r'''[.!?]+["'”’\)\]]*(?=\s|$)''', paragraph):
        punctuation = match.group()
        prefix = paragraph[:match.start()]
        token = re.search(r"([\w.]+)$", prefix)
        word = token.group(1) if token else ""
        if punctuation.startswith("."):
            if word.lower() in {"mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "e.g", "i.e"}:
                continue
            if re.fullmatch(r"[A-Z]", word) or re.fullmatch(r"(?:[A-Za-z]\.)+[A-Za-z]", word):
                continue
        piece = paragraph[start:match.end()].strip()
        if piece:
            pieces.append(piece)
        start = match.end()
    if paragraph[start:].strip():
        pieces.append(paragraph[start:].strip())
    return pieces


def parse_document(text: str) -> list[Sentence]:
    section, paragraph, pending, sentences = "Introduction", 0, [], []
    in_code = False

    def flush():
        nonlocal paragraph
        if pending:
            paragraph += 1
            for sentence in split_sentences(" ".join(pending)):
                sentences.append(Sentence(len(sentences) + 1, section, paragraph, sentence))
            pending.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            flush()
            in_code = not in_code
            continue
        if in_code:
            continue
        heading = re.match(r"^#{1,6}\s+(.+)$", stripped)
        if heading:
            flush()
            section = plain(heading.group(1)).rstrip("# ")
        elif not stripped or re.fullmatch(r"[-*_]{3,}", stripped):
            flush()
        else:
            pending.append(re.sub(r"^(?:>\s*|[-*+]\s+|\d+[.)]\s+)", "", stripped))
    flush()
    return sentences
