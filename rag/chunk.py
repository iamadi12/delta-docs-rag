"""Turn the documentation pages into passages, one or more per heading."""
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

CORPUS = Path(__file__).parent.parent / "corpus"
MAX_WORDS = 220


@dataclass(frozen=True)
class Passage:
    id: str        # e.g. "delta-utility#Restore a Delta table to an earlier state/0"
    page: str
    heading: str
    title: str     # page title and every heading above the passage
    text: str


def clean(text: str) -> str:
    """Drop page layout tags. Code inside ``` fences is left alone."""
    parts = re.split(r"(```.*?```)", text, flags=re.S)
    for i in range(0, len(parts), 2):
        part = re.sub(r"^import .*$", "", parts[i], flags=re.M)
        part = re.sub(r"</?[A-Z][A-Za-z]*[^>]*>", "", part)
        parts[i] = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", part)
    return re.sub(r"\n\s*\n+", "\n\n", "".join(parts)).strip()


def split(text: str) -> list[str]:
    """Cut long sections between paragraphs, never inside a code block."""
    blocks = [b for b in re.split(r"(```.*?```)|\n\n", text, flags=re.S) if b and b.strip()]
    out, current, words = [], [], 0
    for block in blocks:
        n = len(block.split())
        if current and words + n > MAX_WORDS:
            out.append("\n\n".join(current))
            current, words = [], 0
        current.append(block.strip())
        words += n
    return out + (["\n\n".join(current)] if current else [])


def sections(raw: str):
    """Yield (heading path, body). A # inside a code block is not a heading."""
    path: list[str] = []
    body: list[str] = []
    in_code = False
    for line in raw.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
        match = None if in_code else re.match(r"^(#{2,4}) (.+)", line)
        if match:
            yield list(path), "\n".join(body)
            path = path[: len(match[1]) - 2] + [match[2].strip()]
            body = []
        else:
            body.append(line)
    yield list(path), "\n".join(body)


def load(folder: Path = CORPUS) -> list[Passage]:
    passages = []
    for file in sorted(folder.glob("*.mdx")):
        _, front, raw = file.read_text(encoding="utf-8").split("---", 2)
        seen = Counter()  # some pages repeat a heading such as "Example"
        page_title = re.search(r"title:\s*(.+)", front)[1].strip()
        for path, body in sections(raw):
            heading = path[-1] if path else page_title
            title = " > ".join([page_title, *path])
            for text in split(clean(body)):
                passages.append(Passage(f"{file.stem}#{heading}/{seen[heading]}", file.stem, heading, title, text))
                seen[heading] += 1
    return passages
