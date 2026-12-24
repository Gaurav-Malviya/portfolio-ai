"""Section 2: split the CV and source files into chunks for retrieval."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

CHUNK_LINES = 60        # target size of a code chunk, in lines
CHUNK_OVERLAP = 10      # lines repeated between windows of a long function
MAX_PROSE_CHARS = 1000  # target size of a CV/README/PDF chunk, in characters


# ---------------------------------------------------------------- data model
@dataclass
class Chunk:
    text: str                                  # what gets embedded and shown to the LLM
    meta: dict = field(default_factory=dict)   # where it came from (for filters + citations)

    @property
    def id(self) -> str:                       # stable id -> re-indexing overwrites, never duplicates
        m = self.meta
        return f"{m['project']}::{m['path']}::{m.get('start_line', 0)}"


# ----------------------------------------------------------- safety filters
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build",
             ".next", ".idea", ".vscode", "data", ".pytest_cache", "__MACOSX", ".mvn", "target",
             ".ipynb_checkpoints"}
SECRET_FILES = re.compile(r"^\.env.*|.*\.(pem|key|p12)$|id_rsa.*|.*secret.*|.*credential.*|"
                          r".*lock\.(json|yaml)$|yarn\.lock$|poetry\.lock$", re.I)
SECRET_VALUES = re.compile(
    r"gsk_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_\-]{20,}|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}"
    r"|(?i:(api[_-]?key|secret|password|token)\s*[:=]\s*['\"][^'\"]{8,}['\"])")


def should_skip(rel_path: Path) -> bool:
    return any(part in SKIP_DIRS for part in rel_path.parts) or bool(SECRET_FILES.match(rel_path.name))


def redact(text: str) -> str:
    return SECRET_VALUES.sub("[REDACTED]", text)


# In config files (key=value, no quotes) the value after a password-like key is a secret.
CONFIG_EXT = {".properties", ".ini", ".cfg", ".conf", ".env.example"}
CONFIG_SECRET = re.compile(
    r"(?im)^(\s*[\w.\-]*(?:password|passwd|pwd|secret|token|api[._-]?key|private[._-]?key)[\w.\-]*\s*[=:]\s*)\S.*$")


def redact_config(text: str) -> str:
    """spring.datasource.password=hunter2  ->  spring.datasource.password=[REDACTED]"""
    return CONFIG_SECRET.sub(r"\1[REDACTED]", text)


def clean_text(text: str) -> str:
    """Fix text that would break storage or matching.
    NFKC turns look-alike characters into plain ones (ﬁ -> fi, 𝑤 -> w); PDF math symbols
    that can't be decoded ("lone surrogates") become '?' instead of crashing the database."""
    text = unicodedata.normalize("NFKC", text)
    return text.encode("utf-8", "replace").decode("utf-8")


# ------------------------------------------------------- prose (CV, READMEs)
def chunk_markdown(text: str, meta: dict) -> list[Chunk]:
    """Split at headings. Each chunk starts with its heading path, e.g.
    'Work Experience > Systems Engineer | Infosys', so it makes sense on its own."""
    chunks: list[Chunk] = []
    trail: list[tuple[int, str]] = []   # (level, title) of the headings above the current line
    buf: list[str] = []
    start = 1

    def flush(end_line: int):
        body = "\n".join(buf).strip()
        if body:
            header = " > ".join(title for _, title in trail)
            chunks.append(Chunk(f"[{header}]\n{body}" if header else body,
                                {**meta, "section": header, "start_line": start, "end_line": end_line}))

    size = 0
    for i, line in enumerate(text.splitlines(), 1):
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        # Too big? Prefer to cut at a blank line or after a full sentence; force a cut at 1.5x.
        at_break = line.strip() == "" or (buf and buf[-1].rstrip().endswith((".", ":")))
        too_big = (size > MAX_PROSE_CHARS and at_break) or size > MAX_PROSE_CHARS * 1.5
        if m or too_big:
            flush(i - 1)
            buf, start, size = [], i, 0
            if m:
                level = len(m.group(1))
                while trail and trail[-1][0] >= level:   # close headings at this level or deeper
                    trail.pop()
                trail.append((level, m.group(2).strip()))
                continue
        buf.append(line)
        size += len(line) + 1
    flush(len(text.splitlines()))
    return chunks


# -------------------------------------------------------------------- code
# A line that starts a new top-level unit (function, class, component...).
BOUNDARY = re.compile(
    r"^(?:(?:async\s+)?def\s|class\s|@\w"                                     # Python
    r"|(?:export\s+)?(?:default\s+)?(?:async\s+)?function[\s*]"               # JS/TS
    r"|(?:export\s+)?(?:const|let)\s+\w+\s*=\s*(?:async\s*)?\(.*\)\s*=>"      # arrow functions
    r"|(?:export\s+)?(?:abstract\s+)?(?:class|interface|type|enum)\s"         # TS/Java
    r"|(?:public|private|protected|func|fn|impl|struct)\b)"                   # Java/Go/Rust
)


def chunk_code(text: str, meta: dict, line_offset: int = 0, label: str = "") -> list[Chunk]:
    """line_offset/label let notebooks number lines across cells and name the section."""
    lines = text.splitlines()
    if not lines:
        return []
    # 1. Where does each unit start? Line 0 always starts the file's first unit.
    starts = [0] + [i for i, ln in enumerate(lines) if i > 0 and BOUNDARY.match(ln)]
    units = list(zip(starts, starts[1:] + [len(lines)]))          # (start, end) pairs

    chunks: list[Chunk] = []

    def emit(s: int, e: int):
        body = "\n".join(lines[s:e]).strip()
        if body:
            a, b = s + 1 + line_offset, e + line_offset
            header = f"# File: {meta['path']}{' · ' + label if label else ''} (lines {a}-{b})"
            chunks.append(Chunk(f"{header}\n{body}", {**meta, "start_line": a, "end_line": b}))

    # 2. Pack small units together; slice huge ones into overlapping windows.
    cur_s = cur_e = None
    for s, e in units:
        if e - s > CHUNK_LINES * 1.5:                    # one unit is too long by itself
            if cur_s is not None:
                emit(cur_s, cur_e)
                cur_s = None
            step = CHUNK_LINES - CHUNK_OVERLAP
            for w in range(s, e, step):
                emit(w, min(w + CHUNK_LINES, e))
                if w + CHUNK_LINES >= e:
                    break
        elif cur_s is None:
            cur_s, cur_e = s, e                          # start a new pack
        elif e - cur_s <= CHUNK_LINES:
            cur_e = e                                    # unit fits: add it to the pack
        else:
            emit(cur_s, cur_e)                           # pack full: emit, start again
            cur_s, cur_e = s, e
    if cur_s is not None:
        emit(cur_s, cur_e)
    return chunks


# ---------------------------------------------------------------- notebooks
NOISE = re.compile(r"^\s*(!|%|from google\.colab|drive\.mount)")   # pip installs, magics, Colab mounts


def chunk_notebook(path: Path, meta: dict) -> list[Chunk]:
    """Code cells -> code chunks. Markdown cells name the section the code below belongs to.
    Outputs are ignored (logs and warnings are noise, and can be huge)."""
    import json
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    chunks: list[Chunk] = []
    section, offset = "", 0
    for i, cell in enumerate(cells):
        src = clean_text("".join(cell.get("source", [])))
        if cell["cell_type"] == "markdown":
            first = src.strip().splitlines()[0] if src.strip() else ""
            section = first.lstrip("#").strip() or section
            prose = src.strip()
            if len(prose.splitlines()) > 1:          # real explanation, not just a title
                for c in chunk_markdown(prose, {**meta, "section": section, "cell": i}):
                    c.meta["start_line"] += offset        # number lines across the whole notebook
                    c.meta["end_line"] += offset
                    chunks.append(c)
        elif cell["cell_type"] == "code":
            code = "\n".join("" if NOISE.match(ln) else ln for ln in src.splitlines())
            if code.strip():
                label = f"cell {i}" + (f" · {section}" if section else "")
                chunks += chunk_code(redact(code), {**meta, "section": section, "cell": i},
                                     line_offset=offset, label=label)
        offset += len(src.splitlines())               # global line numbers -> unique chunk ids
    return chunks


# --------------------------------------------------------------------- PDFs
# Numbered headings such as "Chapter 6: Results", "6.2 FL EfficientNet-B7 ...", "4.3.2.1 Overall Performance".
PDF_HEADING = re.compile(r"^(Chapter\s+\d+:?\s*\S.{0,90}|\d+\.\d+(?:\.\d+)*:?\s+[A-Z][^%]{2,90}"
                         r"|Abstract|Keywords|Acknowledge?ment|References|Conclusion)$")


def chunk_pdf(path: Path, meta: dict, skip_pages: set[int] = frozenset()) -> list[Chunk]:
    """Rebuild headings from a PDF's text, then reuse chunk_markdown.
    Keeps page numbers so answers can cite 'page 37'."""
    from pypdf import PdfReader
    md_lines: list[str] = []
    page_of_line: list[int] = []
    for pno, page in enumerate(PdfReader(str(path)).pages, 1):
        if pno in skip_pages:
            continue
        for ln in (page.extract_text() or "").splitlines():
            ln = ln.strip()
            if re.fullmatch(r"\d{1,3}", ln):              # bare page number footer
                continue
            if PDF_HEADING.match(ln) and "...." not in ln:  # dotted lines = table of contents
                first = ln.split()[0].rstrip(":")
                depth = first.count(".") + 1 if first[0].isdigit() else 1   # Chapter/Abstract = 1, 6.2 = 2, 6.2.1 = 3
                ln = "#" * (depth + 1) + " " + ln
            md_lines.append(ln)
            page_of_line.append(pno)
        md_lines.append("")                                 # page break = paragraph break
        page_of_line.append(pno)
    chunks = chunk_markdown(redact(clean_text("\n".join(md_lines))), meta)

    def page(line_no: int, step: int) -> int:
        """Page of the nearest non-blank line (blank lines sit on page borders)."""
        i = min(max(line_no, 1), len(md_lines)) - 1
        while 0 < i < len(md_lines) - 1 and not md_lines[i].strip():
            i += step
        return page_of_line[i]

    for c in chunks:                                        # line numbers -> page numbers
        c.meta["page_start"] = page(c.meta["start_line"], +1)
        c.meta["page_end"] = page(c.meta["end_line"], -1)
        a, b = c.meta["page_start"], c.meta["page_end"]
        tag = f"(page {a})" if a == b else f"(pages {a}-{b})"
        c.text = c.text.replace("]\n", f"] {tag}\n", 1) if c.text.startswith("[") else f"{tag}\n{c.text}"
    return chunks


# ------------------------------------------------------------ one entry point
DOC_EXT = {".md", ".txt", ".rst"}


def is_binary(path: Path) -> bool:
    """Images, model weights, .DS_Store... contain zero bytes; text files never do."""
    with path.open("rb") as f:
        return b"\0" in f.read(2048)


def chunk_file(path: Path, rel: str, project_id: str, project_name: str, source: str,
               skip_pages: set[int] = frozenset()) -> list[Chunk]:
    """Read one file and return its chunks. Every text file in the folder is indexed,
    so curate the folder: put in only what the assistant should know."""
    ext = path.suffix.lower()
    meta = {"project": project_id, "project_name": project_name, "path": rel, "source": source}
    if ext == ".ipynb":
        return chunk_notebook(path, {**meta, "source": "code"})
    if ext == ".pdf":
        return chunk_pdf(path, {**meta, "source": "docs" if source == "code" else source}, skip_pages)
    if is_binary(path):
        return []
    text = redact(clean_text(path.read_text(encoding="utf-8", errors="ignore")))
    if ext in CONFIG_EXT:
        text = redact_config(text)
    if ext in DOC_EXT:
        return chunk_markdown(text, {**meta, "source": "docs" if source == "code" else source})
    return chunk_code(text, {**meta, "source": "code"})