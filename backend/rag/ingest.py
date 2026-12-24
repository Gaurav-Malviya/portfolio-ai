"""Section 4: build the knowledge base from projects.yaml.

Run from backend/:
    python -m rag.ingest                     # rebuild everything
    python -m rag.ingest --dry-run           # show what would be indexed, store nothing
    python -m rag.ingest --project perfume-microservices   # re-index one project
    python -m rag.ingest --no-labels         # baseline without labels (for comparison)
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from fnmatch import fnmatch
from pathlib import Path

import yaml

from config import CV_DIR, PROJECTS_DIR, PROJECTS_FILE, ROOT
from rag import store
from rag.chunking import Chunk, chunk_file, should_skip
from rag.labels import label_chunk

ID_RULE = re.compile(r"^[a-z0-9][a-z0-9-]*$")


# ------------------------------------------------------------------- config
def load_config() -> dict:
    if not PROJECTS_FILE.exists():
        sys.exit(f" {PROJECTS_FILE} did not found")
    cfg = yaml.safe_load(PROJECTS_FILE.read_text(encoding="utf-8")) or {}
    errors = validate(cfg)
    if errors:
        sys.exit(" projects.yaml has problems:\n  - " + "\n  - ".join(errors))
    return cfg


def validate(cfg: dict) -> list[str]:
    """Return a list of problems; empty means the config is usable."""
    errors, seen = [], set()
    if not (cfg.get("owner") or {}).get("name"):
        errors.append("owner.name is missing")
    for i, p in enumerate(cfg.get("projects") or []):
        pid = p.get("id")
        where = f"project #{i + 1} ({pid or 'no id'})"
        if not pid or not ID_RULE.match(str(pid)):
            errors.append(f"{where}: id must be lowercase letters, digits and hyphens")
        elif pid in seen:
            errors.append(f"{where}: duplicate id")
        seen.add(pid)
        if not p.get("name"):
            errors.append(f"{where}: name is missing")
        if not p.get("path") and not p.get("repo"):
            errors.append(f"{where}: needs path or repo")
    return errors


def project_folder(p: dict) -> Path | None:
    """Local folder with the project's files; clones or updates a git repo if needed."""
    if p.get("path"):
        folder = Path(p["path"])
        return folder if folder.is_absolute() else ROOT / folder
    folder = PROJECTS_DIR / p["id"]
    if folder.exists():
        subprocess.run(["git", "-C", str(folder), "pull", "--ff-only", "-q"], check=False)
    else:
        result = subprocess.run(["git", "clone", "--depth", "1", "-q", p["repo"], str(folder)],
                                capture_output=True, text=True)
        if result.returncode != 0:
            print(f"   ⚠️  git clone failed: {result.stderr.strip()[:200]}")
            return None
    return folder


# ------------------------------------------------------------------- files
def excluded(rel: str, patterns: list[str]) -> bool:
    """Glob match on the relative path or the file name. '**/x' also matches 'x' at the top."""
    name = rel.rsplit("/", 1)[-1]
    return any(fnmatch(rel, pat) or fnmatch(rel, pat.removeprefix("**/")) or fnmatch(name, pat)
               for pat in patterns)


def project_chunks(p: dict, folder: Path, warnings: list[str]) -> tuple[list[Chunk], list[str]]:
    """Chunk every indexable file of one project. One bad file never stops the run."""
    chunks, files = [], []
    skip_pages = {name: set(pages) for name, pages in (p.get("skip_pages") or {}).items()}
    for f in sorted(folder.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(folder).as_posix()
        if should_skip(Path(rel)) or excluded(rel, p.get("exclude", [])):
            continue
        try:
            got = chunk_file(f, rel, p["id"], p["name"], "code",
                             skip_pages=skip_pages.get(f.name, set()))
        except Exception as e:                       # encrypted PDF, broken notebook, ...
            warnings.append(f"{p['id']}/{rel}: {type(e).__name__}: {str(e)[:120]}")
            continue
        if got:
            files.append(rel)
            chunks += got
    for name in skip_pages:
        if name not in {Path(x).name for x in files}:
            warnings.append(f"{p['id']}: skip_pages names '{name}', but no such file was indexed")
    return chunks, files


# ---------------------------------------------------------- synthetic chunks
def overview_chunk(p: dict, files: list[str]) -> Chunk:
    """One chunk that describes the whole project: answers 'what tech?', 'what is X?'."""
    lines = [f"Project overview: {p['name']}" + (f" ({p['year']})" if p.get("year") else "")]
    if p.get("summary"):
        lines.append(f"Summary: {p['summary'].strip()}")
    if p.get("tech"):
        lines.append("Tech stack: " + ", ".join(p["tech"]))
    for kind, url in (p.get("links") or {}).items():
        lines.append(f"{kind}: {url}")
    components = sorted({f.split("/")[0] for f in files if "/" in f})
    if components:
        lines.append("Components: " + ", ".join(components))
    lines.append(f"Files ({len(files)}): " + ", ".join(files[:40]) + (" ..." if len(files) > 40 else ""))
    meta = {"project": p["id"], "project_name": p["name"], "path": "_overview", "source": "overview",
            "start_line": 0, "doc_type": "overview", "tech": ", ".join(p.get("tech", [])),
            "year": p.get("year", "")}
    return Chunk("\n".join(lines), meta)


def profile_chunk(owner: dict) -> Chunk:
    text = "Profile and contact details\n" + "\n".join(f"{k}: {v}" for k, v in owner.items() if v)
    return Chunk(text, {"project": "cv", "project_name": "CV", "path": "_profile", "source": "cv",
                        "start_line": 0, "doc_type": "cv", "cv_section": "contact"})


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Build the knowledge base from projects.yaml")
    ap.add_argument("--dry-run", action="store_true", help="show what would be indexed, store nothing")
    ap.add_argument("--project", help="re-index only this project id")
    ap.add_argument("--no-labels", action="store_true", help="skip labels and overview chunks (baseline)")
    args = ap.parse_args()

    cfg = load_config()
    projects = cfg.get("projects") or []
    print(projects)
    if args.project:
        projects = [p for p in projects if p["id"] == args.project]
        if not projects:
            sys.exit(f" no project with id '{args.project}' in projects.yaml")

    t0 = time.time()
    all_chunks: list[Chunk] = []
    warnings: list[str] = []
    report = []

    # CV + profile (skipped when re-indexing a single project)
    if not args.project:
        cv, cv_files = [], 0
        for f in sorted(CV_DIR.glob("*")):
            got = chunk_file(f, f.name, "cv", "CV", "cv")
            cv_files += bool(got)
            cv += got
        if not cv:
            warnings.append("no CV found in data/cv/")
        if not args.no_labels:
            cv = [label_chunk(c, None) for c in cv] + [profile_chunk(cfg.get("owner") or {})]
        all_chunks += cv
        report.append(("cv", cv_files, len(cv)))

    for p in projects:
        print(f"→ {p['id']}")
        folder = project_folder(p)
        if not folder or not folder.exists():
            warnings.append(f"{p['id']}: folder not found ({p.get('path') or p.get('repo')})")
            continue
        chunks, files = project_chunks(p, folder, warnings)
        if not args.no_labels:
            chunks = [label_chunk(c, p) for c in chunks] + [overview_chunk(p, files)]
        all_chunks += chunks
        report.append((p["id"], len(files), len(chunks)))

    # duplicate ids would silently overwrite each other
    ids = [c.id for c in all_chunks]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        warnings.append(f"{len(dupes)} duplicate chunk ids, e.g. {next(iter(dupes))}")

    # ---- report
    print(f"\n{'project':<26}{'files':>6}{'chunks':>8}")
    for name, n_files, n_chunks in report:
        print(f"{name:<26}{n_files:>6}{n_chunks:>8}")
    print(f"{'total':<26}{'':>6}{len(all_chunks):>8}")
    for w in warnings:
        print(f"⚠️  {w}")

    if args.dry_run:
        print("\nDry run: sample chunk headers")
        for c in all_chunks[:: max(1, len(all_chunks) // 8)]:
            print("  " + c.text.splitlines()[0][:110])
        return

    # ---- store
    if args.project:
        store.delete_project(args.project)          # drop stale chunks of this project only
    else:
        store.reset()
    total = store.add_chunks(all_chunks)
    print(f"\n✅ Stored {len(all_chunks)} chunks ({total} in the index) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()