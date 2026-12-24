"""Section 4: rule-based metadata labels.

Labels do two jobs:
  1. stored in chunk.meta  -> filters and boosts later (Section 5)
  2. written into a header at the top of chunk.text -> they change the embedding,
     so they affect ranking now. (Metadata alone never changes vector similarity.)
"""
from __future__ import annotations

import re
from pathlib import PurePosixPath

from rag.chunking import Chunk

# ----------------------------------------------------------------- doc_type
BUILD_FILES = {"pom.xml", "build.gradle", "package.json", "requirements.txt", "Dockerfile"}
CONFIG_EXT = {".properties", ".ini", ".cfg", ".conf", ".yaml", ".yml", ".toml"}
LANGUAGE = {".py": "Python", ".ipynb": "Python", ".java": "Java", ".js": "JavaScript",
            ".jsx": "JavaScript", ".ts": "TypeScript", ".tsx": "TypeScript", ".go": "Go",
            ".rs": "Rust", ".sql": "SQL", ".kt": "Kotlin", ".cs": "C#", ".cpp": "C++"}


def doc_type(path: str, source: str) -> str:
    p = PurePosixPath(path)
    if source == "cv":
        return "cv"
    if p.suffix == ".pdf":
        return "report"
    if p.suffix == ".ipynb":
        return "notebook"
    if p.name.lower().startswith("readme"):
        return "readme"
    if p.name in BUILD_FILES:
        return "build"
    if p.suffix in CONFIG_EXT:
        return "config"
    if p.suffix in {".md", ".txt", ".rst"}:
        return "docs"
    return "code"


# -------------------------------------------------------- component + role
ROLE_DIRS = {"controller": "controller", "controllers": "controller", "api": "controller",
             "routes": "controller", "service": "service", "services": "service",
             "repository": "repository", "repositories": "repository", "dao": "repository",
             "entity": "entity", "entities": "entity", "model": "model", "models": "model",
             "dto": "dto", "dtos": "dto", "config": "config", "util": "utility",
             "utils": "utility", "test": "test", "tests": "test"}
NOT_COMPONENTS = {"src", "main", "lib", "app", "java", "resources", "test", "tests"}


def component(path: str) -> str:
    """First folder of the path, if it looks like a module (e.g. PerfumeMS, UserMS)."""
    parts = PurePosixPath(path).parts
    return parts[0] if len(parts) > 1 and parts[0] not in NOT_COMPONENTS else ""


def code_role(path: str) -> str:
    """Role from the folder the file sits in: .../controller/UserController.java -> controller."""
    for part in reversed(PurePosixPath(path).parts[:-1]):
        if part.lower() in ROLE_DIRS:
            return ROLE_DIRS[part.lower()]
    return ""


# ------------------------------------------------- what the code contains
ENDPOINT = re.compile(
    r"@(Get|Post|Put|Delete|Patch|Request)Mapping\(\s*(?:value\s*=\s*|path\s*=\s*)?\"([^\"]*)\""  # Spring
    r"|@\w+\.(get|post|put|delete|patch)\(\s*[\"']([^\"']+)[\"']")                                  # FastAPI/Flask
DEFINES = re.compile(
    r"^\s*(?:async\s+)?def\s+(\w+)"                                             # Python function
    r"|^\s*(?:public\s+|private\s+|protected\s+)?(?:abstract\s+)?(?:class|interface|enum)\s+(\w+)"  # class
    r"|^\s*(?:public|private|protected)\s+[\w<>\[\],\s]+?\s+(\w+)\s*\(",       # Java method
    re.M)


def endpoints(text: str) -> list[str]:
    out = []
    for m in ENDPOINT.finditer(text):
        verb = (m.group(1) or m.group(3) or "").upper()
        route = m.group(2) if m.group(2) is not None else m.group(4)
        verb = "ANY" if verb == "REQUEST" else verb
        out.append(f"{verb} /{route.lstrip('/')}")
    return list(dict.fromkeys(out))          # remove duplicates, keep order


def defines(text: str, limit: int = 8) -> list[str]:
    names = [next(g for g in m.groups() if g) for m in DEFINES.finditer(text)]
    names = [n for n in names if n not in {"main", "__init__", "if", "for", "while", "return"}]
    return list(dict.fromkeys(names))[:limit]


# ----------------------------------------------------------------- the CV
CV_SECTIONS = {"summary": "summary", "technical proficiency": "skills", "skills": "skills",
               "education": "education", "work experience": "experience",
               "experience": "experience", "projects": "projects"}


def cv_section(section_path: str) -> str:
    for part in section_path.split(" > "):
        if part.strip().lower() in CV_SECTIONS:
            return CV_SECTIONS[part.strip().lower()]
    return ""


# ---------------------------------------------------------- put it together
def label_chunk(chunk: Chunk, project: dict | None) -> Chunk:
    """Add labels to chunk.meta and a one-line label header to chunk.text."""
    m = chunk.meta
    path = m.get("path", "")
    labels = {
        "doc_type": doc_type(path, m.get("source", "")),
        "language": LANGUAGE.get(PurePosixPath(path).suffix, ""),
        "component": component(path),
        "code_role": code_role(path),
        "cv_section": cv_section(m.get("section", "")) if m.get("source") == "cv" else "",
    }
    if labels["doc_type"] in {"code", "notebook"}:
        labels["endpoints"] = ", ".join(endpoints(chunk.text))
        labels["defines"] = ", ".join(defines(chunk.text))
    if project:
        labels["year"] = project.get("year", "")
        labels["tech"] = ", ".join(project.get("tech", []))
    m.update({k: v for k, v in labels.items() if v not in ("", None)})

    # Header: short and specific. Project-wide tech goes in the overview chunk instead,
    # otherwise every chunk of a project would look alike to the embedding model.
    title = m.get("project_name", "")
    if project and project.get("year"):
        title += f" ({project['year']})"
    parts = [title, labels["doc_type"], labels["language"], labels["component"], labels["code_role"],
             labels["cv_section"]]
    if labels.get("endpoints"):
        parts.append("endpoints: " + labels["endpoints"])
    if labels.get("defines"):
        parts.append("defines: " + labels["defines"])
    header = " · ".join(p for p in parts if p)
    chunk.text = f"<{header}>\n{chunk.text}"
    return chunk
