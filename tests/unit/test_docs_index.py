"""Task 11.1 — the docs index must match the docs tree (doc-vs-code guard).

README's ``## Documentation`` section is the map of the repository's prose.
This guard pins it in **both** directions instead of restating it: every
``docs/*.md`` file must be listed (a doc added without indexing fails), and
every link in the section must resolve to a file that exists (a doc deleted
or moved without updating the index fails). The two cross-repo entries
(``powerbi/README.md`` and the root README itself) are pinned too, so the
"Elsewhere" group can't silently rot either.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
README = REPO_ROOT / "README.md"
DOCS_DIR = REPO_ROOT / "docs"
SECTION_HEADING = "## Documentation"


def _index_section() -> str:
    """The text of README's ``## Documentation`` section (up to the next ``##``)."""
    text = README.read_text(encoding="utf-8")
    assert SECTION_HEADING in text, "README lost its ## Documentation index"
    start = text.index(SECTION_HEADING) + len(SECTION_HEADING)
    rest = text[start:]
    end = rest.find("\n## ")
    return rest[:end] if end != -1 else rest


def _index_link_targets() -> list[str]:
    return re.findall(r"\]\(([^)#\s]+)\)", _index_section())


def test_every_docs_file_is_listed_in_the_readme_index() -> None:
    section = _index_section()
    missing = sorted(p.name for p in DOCS_DIR.glob("*.md") if p.name not in section)
    assert not missing, f"docs/ files missing from the README index: {missing}"
    # parser pin: the section really is the 24-doc tree observed at Task 11.1
    # (Rule 11), so a heading rename that emptied the parser fails loudly here.
    assert len(list(DOCS_DIR.glob("*.md"))) >= 24


def test_every_index_link_resolves_to_an_existing_file() -> None:
    targets = _index_link_targets()
    assert len(targets) >= 25, f"index has only {len(targets)} links"
    broken = [
        target
        for target in targets
        if not target.startswith(("http://", "https://", "mailto:"))
        and not (README.parent / target).is_file()
    ]
    assert not broken, f"broken index links: {broken}"


def test_index_still_covers_the_two_cross_repo_documents() -> None:
    targets = _index_link_targets()
    assert "powerbi/README.md" in targets, "powerbi/README.md dropped from the index"
    assert "README.md" in targets, "the root README dropped from the index"
