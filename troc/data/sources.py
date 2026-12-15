"""Source registry — license-safe book/knowledge sources only (ARCH §7).

Anything not in SOURCES is not ingested. BLOCKED_SOURCES is enforced by tests
so a well-meaning future PR can't quietly add a litigious corpus.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Source:
    id: str
    kind: str                     # catalog | dump | api
    url: str
    license: str
    langs: tuple[str, ...]
    priority: int = 3             # 1 = ingest first
    notes: str = ""
    requires_ack: tuple[str, ...] = field(default=())


SOURCES: dict[str, Source] = {
    s.id: s
    for s in [
        Source(
            id="gutenberg",
            kind="catalog",
            url="https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv",
            license="public-domain-or-license-per-book",
            langs=("en", "fr", "de", "es", "pt", "it", "nl", "fi", "la", "el"),
            priority=1,
            notes="Per-book license recorded from catalog metadata; strip boilerplate.",
        ),
        Source(
            id="wikibooks",
            kind="dump",
            url="https://dumps.wikimedia.org/wikibooks/",
            license="CC-BY-SA-4.0",
            langs=("en", "de", "fr", "es", "ja", "zh", "hi"),
            priority=2,
            notes="Textbook-style; keep history attribution in manifest.",
        ),
        Source(
            id="openstax",
            kind="api",
            url="https://openstax.org/api/v2/pages?type=books.Book",
            license="CC-BY-4.0",
            langs=("en",),
            priority=1,
            notes="Knowledge-dense STEM textbooks; exercise/solution pairs valuable.",
        ),
        Source(
            id="un_docs",
            kind="dump",
            url="https://documents.un.org/",
            license="public-domain-UN",
            langs=("ar", "zh", "en", "fr", "ru", "es"),
            priority=2,
            notes="Official multilingual corpus; great for UN-language coverage.",
        ),
        Source(
            id="wikipedia",
            kind="dump",
            url="https://dumps.wikimedia.org/wikipedia/",
            license="CC-BY-SA-4.0",
            langs=("en", "ne", "hi", "fr", "de", "es", "ar", "zh", "ru", "ja"),
            priority=1,
            notes="Knowledge supplement (not books); enwiki + newiki + hiwiki prioritized.",
        ),
    ]
}

# Hard blocklist — tested; never ingest.
BLOCKED_SOURCES: tuple[str, ...] = ("books3", "libgen", "sci-hub", "zlib", "annas-archive")


def get_source(source_id: str) -> Source:
    if source_id in BLOCKED_SOURCES:
        raise PermissionError(f"source {source_id!r} is blocked (license risk)")
    if source_id not in SOURCES:
        raise KeyError(f"unknown source {source_id!r}")
    return SOURCES[source_id]
