#!/usr/bin/env python3
"""
Look up an Open Library Work from local Open Library dumps.

Folder layout:

    project/
    ├── openlibrary_local.py
    └── raw/
        ├── ol_dump_authors_latest.txt.gz
        ├── ol_dump_works_latest.txt.gz
        └── ol_dump_editions_latest.txt.gz

First run:
    Reads the dumps once and builds openlibrary.sqlite.

Later runs:
    Query only the SQLite index, so they are much faster.

Usage:
    python openlibrary_local.py OL37577832W
    python openlibrary_local.py OL37577832W --rebuild

Output:
    output/OL37577832W.json

Only Python's standard library is used.
"""

import argparse
import gzip
import json
import re
import sqlite3
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
DATABASE = HERE / "openlibrary.sqlite"
BATCH_SIZE = 25_000
YEAR_RE = re.compile(r"(?<!\d)([12]\d{3})(?!\d)")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def olid(value):
    """'/works/OL123W' -> 'OL123W'."""
    if not value:
        return None
    return str(value).rstrip("/").split("/")[-1]


def year_from(value):
    """Extract a four-digit year from values such as 'May 2024' or 'c1998'."""
    if value is None:
        return None
    match = YEAR_RE.search(str(value))
    return int(match.group(1)) if match else None


def first_year(work_year, edition_years):
    """Earliest year found in either the Work record or its Editions."""
    years = list(edition_years)
    if work_year:
        years.append(work_year)
    return min(years) if years else None


def find_dump(kind):
    """Find authors/works/editions dump in ./raw."""
    if not RAW.exists():
        raise FileNotFoundError(f"Missing folder: {RAW}")

    latest = RAW / f"ol_dump_{kind}_latest.txt.gz"
    if latest.exists():
        return latest

    files = list(RAW.glob(f"ol_dump_{kind}_*.txt.gz"))
    if not files:
        raise FileNotFoundError(f"No {kind} dump found in {RAW}")

    return max(files, key=lambda path: path.stat().st_mtime)


def dump_records(path):
    """
    Yield (key, record) from an Open Library dump.

    Each line is:
        type <TAB> key <TAB> revision <TAB> last_modified <TAB> JSON
    """
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as file:
        for line in file:
            parts = line.rstrip("\n").split("\t", 4)
            if len(parts) != 5:
                continue

            try:
                yield parts[1], json.loads(parts[4])
            except json.JSONDecodeError:
                continue


def connect():
    db = sqlite3.connect(DATABASE)
    db.row_factory = sqlite3.Row
    return db


def database_ready():
    """A build is ready only after its final completion flag was written."""
    if not DATABASE.exists():
        return False

    try:
        db = connect()
        row = db.execute(
            "SELECT value FROM metadata WHERE key='build_complete'"
        ).fetchone()
        db.close()
        return bool(row and row["value"] == "1")
    except sqlite3.Error:
        return False


# ---------------------------------------------------------------------------
# Build the local index
# ---------------------------------------------------------------------------


def create_tables(db):
    db.executescript(
        """
        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT
        );

        CREATE TABLE authors (
            author_id TEXT PRIMARY KEY,
            name TEXT
        );

        CREATE TABLE works (
            work_id TEXT PRIMARY KEY,
            title TEXT,
            first_publish_year INTEGER
        );

        CREATE TABLE work_authors (
            work_id TEXT,
            author_id TEXT,
            PRIMARY KEY (work_id, author_id)
        ) WITHOUT ROWID;

        CREATE TABLE work_subjects (
            work_id TEXT,
            subject TEXT,
            PRIMARY KEY (work_id, subject)
        ) WITHOUT ROWID;

        CREATE TABLE work_years (
            work_id TEXT,
            year INTEGER,
            PRIMARY KEY (work_id, year)
        ) WITHOUT ROWID;

        CREATE TABLE work_publishers (
            work_id TEXT,
            publisher TEXT,
            PRIMARY KEY (work_id, publisher)
        ) WITHOUT ROWID;
        """
    )
    db.commit()


def load_authors(db, path):
    print(f"Reading {path.name}")
    rows = []
    count = 0

    for dump_key, record in dump_records(path):
        author_id = olid(record.get("key") or dump_key)
        if not author_id or not author_id.endswith("A"):
            continue

        rows.append((author_id, record.get("name")))
        count += 1

        if len(rows) >= BATCH_SIZE:
            db.executemany(
                "INSERT OR REPLACE INTO authors VALUES (?, ?)", rows
            )
            db.commit()
            rows.clear()

        if count % 500_000 == 0:
            print(f"  {count:,} authors")

    if rows:
        db.executemany("INSERT OR REPLACE INTO authors VALUES (?, ?)", rows)
        db.commit()


def work_author_id(entry):
    """Read an author ID from a Work record's authors array."""
    if not isinstance(entry, dict):
        return None

    author = entry.get("author")
    if isinstance(author, dict):
        return olid(author.get("key"))
    if isinstance(author, str):
        return olid(author)

    return olid(entry.get("key"))


def load_works(db, path):
    print(f"Reading {path.name}")
    works = []
    authors = []
    subjects = []
    count = 0

    def flush():
        db.executemany(
            "INSERT OR REPLACE INTO works VALUES (?, ?, ?)", works
        )
        db.executemany(
            "INSERT OR IGNORE INTO work_authors VALUES (?, ?)", authors
        )
        db.executemany(
            "INSERT OR IGNORE INTO work_subjects VALUES (?, ?)", subjects
        )
        db.commit()
        works.clear()
        authors.clear()
        subjects.clear()

    for dump_key, record in dump_records(path):
        work_id = olid(record.get("key") or dump_key)
        if not work_id or not work_id.endswith("W"):
            continue

        works.append(
            (
                work_id,
                record.get("title"),
                year_from(record.get("first_publish_date")),
            )
        )

        for entry in record.get("authors", []) or []:
            author_id = work_author_id(entry)
            if author_id and author_id.endswith("A"):
                authors.append((work_id, author_id))

        for subject in record.get("subjects", []) or []:
            if isinstance(subject, str) and subject.strip():
                subjects.append((work_id, subject.strip()))

        count += 1
        if len(works) >= BATCH_SIZE:
            flush()

        if count % 500_000 == 0:
            print(f"  {count:,} works")

    if works or authors or subjects:
        flush()


def edition_work_ids(record):
    result = []
    for item in record.get("works", []) or []:
        key = item.get("key") if isinstance(item, dict) else item
        work_id = olid(key)
        if work_id and work_id.endswith("W"):
            result.append(work_id)
    return set(result)


def edition_publishers(record):
    result = []
    for item in record.get("publishers", []) or []:
        if isinstance(item, str):
            name = item.strip()
        elif isinstance(item, dict):
            name = str(item.get("name") or "").strip()
        else:
            name = ""

        if name:
            result.append(name)

    return set(result)


def load_editions(db, path):
    print(f"Reading {path.name}")
    years = []
    publishers = []
    count = 0

    def flush():
        db.executemany(
            "INSERT OR IGNORE INTO work_years VALUES (?, ?)", years
        )
        db.executemany(
            "INSERT OR IGNORE INTO work_publishers VALUES (?, ?)", publishers
        )
        db.commit()
        years.clear()
        publishers.clear()

    for _, record in dump_records(path):
        work_ids = edition_work_ids(record)
        if not work_ids:
            continue

        publication_year = year_from(record.get("publish_date"))
        publisher_names = edition_publishers(record)

        for work_id in work_ids:
            if publication_year:
                years.append((work_id, publication_year))
            for publisher in publisher_names:
                publishers.append((work_id, publisher))

        count += 1
        if len(years) + len(publishers) >= BATCH_SIZE * 2:
            flush()

        if count % 500_000 == 0:
            print(f"  {count:,} linked editions")

    if years or publishers:
        flush()


def build_database(rebuild=False):
    if rebuild and DATABASE.exists():
        DATABASE.unlink()

    if database_ready():
        return

    # An incomplete database is simpler and safer to rebuild from scratch.
    if DATABASE.exists():
        DATABASE.unlink()

    authors_dump = find_dump("authors")
    works_dump = find_dump("works")
    editions_dump = find_dump("editions")

    print(f"Building {DATABASE.name} from local dumps...\n")
    db = connect()

    # Safe for a disposable index: if interrupted, next run rebuilds it.
    db.executescript(
        """
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        PRAGMA temp_store=MEMORY;
        PRAGMA cache_size=-200000;
        """
    )

    create_tables(db)
    load_authors(db, authors_dump)
    load_works(db, works_dump)
    load_editions(db, editions_dump)

    print("Creating indexes...")
    db.executescript(
        """
        CREATE INDEX author_to_work
            ON work_authors(author_id, work_id);

        CREATE INDEX publisher_to_work
            ON work_publishers(publisher, work_id);

        ANALYZE;
        """
    )

    db.executemany(
        "INSERT INTO metadata VALUES (?, ?)",
        [
            ("authors_dump", authors_dump.name),
            ("works_dump", works_dump.name),
            ("editions_dump", editions_dump.name),
            ("build_complete", "1"),
        ],
    )
    db.commit()
    db.close()
    print("Index complete.\n")


# ---------------------------------------------------------------------------
# Query the index
# ---------------------------------------------------------------------------


def other_works_by_author(db, author_id, original_work_id):
    rows = db.execute(
        """
        SELECT
            w.work_id,
            w.title,
            w.first_publish_year,
            GROUP_CONCAT(DISTINCT wy.year) AS years
        FROM work_authors wa
        JOIN works w ON w.work_id = wa.work_id
        LEFT JOIN work_years wy ON wy.work_id = w.work_id
        WHERE wa.author_id = ?
          AND w.work_id <> ?
        GROUP BY w.work_id, w.title, w.first_publish_year
        """,
        (author_id, original_work_id),
    ).fetchall()

    result = []
    for row in rows:
        years = sorted(
            int(value) for value in (row["years"] or "").split(",") if value
        )
        result.append(
            {
                "work_id": row["work_id"],
                "title": row["title"],
                "publication_years": years,
                "first_publication_year": first_year(
                    row["first_publish_year"], years
                ),
            }
        )

    return sorted(
        result,
        key=lambda item: (
            item["first_publication_year"] is None,
            item["first_publication_year"] or 9999,
            (item["title"] or "").casefold(),
        ),
    )


def publisher_authors(db, publisher):
    """
    Authors whose Works have at least one Edition carrying this exact
    publisher label. Counts are distinct Works, not Editions.
    """
    rows = db.execute(
        """
        SELECT
            wa.author_id,
            a.name,
            COUNT(DISTINCT wa.work_id) AS number_of_books
        FROM work_publishers wp
        JOIN work_authors wa ON wa.work_id = wp.work_id
        LEFT JOIN authors a ON a.author_id = wa.author_id
        WHERE wp.publisher = ?
        GROUP BY wa.author_id, a.name
        ORDER BY number_of_books DESC, a.name COLLATE NOCASE
        """,
        (publisher,),
    ).fetchall()

    return [
        {
            "author_id": row["author_id"],
            "author": row["name"],
            "number_of_books": row["number_of_books"],
        }
        for row in rows
    ]


def make_report(work_id):
    work_id = olid(work_id)
    if not work_id or not re.fullmatch(r"OL\d+W", work_id):
        raise ValueError("Please give a Work ID such as OL37577832W")

    db = connect()
    work = db.execute(
        "SELECT * FROM works WHERE work_id=?", (work_id,)
    ).fetchone()

    if not work:
        db.close()
        raise LookupError(f"{work_id} was not found in the local works dump")

    authors = [
        {"author_id": row["author_id"], "name": row["name"]}
        for row in db.execute(
            """
            SELECT wa.author_id, a.name
            FROM work_authors wa
            LEFT JOIN authors a ON a.author_id=wa.author_id
            WHERE wa.work_id=?
            ORDER BY a.name COLLATE NOCASE
            """,
            (work_id,),
        )
    ]

    subjects = [
        row["subject"]
        for row in db.execute(
            """
            SELECT subject FROM work_subjects
            WHERE work_id=? ORDER BY subject COLLATE NOCASE
            """,
            (work_id,),
        )
    ]

    publication_years = [
        row["year"]
        for row in db.execute(
            "SELECT year FROM work_years WHERE work_id=? ORDER BY year",
            (work_id,),
        )
    ]

    publishers = [
        row["publisher"]
        for row in db.execute(
            """
            SELECT publisher FROM work_publishers
            WHERE work_id=? ORDER BY publisher COLLATE NOCASE
            """,
            (work_id,),
        )
    ]

    other_works = []
    for author in authors:
        other_works.append(
            {
                **author,
                "works": other_works_by_author(
                    db, author["author_id"], work_id
                ),
            }
        )

    publisher_analysis = []
    for publisher in publishers:
        publisher_analysis.append(
            {
                "publisher": publisher,
                "authors": publisher_authors(db, publisher),
            }
        )

    source_dumps = {
        row["key"]: row["value"]
        for row in db.execute(
            "SELECT key, value FROM metadata WHERE key LIKE '%_dump'"
        )
    }

    db.close()

    return {
        "work_id": work_id,
        "title": work["title"],
        "authors": authors,
        "genre_or_subjects": subjects,
        "publication_years": publication_years,
        "first_publication_year": first_year(
            work["first_publish_year"], publication_years
        ),
        "publishing_houses": publishers,
        "other_works_by_author": other_works,
        "publisher_analysis": publisher_analysis,
        "notes": [
            "genre_or_subjects contains Open Library subject labels; Open Library "
            "does not have one consistently normalized genre field.",
            "Publisher names are kept exactly as they appear in Edition records.",
            "number_of_books counts distinct Open Library Works, not Editions.",
        ],
        "source_dumps": {
            "authors": source_dumps.get("authors_dump"),
            "works": source_dumps.get("works_dump"),
            "editions": source_dumps.get("editions_dump"),
        },
    }


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("work_id", help="Open Library Work ID, e.g. OL37577832W")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the local index from the dump files first",
    )
    args = parser.parse_args()

    build_database(rebuild=args.rebuild)
    report = make_report(args.work_id)

    output_dir = HERE / "output"
    output_dir.mkdir(exist_ok=True)
    output = output_dir / f"{report['work_id']}.json"
    with output.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, ensure_ascii=False)

    print(f"Title: {report['title']}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, LookupError, sqlite3.Error) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
