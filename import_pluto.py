"""Rebuild the Queens lots and rejects CSVs from PLUTO 24v2."""

import csv
import re
from collections import Counter
from io import TextIOWrapper
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from features import PLUTO_FIELDS

ARCHIVE = Path(__file__).resolve().parent / "data/raw/nyc_pluto_24v2_csv.zip"
PROCESSED = Path(__file__).resolve().parent / "data/processed"
COLUMNS = ("bbl", "address", *PLUTO_FIELDS)
INTEGER_FIELDS = ("unitsres", "yearbuilt", "yearalter1", "yearalter2")
AREA_AND_FLOOR_FIELDS = ("bldgarea", "resarea", "numfloors", "garagearea", "builtfar")


def extract_queens(path=ARCHIVE):
    """Yield the selected fields unchanged, one Queens row at a time."""
    with ZipFile(path) as archive, archive.open("pluto_24v2.csv") as source:
        reader = csv.reader(TextIOWrapper(source, encoding="utf-8-sig", newline=""))
        header = next(reader)
        borough = header.index("borough")
        indices = [header.index(name) for name in COLUMNS]
        for row in reader:
            if row[borough] == "QN":
                yield {name: row[i] for name, i in zip(COLUMNS, indices)}


def transform_row(raw):
    """Return normalized values and all contract failures for one lot."""
    row = {key: value.strip() for key, value in raw.items()}
    errors = []
    for key, pattern in (("bbl", r"4[0-9]{9}"), ("zipcode", r"[0-9]{5}")):
        # PLUTO may represent identifiers with a zero-only decimal suffix.
        row[key] = re.sub(r"\.0+$", "", row[key])
        if not row[key]:
            errors.append(f"Missing {key}")
        elif not re.fullmatch(pattern, row[key]):
            errors.append(f"Invalid {key}")

    row["address"] = " ".join(row["address"].upper().split())
    if not row["address"]:
        errors.append("Missing address")

    for key in ("lotarea", *AREA_AND_FLOOR_FIELDS, *INTEGER_FIELDS):
        if not row[key]:
            if key == "lotarea":
                errors.append("Missing lotarea")
            row[key] = None
            continue
        try:
            value = float(row[key])
        except ValueError:
            errors.append(f"Invalid {key}")
            continue
        if not isfinite(value) or (key in INTEGER_FIELDS and not value.is_integer()):
            errors.append(f"Invalid {key}")
        elif key == "lotarea" and value < 0:
            errors.append("Lot area cannot be negative")
        else:
            row[key] = int(value) if key in INTEGER_FIELDS else value
    return row, errors


def transform(records):
    """Keep one valid row per BBL and quarantine every conflicting version."""
    lots = {}
    rejects = []
    counts = Counter()
    conflicts = set()
    for raw in records:
        row, errors = transform_row(raw)
        bbl = row["bbl"]
        if re.fullmatch(r"4[0-9]{9}", bbl):
            counts[bbl] += 1
        if errors:
            rejects.append((raw, errors))
        elif bbl in conflicts:
            rejects.append((raw, ["Conflicting BBL"]))
        elif bbl not in lots:
            lots[bbl] = row
        elif lots[bbl] == row:
            rejects.append((raw, ["Duplicate BBL (identical)"]))
        else:
            conflicts.add(bbl)
            rejects.append((lots.pop(bbl), ["Conflicting BBL"]))
            rejects.append((raw, ["Conflicting BBL"]))
    duplicates = {key: n for key, n in counts.items() if n > 1}
    return lots, rejects, duplicates


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def load(lots, rejects, destination=PROCESSED):
    """Finish writing both files before replacing either previous output."""
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as staging:
        clean = Path(staging) / "queens_lots.csv"
        rejected = Path(staging) / "rejects.csv"
        write_csv(clean, COLUMNS, lots.values())
        rows = (dict(row, reason="; ".join(errors)) for row, errors in rejects)
        write_csv(rejected, (*COLUMNS, "reason"), rows)
        clean.replace(destination / clean.name)
        rejected.replace(destination / rejected.name)


if __name__ == "__main__":
    lots, rejects, duplicates = transform(extract_queens())
    load(lots, rejects)
    print(f"Queens rows: {len(lots) + len(rejects):,}")
    print(f"Valid: {len(lots):,}  Rejected: {len(rejects):,}")
    print(f"Duplicate BBLs: {len(duplicates):,}")
    reasons = Counter(reason for _, errors in rejects for reason in errors)
    for reason, count in reasons.most_common():
        print(f"{reason}: {count:,}")
