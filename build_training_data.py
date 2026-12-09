"""Rebuild Queens labels from the three official files in data/raw."""

import csv
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from io import TextIOWrapper
from pathlib import Path
from statistics import median
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from features import FEATURE_NAMES, PLUTO_FIELDS, build_features, zip_code

DATA = Path(__file__).resolve().parent / "data"
XML = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
SALE_FIELDS = {
    "BOROUGH", "BLOCK", "LOT", "BUILDING CLASS CATEGORY", "SALE DATE", "SALE PRICE",
}
FIELDS = ("bbl", "sale_date", "comparison_count", "label", *FEATURE_NAMES)


@dataclass(frozen=True)
class Sale:
    bbl: int
    day: date
    price: int


def xlsx_rows(path):
    """Read the first worksheet of the official single-sheet NYC workbooks."""
    with ZipFile(path) as archive:
        strings = ["".join(node.text or "" for node in item.iter(XML + "t"))
                   for item in ET.fromstring(archive.read("xl/sharedStrings.xml"))]
        with archive.open("xl/worksheets/sheet1.xml") as worksheet:
            for _, row in ET.iterparse(worksheet, events=("end",)):
                if row.tag != XML + "row":
                    continue
                values = {}
                for cell in row:
                    column = cell.attrib["r"].rstrip("0123456789")
                    kind = cell.get("t")
                    value = cell.findtext(XML + "v", "")
                    if kind == "s":
                        value = strings[int(value)]
                    elif kind == "inlineStr":
                        value = "".join(node.text or "" for node in cell.iter(XML + "t"))
                    values[column] = value
                yield values
                row.clear()


def read_sales(path, year):
    counts = Counter()
    header = None
    sales = []
    seen = set()
    for row in xlsx_rows(path):
        if header is None:
            candidate = {value.strip().upper(): column for column, value in row.items()}
            if SALE_FIELDS <= candidate.keys():
                header = candidate
            continue
        fields = {name: row.get(header[name], "").strip() for name in SALE_FIELDS}
        if not fields["SALE DATE"]:
            continue
        counts["dated source rows"] += 1
        if fields["BOROUGH"] != "4" or fields["BUILDING CLASS CATEGORY"][:2] not in {"01", "02", "03"}:
            continue
        price = int(fields["SALE PRICE"].replace(",", ""))
        if price < 10_000:
            continue
        day = date(1899, 12, 30) + timedelta(days=int(float(fields["SALE DATE"])))
        if day.year != year:
            raise ValueError(f"Unexpected sale date {day} in {path.name}")
        counts["category and price eligible"] += 1
        # A duplicate must match every populated workbook field, including BBL.
        signature = tuple(sorted((column, value.strip()) for column, value in row.items() if value.strip()))
        if signature in seen:
            counts["confirmed copies"] += 1
            continue
        seen.add(signature)
        block, lot = int(fields["BLOCK"]), int(fields["LOT"])
        if not (0 < block < 100_000 and 0 < lot < 10_000):
            counts["invalid BBL"] += 1
            continue
        sales.append(Sale(4_000_000_000 + block * 10_000 + lot, day, price))
    if header is None:
        raise ValueError(f"Sales header missing in {path}")
    return sales, counts


def read_lots(path, needed):
    lots = {}
    with ZipFile(path) as archive, archive.open("pluto_24v2.csv") as source:
        reader = csv.DictReader(TextIOWrapper(source, encoding="utf-8-sig", newline=""))
        reader.fieldnames = [name.strip().lower() for name in reader.fieldnames]
        required = {*PLUTO_FIELDS, "bbl", "borough", "address"}
        if not required <= set(reader.fieldnames):
            raise ValueError(f"Missing PLUTO columns: {required - set(reader.fieldnames)}")
        for row in reader:
            if row["borough"] != "QN" or not row["bbl"]:
                continue
            bbl = int(row["bbl"].split(".")[0])
            if bbl in needed:
                if bbl in lots:
                    raise ValueError(f"Multiple PLUTO rows for BBL {bbl}")
                lots[bbl] = {field: row[field] for field in required}
    return lots


def comparison_stats(day, dates, prices):
    # Targets are in 2025, so the prior-year anniversary always exists.
    start = day.replace(year=day.year - 1)
    first = bisect_left(dates, start)
    last = bisect_left(dates, day)
    window = prices[first:last]
    return len(window), median(window) if window else None


def build():
    raw = DATA / "raw"
    history, counts_2024 = read_sales(raw / "2024_queens.xlsx", 2024)
    targets, counts_2025 = read_sales(raw / "2025_queens.xlsx", 2025)
    example_bbl = 4_031_820_022
    lots = read_lots(raw / "nyc_pluto_24v2_csv.zip",
                     {sale.bbl for sale in history + targets} | {example_bbl})

    by_zip = defaultdict(list)
    eligible_targets = []
    for sales, counts in ((history, counts_2024), (targets, counts_2025)):
        for sale in sales:
            lot = lots.get(sale.bbl)
            if lot is None:
                counts["unmatched BBL"] += 1
                continue
            zipcode = zip_code(lot["zipcode"])
            if zipcode is None:
                counts["invalid PLUTO ZIP"] += 1
                continue
            counts["eligible joined"] += 1
            by_zip[zipcode].append(sale)
            if sale.day.year == 2025:
                eligible_targets.append(sale)

    indexes = {}
    for zipcode, sales in by_zip.items():
        sales.sort(key=lambda sale: sale.day)
        indexes[zipcode] = ([sale.day for sale in sales], [sale.price for sale in sales])

    splits = {"development": [], "holdout": []}
    split_counts = {name: Counter() for name in splits}
    for sale in sorted(eligible_targets, key=lambda item: (item.day, item.bbl, item.price)):
        lot = lots[sale.bbl]
        zipcode = zip_code(lot["zipcode"])
        split = "development" if sale.day.month <= 6 else "holdout"
        counts = split_counts[split]
        count, midpoint = comparison_stats(sale.day, *indexes[zipcode])
        # Check the indexed window against a direct filter for every target.
        previous_year = sale.day.replace(year=2024)
        direct = [other.price for other in by_zip[zipcode] if previous_year <= other.day < sale.day]
        if (count, midpoint) != (len(direct), median(direct) if direct else None):
            raise ValueError(f"Comparison window mismatch for {sale.bbl} on {sale.day}")
        if count < 20:
            counts["below minimum"] += 1
            continue
        label = int(sale.price > midpoint)
        counts["ties"] += sale.price == midpoint
        counts["labels"] += 1
        counts["positives"] += label
        splits[split].append({
            "bbl": sale.bbl, "sale_date": sale.day, "comparison_count": count,
            "label": label, **build_features(lot, sale.day),
        })

    for year, counts in ((2024, counts_2024), (2025, counts_2025)):
        print(f"{year}: {dict(counts)}")
    print(f"2025 labelled total: {sum(map(len, splits.values()))}")
    for name, rows in splits.items():
        counts = split_counts[name]
        share = counts["positives"] / len(rows) if rows else 0
        print(f"{name}: {dict(counts)}, positive share {share:.2%}")

    example = lots[example_bbl]
    example_day = date(2025, 6, 15)
    example_zip = zip_code(example["zipcode"])
    if example["address"].strip() != "91-11 68 AVENUE" or example_zip != "11375":
        raise ValueError("Unexpected PLUTO address or ZIP for the Forest Hills example")
    print("Forest Hills:", example["address"], comparison_stats(example_day, *indexes[example_zip]),
          build_features(example, example_day))
    for name, rows in splits.items():
        with (DATA / f"{name}.csv").open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    build()
