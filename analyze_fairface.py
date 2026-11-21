#!/usr/bin/env python3
"""Podsumowuje rozkład etykiet FairFace bez ładowania obrazów."""

import argparse
import csv
import json
import zipfile
from collections import Counter
from contextlib import contextmanager
from pathlib import Path


REQUIRED_COLUMNS = {"age", "gender", "race"}
LABEL_COLUMNS = ("gender", "age", "race")
MISSING_LABEL = "(brak danych)"


@contextmanager
def open_labels(data_root, split):
    """Otwiera CSV ze wskazanego katalogu FairFace lub archiwum ZIP."""
    data_root = Path(data_root)
    csv_name = f"{split}_labels.csv"

    if data_root.is_dir():
        csv_path = data_root / csv_name
        with csv_path.open("r", encoding="utf-8-sig", newline="") as csv_file:
            yield csv_file
        return

    if not data_root.is_file():
        raise FileNotFoundError(f"Nie znaleziono danych: {data_root}")
    if not zipfile.is_zipfile(data_root):
        raise ValueError(f"Ścieżka nie jest katalogiem ani archiwum ZIP: {data_root}")

    with zipfile.ZipFile(data_root) as archive:
        matches = [
            name for name in archive.namelist()
            if Path(name).name.lower() == csv_name.lower()
        ]
        if not matches:
            raise FileNotFoundError(f"Archiwum nie zawiera pliku {csv_name}")
        if len(matches) > 1:
            raise ValueError(
                f"Archiwum zawiera kilka plików {csv_name}: {', '.join(matches)}"
            )
        with archive.open(matches[0]) as binary_file:
            import io

            with io.TextIOWrapper(binary_file, encoding="utf-8-sig", newline="") as csv_file:
                yield csv_file


def analyze_split(data_root, split):
    """Zwraca liczebności i procenty etykiet dla jednego podzbioru."""
    with open_labels(data_root, split) as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None:
            raise ValueError(f"Plik {split}_labels.csv jest pusty lub nie ma nagłówka")

        normalized_names = {name.strip().lower() for name in reader.fieldnames}
        missing_columns = REQUIRED_COLUMNS - normalized_names
        if missing_columns:
            raise ValueError(
                f"Brak wymaganych kolumn w {split}_labels.csv: "
                f"{', '.join(sorted(missing_columns))}"
            )

        column_names = {name.strip().lower(): name for name in reader.fieldnames}
        counts = {column: Counter() for column in LABEL_COLUMNS}
        total = 0
        for row in reader:
            total += 1
            for column in LABEL_COLUMNS:
                value = (row.get(column_names[column]) or "").strip()
                counts[column][value or MISSING_LABEL] += 1

    if total == 0:
        raise ValueError(f"Plik {split}_labels.csv nie zawiera żadnych rekordów")

    distributions = {}
    for column, category_counts in counts.items():
        distributions[column] = {
            category: {
                "count": count,
                "percentage": count / total * 100,
            }
            for category, count in sorted(
                category_counts.items(), key=lambda item: item[0].casefold()
            )
        }

    return {"split": split, "total": total, **distributions}


def format_report(report):
    labels = {"gender": "Płeć", "age": "Wiek", "race": "Etykieta rasy"}
    lines = [f"\n{report['split']}: {report['total']:,} rekordów"]
    for column in LABEL_COLUMNS:
        lines.append(f"  {labels[column]}:")
        for category, values in report[column].items():
            lines.append(
                f"    {category}: {values['count']:,} "
                f"({values['percentage']:.2f}%)"
            )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Oblicza procentowy rozkład etykiet gender, age i race w FairFace."
    )
    parser.add_argument(
        "data_root",
        help="Katalog FairFace z plikami *_labels.csv lub archiwum ZIP",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "all"),
        default="all",
        help="Analizowany podzbiór (domyślnie: train i val)",
    )
    parser.add_argument(
        "--json-out",
        metavar="PLIK",
        help="Zapisz szczegółowy raport JSON do wskazanego pliku",
    )
    args = parser.parse_args()

    splits = ("train", "val") if args.split == "all" else (args.split,)
    try:
        reports = [analyze_split(args.data_root, split) for split in splits]
        for report in reports:
            print(format_report(report))
        if args.json_out:
            with Path(args.json_out).open("w", encoding="utf-8") as output:
                json.dump(reports, output, ensure_ascii=False, indent=2)
            print(f"\nZapisano raport JSON: {args.json_out}")
    except (OSError, UnicodeDecodeError, csv.Error, ValueError, zipfile.BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
