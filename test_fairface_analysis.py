import csv
import tempfile
import unittest
import zipfile
from pathlib import Path

from analyze_fairface import analyze_split


class FairFaceAnalysisTests(unittest.TestCase):
    def test_analyzes_directory_csv_and_counts_missing_labels(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "train_labels.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=["file", "age", "gender", "race"])
                writer.writeheader()
                writer.writerows([
                    {"file": "1.jpg", "age": "20-29", "gender": "Female", "race": "White"},
                    {"file": "2.jpg", "age": "30-39", "gender": "Male", "race": "Black"},
                    {"file": "3.jpg", "age": "20-29", "gender": "", "race": "White"},
                ])

            report = analyze_split(temp_dir, "train")

        self.assertEqual(report["total"], 3)
        self.assertEqual(report["gender"]["Female"]["percentage"], 100 / 3)
        self.assertEqual(report["gender"]["(brak danych)"]["count"], 1)
        self.assertEqual(report["race"]["White"]["percentage"], 200 / 3)

    def test_reads_labels_from_zip(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            archive_path = Path(temp_dir) / "fairface.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr(
                    "FairFace/val_labels.csv",
                    "file,age,gender,race\n1.jpg,3-9,Female,East Asian\n",
                )

            report = analyze_split(archive_path, "val")

        self.assertEqual(report["total"], 1)
        self.assertEqual(report["race"]["East Asian"]["percentage"], 100)


if __name__ == "__main__":
    unittest.main()
