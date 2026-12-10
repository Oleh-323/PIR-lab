import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data_files import digest
from detect_drift import detect
from validate_data import validate
from version_data import version


class DataTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        self.raw = self.directory / "raw.csv"
        self.rows = [{"customerID": str(i), "gender": "Female", "SeniorCitizen": "0",
                      "tenure": "2", "MonthlyCharges": "30", "TotalCharges": "60",
                      "Churn": ["Yes", "No"][i % 2]} for i in range(10)]
        self.write()

    def write(self):
        with self.raw.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)

    def test_missing_total_as_zero(self):
        self.rows[0]["TotalCharges"] = " "
        self.write()
        self.assertEqual(validate(self.raw)["status"], "passed")
        version(self.raw, "v1", self.directory)
        with (self.directory / "churn_v1.csv").open() as stream:
            self.assertEqual(next(csv.DictReader(stream))["TotalCharges"], "0.0")

    def test_missing_tenure_fails(self):
        self.rows[0]["tenure"] = " "
        self.write()
        self.assertEqual(validate(self.raw)["status"], "failed")

    def test_invalid_label(self):
        self.rows[0]["Churn"] = "?"
        self.write()
        self.assertEqual(validate(self.raw)["status"], "failed")

    def test_immutable_version(self):
        version(self.raw, "v1", self.directory)
        meta = self.directory / "churn_v1_metadata.json"
        original_hash = digest(meta)
        version(self.raw, "v1", self.directory)
        self.assertEqual(digest(meta), original_hash)
        self.rows[0]["tenure"] = "4"
        self.write()
        with self.assertRaises(ValueError):
            version(self.raw, "v1", self.directory)
        self.assertEqual(digest(meta), original_hash)

    def test_drift_reads_supplied_file(self):
        reference = self.directory / "reference.csv"
        reference.write_bytes(self.raw.read_bytes())
        for row in self.rows:
            row["MonthlyCharges"] = "45"
        self.write()
        before = digest(self.raw)
        result = detect(reference, self.raw)
        self.assertEqual(result["features"]["MonthlyCharges"]["relative_change"], .5)
        self.assertEqual(result["status"], "drift_detected")
        self.assertEqual(before, digest(self.raw))

    def test_zero_reference(self):
        for row in self.rows:
            row["MonthlyCharges"] = "0"
        self.write()
        reference = self.directory / "reference.csv"
        reference.write_bytes(self.raw.read_bytes())
        self.assertEqual(detect(reference, self.raw)["status"], "no_drift")
        self.rows[0]["MonthlyCharges"] = "60"
        self.write()
        self.assertEqual(detect(reference, self.raw)["status"], "insufficient_data")
