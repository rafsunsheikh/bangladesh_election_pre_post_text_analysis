"""Run with: python -m unittest discover -s tests"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from location_analytics import normalize_location  # noqa: E402


class NormalizeLocationTest(unittest.TestCase):
    def test_bogura_matches_in_both_unicode_spellings(self):
        precomposed = "বগুড়া"         # ড় as one code point
        decomposed = "বগুড়া"    # ড + nukta, as in the data
        self.assertEqual(normalize_location(precomposed), "Bogura")
        self.assertEqual(normalize_location(decomposed), "Bogura")

    def test_mymensingh_matches_in_both_unicode_spellings(self):
        precomposed = "ময়মনসিংহ"
        decomposed = "ময়মনসিংহ"
        self.assertEqual(normalize_location(precomposed), "Mymensingh")
        self.assertEqual(normalize_location(decomposed), "Mymensingh")

    def test_latin_names_and_district_suffix(self):
        self.assertEqual(normalize_location("  bogra "), "Bogura")
        self.assertEqual(normalize_location("ঢাকা জেলা"), "Dhaka")

    def test_empty_values_give_none(self):
        self.assertIsNone(normalize_location(""))
        self.assertIsNone(normalize_location("nan"))
        self.assertIsNone(normalize_location(None))


if __name__ == "__main__":
    unittest.main()
