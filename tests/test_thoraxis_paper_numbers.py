import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NUMBERS = ROOT / 'reports/original_512/thoraxis_30/paper_numbers.json'


class PaperNumbersTest(unittest.TestCase):
    def test_numbers_match_saved_predictions(self):
        result = subprocess.run([sys.executable, 'scripts/build_thoraxis_paper_numbers.py', '--check-only'],
                                cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_headline_values(self):
        n = json.loads(NUMBERS.read_text())
        self.assertAlmostEqual(n['primary']['contrast_mean_official_minus_mixed_R80'], 0.10663430420711978, places=12)
        self.assertEqual(n['primary']['contrasts_positive'], 25)
        self.assertAlmostEqual(n['arms']['official']['specificity_test'], 0.49004329004329, places=12)
        self.assertAlmostEqual(n['arms']['mixed']['specificity_test'], 0.9232900432900434, places=12)
        self.assertAlmostEqual(n['source_cnn']['oof_auroc'], 0.8685048877927216, places=12)


if __name__ == '__main__':
    unittest.main()
