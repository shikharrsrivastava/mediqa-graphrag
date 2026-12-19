import unittest

from conflicts import compare


class Cues(unittest.TestCase):
    def test_polarity(self):
        self.assertTrue(compare("There is swelling", "Swelling is absent")[1])
        self.assertTrue(compare("患者没有渗液", "有渗液")[1])
        self.assertFalse(compare("There is no numbness", "Numbness is absent")[1])

    def test_uncertainty(self):
        for a, b in [
            ("If you develop a fever", "No fever"),
            ("若出现流脓", "没有流脓"),
            ("No itching", "No discharge"),
            ("No evidence of worsening pain", "Pain has improved"),
        ]:
            self.assertFalse(compare(a, b)[1])

    def test_site_and_trend(self):
        self.assertTrue(compare("Left knee", "Right knee")[-1])
        self.assertFalse(compare("Left knee", "Right elbow")[-1])
        self.assertTrue(compare("红斑扩大", "红斑消退")[-2])
        self.assertTrue(
            compare("Discharge is increasing", "Discharge has decreased")[-2]
        )
