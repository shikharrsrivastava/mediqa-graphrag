import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from clinical_graph import parse
from recover_v3 import build, repair


class RecoveryTests(unittest.TestCase):
    def test_preserve(self):
        for text, rows in [
            ("no fever.", [["no fever", "fever", "symptom", "no"]]),
            ("无发热。", [["无发热", "发热", "unexpected", "无"]]),
        ]:
            kind, out = repair(text, json.dumps(rows))
            self.assertEqual("".join(r[0] for r in out), text)
            self.assertTrue(parse(text, json.dumps(out))[1])
            if kind == "unknown_role_removed":
                self.assertEqual(out[0][1:], ["", "other", ""])

    def test_unsafe(self):
        for text, raw in [
            ("no fever", '[["fever","","symptom",""]]'),
            ("no pain", '[["pain","","xyz",""]]'),
            ("2.5 mg", '[["2","","treatment",""],["5 mg","","treatment",""]]'),
            ("x", "[]"),
            ("x", "bad"),
        ]:
            self.assertEqual(repair(text, raw), ("fallback", None))

    def test_cache(self):
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "live.sqlite"
            target = Path(t) / "recovery"
            db = sqlite3.connect(path)
            db.execute("CREATE TABLE memo(k TEXT,value TEXT)")
            for i in range(160):
                s = "fabricated " + str(i)
                db.execute(
                    "INSERT INTO memo VALUES (?,?)",
                    (
                        json.dumps(["v", "extract", "task", s + "."]),
                        json.dumps(json.dumps([[s, "", "symptom", ""]])),
                    ),
                )
            db.execute(
                "INSERT INTO memo VALUES (?,?)",
                (json.dumps(["v", "judge", [], []]), "[]"),
            )
            db.commit()
            before = path.read_bytes()
            report = build(path, target)
            self.assertEqual(report["structurally_usable"], 160)
            self.assertEqual(
                len(json.loads((target / report["overlay"]).read_text())), 160
            )
            self.assertNotIn("fabricated", str(report))
            self.assertEqual(report, build(path, target))
            self.assertEqual(before, path.read_bytes())
            db.close()
