import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from wifi_qoe.data import level_of, targets
from wifi_qoe.labels import FIELDS, check_session, main, read_sessions, validate
from wifi_qoe.stream import seconds


class LabelTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for key in ("dev", "held", "new"):
            logs = self.root / key / "hilog"
            logs.mkdir(parents=True)
            (logs / "hilog.000.20261201-120000.txt").write_text(
                f"12-01 12:00:00.000 {key}\n12-01 12:00:19.999 {key}\n", encoding="utf-8")
        self.cases = self.write("cases.csv", self.row("dev"))
        self.held = self.write("holdout.csv", self.row("held"))

    def row(self, key, **changes):
        data = dict(session=key, group=key, path=key,
                    window_start="2026-12-01 12:00:00.000", window_end="2026-12-01 12:00:10.000",
                    start="2026-12-01 12:00:04.100", end="2026-12-01 12:00:05.900",
                    confidence="high", kind="buffer", source="player.csv#12")
        return {**data, **changes}

    def write(self, name, *rows):
        path = self.root / name
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def check_add(self, *rows):
        return validate(self.root, self.cases, self.held, self.write("add.csv", *rows))

    def test_template_labels_match_training_seconds(self):
        sessions = read_sessions(Path(__file__).with_name("label_template.csv"))
        for name, rows in sessions.items():
            check_session(name, rows)
            self.assertEqual(level_of(rows), "high")
            t = np.arange(seconds(rows[0]["window_start"]), seconds(rows[0]["window_end"]))
            y = targets(t, rows)
            expected = (23, 3, 4) if name == "demo_video" else (60, 0, 0)
            self.assertEqual(tuple(int((y == v).sum()) for v in (0, 1, -1)), expected)

    def test_new_session_merge_does_not_overwrite(self):
        r = self.row("new", confidence="normal", kind="normal")
        r.update(start=r["window_start"], end=r["window_end"])
        add = self.write("add.csv", r)
        original = self.cases.read_bytes()
        output = self.root / "merged.csv"
        args = ["labels", "--root", str(self.root), "--cases", str(self.cases),
                "--holdout", str(self.held), "--add", str(add), "--out", str(output)]
        with patch.object(sys, "argv", args), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            main()
            with self.assertRaises(SystemExit) as failure:
                main()
            self.assertNotEqual(failure.exception.code, 0)
        self.assertEqual(self.cases.read_bytes(), original)
        development, held = validate(self.root, output, self.held)
        self.assertEqual(development, [self.row("dev"), r])
        self.assertEqual(held, [self.row("held")])

    def test_conflicting_labels_or_malformed_times(self):
        for changes in ({"confidence": "ignore"}, {"confidence": "normal", "kind": "normal"},
                        {"confidence": "unknown"}, {"source": ""}, {"kind": "dns_timeout"},
                        {"end": "2026-12-01 12:00:01.123"}, {"start": "2026-12-01 12:00:01"},
                        {"end": "2026-12-01 12:00:10.001"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.check_add(self.row("new", **changes))
        for conflicting in ({"confidence": "ignore"}, {"confidence": "probe"}, {"group": "other"}, {}):
            with self.subTest(conflicting=conflicting), self.assertRaises(ValueError):
                self.check_add(self.row("new"), self.row("new", **conflicting))

    def test_reject_alias_duplicate_path_or_group_leaks(self):
        for changes in ({"path": "hel*"}, {"group": "held"}, {"session": "dev"},
                        {"path": "dev", "group": "dev"}, {"path": "../dev"}, {"path": "*"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.check_add(self.row("new", **changes))

    def test_raw_log_outside_window(self):
        with self.assertRaisesRegex(ValueError, "hilog"):
            self.check_add(self.row("new", window_end="2026-12-01 12:00:30.000",
                                    start="2026-12-01 12:00:21.000", end="2026-12-01 12:00:22.000"))

    def test_unsupervised_probes_may_share_a_holdout_recording(self):
        probe = self.row("new", path="held", confidence="probe", kind="roam_timeout")
        self.check_add(probe)
        with self.assertRaisesRegex(ValueError, "留出"):
            validate(self.root, self.cases, self.write("bad_holdout.csv", probe))

    def test_excluded_interval_can_touch_an_event(self):
        r = self.row("new")
        self.check_add(r, self.row("new", start=r["end"], end=r["window_end"], confidence="ignore"))
