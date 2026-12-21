"""Tests for a reviewer who only wants to mark start and end times."""
import csv
from http.client import HTTPConnection
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

from wifi_qoe.annotate import make_server, prepare
from wifi_qoe.annotation_store import Store, checked_ranges, ms, stamp


class AnnotationTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name) / "logs"
        self.work = Path(folder.name) / "work"
        log = self.root / "new" / "hilog"
        log.mkdir(parents=True)
        self.file = log / "hilog.001.20261201-100000.txt"
        self.file.write_bytes(
            b"12-01 10:00:00.000 1 1 I X/A: start\n"
            b"12-01 10:00:01.123 1 1 I X/A: [s-1] send buffering start event\n"
            b"12-01 10:00:03.402 1 1 I X/A: [s-1] processBufferingEnded\n"
            b"12-01 10:00:16.000 1 1 I X/A: end\n")
        self.store = Store(self.root, self.work)
        self.name, = self.store.meta
        self.lo = ms("2026-12-01 10:00:00.000")

    def test_no_suggestions_are_silently_accepted(self):
        rows = prepare(self.store)
        self.assertEqual(rows[0]["suggestions"], 1)
        self.assertEqual(rows[0]["matched_kmsg_seconds"], 0)
        packet = self.store.load(self.name)
        self.assertFalse(packet["kernel"])
        self.assertEqual(packet["draft"]["ranges"], [])
        with self.assertRaises(ValueError):
            self.store.save(self.name, packet["draft"], export=True)
        self.assertFalse((self.work / "exports").exists())

    def test_save_edit_delete_and_export_only_selected_periods(self):
        before = self.file.read_bytes()
        draft = self.store.load(self.name)["draft"]
        draft["ranges"] = [dict(start=self.lo+8200, end=self.lo+12000)]
        self.store.save(self.name, draft)
        with self.assertRaisesRegex(ValueError, "另一页"):
            self.store.save(self.name, draft)
        draft = Store(self.root, self.work).load(self.name)["draft"]
        draft["ranges"][0]["end"] = self.lo+9170
        result = self.store.save(self.name, draft, export=True)
        with Path(result["path"]).open(encoding="utf-8-sig", newline="") as f:
            self.assertEqual(list(csv.DictReader(f)), [
                dict(session=self.name, start="2026-12-01 10:00:08.200", end="2026-12-01 10:00:09.170")])
        result["ranges"] = []
        self.store.save(self.name, result)
        self.assertEqual(self.store.load(self.name)["draft"]["ranges"], [])
        self.assertEqual(before, self.file.read_bytes())

    def test_boundaries_and_sorting(self):
        clip = dict(lo=100, hi=900)
        a, b = dict(start=100, end=500), dict(start=500, end=900)
        self.assertEqual(checked_ranges(clip, [b, a]), [a, b])
        for v in ((99, 200), (700, 700), (201, 200), (600, 902), (200, 800)):
            with self.assertRaises(ValueError):
                checked_ranges(clip, [a, dict(start=v[0], end=v[1])])
        self.assertEqual(stamp(self.lo + 1), "2026-12-01 10:00:00.001")

    def test_single_capture_and_hilog_directory_share_the_existing_draft(self):
        other = self.root / "other" / "hilog"
        other.mkdir(parents=True)
        (other / self.file.name).write_bytes(self.file.read_bytes())
        ranges = [dict(start=self.lo+1000, end=self.lo+2000)]
        self.store.save(self.name, dict(revision=0, ranges=ranges))
        for source in (self.file.parent.parent, self.file.parent):
            store = Store(source, self.work, single=True)
            self.assertEqual(list(store.meta), [self.name])
            self.assertEqual(store.load(self.name)["draft"]["ranges"], ranges)
        with self.assertRaisesRegex(ValueError, "--work"):
            Store(self.file.parent, self.file.parent, single=True)

    def test_single_file_without_year_and_header_preamble(self):
        file = self.root / "capture.txt"
        file.write_bytes(b"device log\n" + self.file.read_bytes())
        with self.assertRaisesRegex(ValueError, "--year"):
            Store(file, self.work, single=True)
        for year in (2025, 2026):
            store = Store(file, self.work, single=True, year=year)
            name, = store.meta
            packet = store.load(name)
            start = ms(f"{year}-12-01 10:00:00")
            self.assertEqual(packet["meta"]["lo"], start)
            self.assertEqual(packet["candidates"][0]["start"], start+1123)
            self.assertEqual(packet["obs"][0][0], start)

    def test_reviewed_export_requires_confirmation_and_includes_window_bounds(self):
        draft = dict(revision=0, ranges=[], reviewed="false")
        with self.assertRaisesRegex(ValueError, "核对"):
            self.store.save(self.name, draft, export=True)
        for ranges, level in (([], "normal"), ([dict(start=self.lo+1000, end=self.lo+2000)], "high")):
            draft.update(ranges=ranges, reviewed=True)
            draft = self.store.save(self.name, draft, export=True)
            self.assertNotIn("reviewed", draft)
            with Path(draft["path"]).open(encoding="utf-8-sig", newline="") as f:
                row, = csv.DictReader(f)
            self.assertEqual(row["confidence"], level)
            self.assertEqual(row["window_start"], stamp(self.lo))
            self.assertEqual(row["window_end"], stamp(self.lo+16001))
            self.assertEqual(row["start"], stamp(self.lo+1000 if ranges else self.lo))
            self.assertEqual(row["end"], stamp(self.lo+2000 if ranges else self.lo+16001))

    def test_replay_only_accepts_the_current_export_inside_work(self):
        draft = self.store.save(self.name, dict(revision=0, ranges=[], reviewed=True), export=True)
        self.assertEqual(self.store.exported_csv(self.name, 1), Path(draft["path"]))
        self.store.save(self.name, draft)
        for revision in (1, 2):
            with self.assertRaisesRegex(ValueError, "重新导出"):
                self.store.exported_csv(self.name, revision)
        draft["path"] = str(self.file)
        self.store.draft_path(self.name).write_text(json.dumps(draft), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "路径无效"):
            self.store.exported_csv(self.name, 1)

    def test_server_validates_origin_and_session(self):
        with make_server(self.store) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                client = HTTPConnection(server.host, timeout=3)
                def post(name, headers, path="/window", **data):
                    client.request("POST", path, json.dumps({"name": name, **data}), headers)
                    response = client.getresponse()
                    response.read()
                    return response.status
                headers = {"X-QoE": server.token}
                self.assertEqual(post(self.name, headers), 403)
                headers["Origin"] = "http://" + server.host
                self.assertEqual(post("../hello", headers), 400)
                self.assertEqual(post(self.name, headers), 200)
                with patch("wifi_qoe.intake.run", side_effect=RuntimeError("missing model")) as run:
                    draft = dict(revision=0, reviewed=True, ranges=[])
                    self.assertEqual(post(self.name, headers, "/export", draft=draft), 200)
                    run.assert_not_called()
                    labels = self.store.exported_csv(self.name, 1)
                    before = labels.read_bytes()
                    self.assertEqual(post(self.name, headers, "/replay", revision=1, out=str(self.root)), 400)
                    run.assert_called_once_with(self.file.parent.parent.resolve(), labels.with_suffix(""),
                                                labels=labels, year=None)
                    self.assertEqual(labels.read_bytes(), before)
                client.close()
            finally:
                server.shutdown()
                thread.join(timeout=2)
