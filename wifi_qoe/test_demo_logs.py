"""The demo bundle works without local captures and never replaces training inputs."""
import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from wifi_qoe import data, log_paths, prepare
from wifi_qoe.__main__ import main
from wifi_qoe.annotation_store import Store
from wifi_qoe.check_demo import ALLOWED, privacy_check
from wifi_qoe.pack_demo import Projector
from wifi_qoe.test_label_signals import STATION, kernel, poll


class DemoLogsTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        base = Path(folder.name).resolve()
        self.raw = base / "上网慢日志"
        self.demo = base / "demo_logs"
        self.device = self.demo / "a"
        self.pattern = data.cases()["taobao_w1"][0]["path"]
        env = patch.multiple(log_paths, ORIGINAL=self.raw, DEMO=self.demo)
        env.start()
        self.addCleanup(env.stop)
        (self.device / "hilog").mkdir(parents=True)
        (self.device / "kmsg").mkdir()
        (self.demo / "index.json").write_text(
            json.dumps({"devices": {self.pattern: "a"}}), encoding="utf-8")
        (self.device / "hilog/hilog.001.20261119-200200.txt").write_bytes(
            poll(0, 0, 0) + poll(1, 500, 2))
        (self.device / "kmsg/hilog_kmsg.001.20261119-200200").write_bytes(kernel(1, 2, STATION))

    def test_default_missing_empty_and_explicit_demo(self):
        self.assertEqual(data.device_path(self.raw, self.pattern), self.device)
        self.raw.mkdir()
        self.assertEqual(data.device_path(self.raw, self.pattern), self.device)
        self.assertEqual(data.device_path(self.demo, self.pattern), self.device)
        with self.assertRaises(ValueError):
            data.device_path(self.raw.parent / "custom", self.pattern)
        store = Store(self.raw, self.raw.parent / "drafts")
        packet = store.load("taobao_w1")
        self.assertTrue(packet["kernel"])
        self.assertTrue(packet["obs"][-1][5])

    def test_playback_input_and_isolated_cache(self):
        argv = ["wifi_qoe", "--root", str(self.raw), "--case", "taobao_w1"]
        with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(main(), 0)
        self.assertIn("2026-11-19 20:02:01", out.getvalue())
        self.assertTrue(out.getvalue().strip().endswith("模型,0,NA"))
        # Only indexed excerpts belong in the bundled replay, even with personal captures nearby.
        extra = self.demo / "LOG_private" / "hilog"
        extra.mkdir(parents=True)
        (extra / "hilog.001.txt").write_bytes(b"unrelated capture")
        with patch.object(prepare, "WORK", self.raw.parent / "cache"), redirect_stdout(io.StringIO()):
            prepare.extract(self.raw)
            cache = prepare.cache_name(self.device, self.raw)
            self.assertTrue(cache.is_file())
            self.assertTrue(cache.name.startswith("demo-"))
        for root in (self.raw, self.demo):
            with self.assertRaisesRegex(ValueError, "演示切片"):
                data.samples(root)

    def test_qoe_slow_printed_for_replay_and_stdin(self):
        source, = (self.device / "hilog").glob("hilog.*.txt")
        payload = (poll(0, 0, 0) + b"11-19 20:02:00.200 networkQoeChanged:level=4,channel=2\n"
                   b"11-19 20:02:00.800 networkQoeChanged:level=5,channel=2\n"
                   + poll(1, 500, 2) + b"11-19 20:02:01.200 WifiProService: WIFIPRO_QOE_SLOW received\n"
                   b"11-19 20:02:01.900 WifiNetworkMgrExt: detect qoe slow, notify dps\n"
                   + poll(2, 750, 3) + b"11-19 20:02:02.300 networkQoeChanged:level=4,channel=2\n"
                   + poll(3, 850, 4))
        source.write_bytes(payload)
        for mode in ([], ["--adaptive"], ["--half-second"]):
            for path in (str(self.device), "-"):
                argv = ["wifi_qoe", "--input", path, "--year", "2026", *mode]
                with self.subTest(mode=mode, path=path), patch.object(sys, "argv", argv), \
                        patch.object(sys, "stdin", buffer=io.BytesIO(payload)), redirect_stdout(io.StringIO()) as out:
                    self.assertEqual(main(), 0)
                    rows = list(csv.DictReader(io.StringIO(out.getvalue())))
                    expected = ["0", "0", "1", "1", "0", "NA"] if "--half-second" in mode else ["0", "1", "0", "NA"]
                    self.assertEqual([r["QOE_SLOW"] for r in rows], expected)

    def test_replay_cache_keeps_native_qoe_outside_features(self):
        source, = (self.device / "hilog").glob("hilog.*.txt")
        with source.open("ab") as f:
            f.write(b"11-19 20:02:01.824 AdaBoostPredict# Ada,index:2,NisPsSlow:1,NProba:663,rssi:-61,rtt:0\n")
            f.write(b"11-19 20:02:01.825 networkQoeChanged:level=4,channel=2\n")
            f.write(b"11-19 20:02:01.910 WifiProService: WIFIPRO_QOE_SLOW received\n")
            f.write(b"11-19 20:02:01.940 WifiProStateMachine: wifi to wifi, app qoe slow\n")
        with patch.object(prepare, "WORK", self.raw.parent / "cache"), redirect_stdout(io.StringIO()):
            prepare.extract(self.raw)
            with np.load(prepare.cache_name(self.device, self.raw)) as f:
                self.assertEqual(f["qoe"].tolist(), [[-1, -1, -1], [824, 1, 663]])
                self.assertEqual(f["report"].tolist(), [[-1, -1], [825, 4]])
                self.assertEqual(f["lag"].tolist(), [[-1, 0], [910, 1]])
                self.assertEqual(f["slow_events"].tolist(), [[-1, -1], [910, 940]])
                self.assertEqual(f["polls"].tolist(), [1, 1])
                self.assertEqual(f["x"].shape, (2, len(prepare.FUSED)))

    def test_project_wifi_report_without_identifiers_or_measurements(self):
        msg = (b"NetMgrEnhanced: QOE: networkQoeChanged:123,0,5,1,200,750,0,349,1,2,"
               b"2,1,4,0,0,350,0,-62,4,349,0,2000,52000,3945,10,98,50,0,[2,-83,831,3935]")
        projected = Projector().hilog(msg)
        self.assertEqual(projected, "networkQoeChanged:level=5,channel=2")
        self.assertTrue(ALLOWED["hilog"].fullmatch(projected.encode()))
        self.assertFalse(ALLOWED["hilog"].fullmatch(projected.encode() + b",uid=123"))

    def test_original_takes_precedence_and_no_mixing(self):
        original = self.raw / "logs/淘宝卡顿test/co+test"
        (original / "hilog").mkdir(parents=True)
        (original / "hilog/hilog.000.20261119-200200.txt").write_bytes(poll(0, 0, 0))
        self.assertEqual(data.device_path(self.raw, self.pattern), original)
        self.assertEqual(log_paths.replay_root(self.raw), self.raw)
        with self.assertRaises(ValueError):
            data.device_path(self.raw, "missing")

    def test_bad_index_entry_cannot_escape_the_demo_directory(self):
        (self.demo / "index.json").write_text(
            json.dumps({"devices": {self.pattern: "../other"}}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "越界"):
            data.device_path(self.raw, self.pattern)


class ProjectionTest(unittest.TestCase):
    def test_pro_event_source_survives_projection_without_trace_fields(self):
        project = Projector().hilog
        for msg in ("WifiHasNetState-msgCode=13 is received.", "wifi to wifi, app qoe slow"):
            result = project(f"WifiProStateMachine: [0 a1 2]{msg}".encode())
            self.assertEqual(result, "WifiProStateMachine: " + msg)
            self.assertTrue(ALLOWED["hilog"].fullmatch(result.encode()))
            self.assertFalse(ALLOWED["hilog"].fullmatch(result.encode() + b",uid=123"))
        self.assertIsNone(project(b"WifiProStateMachine: wifi to wifi, app qoe slow, try scan"))

    def test_channel_decisions_survive_sanitization_without_rtt(self):
        project = Projector().hilog
        raw = (b"QOE: AdaBoostPredict# Ada,index:2,NisPsSlow:1,NProba:663,"
               b"rssi:-65,noise:-83,chload:723,uldelay:779,rtt:0,uid:999")
        expected = (b"AdaBoostPredict# Ada,index:2,NisPsSlow:1,NProba:663,"
                    b"rssi:-65,chload:723,uldelay:779,rtt:0")
        self.assertEqual(project(raw).encode(), expected)
        self.assertTrue(ALLOWED["hilog"].fullmatch(expected))
        self.assertFalse(ALLOWED["hilog"].fullmatch(expected + b",uid:999"))
        self.assertFalse(ALLOWED["hilog"].fullmatch(expected.replace(b"663", b"1001")))
        self.assertNotIn("NProba", project(raw.replace(b"663", b"1001")))
        self.assertIsNone(project(raw.replace(b"index:2", b"index:0")))
        minimal = b"AdaBoostPredict# Ada,index:2,NisPsSlow:0,rssi:-65"
        self.assertEqual(project(minimal).encode(), minimal)
        self.assertTrue(ALLOWED["hilog"].fullmatch(minimal))
        app = raw.replace(b"Ada,index", b"Ada_app,index").replace(b"rtt:0", b"rtt:80")
        self.assertEqual(project(app), "AdaBoostPredict# Ada_app,index:2,rssi:-65,chload:723,uldelay:779,rtt:80")

    def test_explicit_primary_interface_is_kept_without_connection_callback(self):
        project = Projector().hilog
        self.assertTrue(project(poll(0, 0, 0)).endswith(",ifName=wlan0"))
        self.assertIsNone(project(poll(0, 0, 0, iface="wlan1")))


class BundledCaptureTest(unittest.TestCase):
    def test_all_cases_resolve_and_only_replay_fields_are_published(self):
        groups = {r[0]["path"] for r in [*data.cases().values(), *data.cases("holdout.csv").values()]}
        for pattern in groups:
            folder = data.device_path(log_paths.DEMO, pattern)
            self.assertTrue(any((folder / "hilog").glob("hilog.*.txt")))
            self.assertEqual(privacy_check(folder), 0)
