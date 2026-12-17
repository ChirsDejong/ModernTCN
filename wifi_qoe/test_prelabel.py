"""Player-side evidence is isolated from both network observations and model scores."""
import tempfile
import unittest
from pathlib import Path

from wifi_qoe.prelabel import extract
from wifi_qoe.stream import seconds


ZERO = seconds("2026-12-01 15:52:00")


def at(t, msg, pid=77):
    return f"12-01 15:52:{t:06.3f} {pid} 22 I A00000/example.app/{msg}\n".encode()


def freeze(a, b, duration=None):
    us = int(ZERO - 8 * 3600) * 1_000_000 + round(a*1e6)
    d = round((b-a if duration is None else duration) * 1e6)
    return at(b, f"XPERF: AVCODEC_JANK_FAULT msg:#LAST_FLUSH_TIME:{us}#DURATION:{d}")


class PrelabelTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.device = Path(temp.name)
        self.directory = self.device / "hilog"
        self.directory.mkdir()

    def run_files(self, *chunks):
        # Make the rotation number wrap between files, so lexical sort breaks the pair.
        for i, chunk in enumerate(chunks):
            name = f"hilog.{(999 + i) % 1000:03d}.20261201-1552{i:02d}.txt"
            (self.directory / name).write_bytes(b"".join(chunk))
        return extract(self.device)

    def test_prefer_player_notification_across_rotations_over_state_and_freeze(self):
        items = self.run_files(
            [at(1, "ttmn: [s-2] enterbuffering : 1"),
             at(1.35, "ttmn: [s-2] --->send buffering start event")],
            [at(2.1, "ttmn: [s-2] enterbuffering : 0"),
             at(2.15, "ttmn: [processBufferingEnded] [s-2] buffering end"), freeze(1, 2.16)])
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["kind"], "buffer")
        self.assertEqual(items[0]["start"], ZERO + 1.35)
        self.assertEqual(items[0]["end"], ZERO + 2.15)
        self.assertEqual(items[0]["source"], "hilog.999:2-hilog.000:2")
        self.assertNotIn("example.app", str(items))

    def test_do_not_cross_streams_processes_or_focus_loss(self):
        items = self.run_files([
            at(1, "ttmn: [s-2] enterbuffering : 1"),
            at(2, "ttmn: [s-3] enterbuffering : 0"),
            at(3, "ttmn: [s-2] enterbuffering : 0", pid=88),
            at(4, "WiFi: OnForegroundApplicationChanged bundleName: example.app, uid: 1, state: 2, isFocused: 0"),
            at(5, "ttmn: [s-2] enterbuffering : 0"),
            at(6, "ttmn: [s-4] enterbuffering : 1"),
            at(7, "ttmn: [s-4] enterbuffering : 0"),
            at(8, "ttmn: [s-5] enterbuffering : 1"),
            at(8.1, "ttmn: [s-5] enterbuffering : 0")])
        self.assertEqual([(v["start"], v["end"]) for v in items], [(ZERO+6, ZERO+7)])

    def test_stale_timestamp_mismatched_duration_and_duplicate_surface(self):
        items = self.run_files([freeze(-90, 1), freeze(2, 4, duration=8), freeze(5, 7),
                                freeze(6, 7.6), freeze(5, 7),
                                at(8, "XPERF: AVCODEC_JANK_FAULT msg:#LAST_FLUSH_TIME:0#DURATION:999999")])
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["kind"], "freeze")
        self.assertEqual((items[0]["start"], items[0]["end"]), (ZERO+5, ZERO+7.6))

    def test_player_error_is_not_a_recovery(self):
        items = self.run_files([
            at(1, "TBPlayer: [log_a] PlayerCoreEventType::kCoreBufferingStarted"),
            at(2, "TBPlayer: [log_b] PlayerCoreEventType::kCoreBufferingEnded"),
            at(3, "TBPlayer: [log_a] PlayerCoreEventType::kCoreError"),
            at(4, "TBPlayer: [log_a] PlayerCoreEventType::kCoreBufferingEnded")])
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["end"], ZERO+3)
        self.assertIn("恢复时间未知", items[0]["evidence"])

    def test_never_bridge_missing_files_or_infer_labels_from_network(self):
        items = self.run_files([at(1, "ttmn: [s-9] enterbuffering : 1")],
                               [at(20, "ttmn: [s-9] enterbuffering : 0"),
                                at(21, "wlan0: CTRL-EVENT-DISCONNECTED NisPsSlow:1"),
                                at(22, "ttmn: [s-9] enterbuffering : 1")],
                               [], [b"bad header\n", at(23, "ttmn: [s-9] enterbuffering : 0"),
                                    b"invalid tail\n"])
        self.assertEqual(items, [])
