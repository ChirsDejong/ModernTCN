import tempfile
import unittest
from pathlib import Path

from wifi_qoe.label_signals import extract
from wifi_qoe.stream import seconds


def line(t, message):
    return f"11-19 20:02:{t:02d}.125 {message}\n".encode()


def poll(t, size, packets, freq=5180, link_type=1, iface="wlan0"):
    return line(t, f"StaStateMachine: SignalPoll,bssid:ab,networkId:3,ifaceName={iface},"
                f"freq:{freq},wifiLinkType:{link_type},rssi:-61,chload:420,snr:27,"
                f"ulDelay:4,txLinkSpeed:100,rxLinkSpeed:200,txBytes:10,rxBytes:{size},"
                f"txPackets:2,rxPackets:{packets},txFailed:0")


def kernel(t, vap, msg):
    return line(t, f"<1> [MPXX][W][vap:{vap}]{msg}")


STATION = "wal_cfg80211_get_station::rssi[-61] chload[420] noise[-89] snr[27]"
SCAN = "hmac_scan_print_scan_params::Now Scan"


class LabelSignalTest(unittest.TestCase):
    def read(self, lines, kmsg=None):
        with tempfile.TemporaryDirectory() as folder:
            device = Path(folder)
            (device / "hilog").mkdir()
            (device / "hilog/hilog.001.20261119-200200.txt").write_bytes(b"".join(lines))
            if kmsg is not None:
                (device / "kmsg").mkdir()
                (device / "kmsg/hilog_kmsg.001.20261119-200200").write_bytes(b"".join(kmsg))
            t0 = int(seconds("2026-11-19 20:02:00"))
            return {t-t0: r for t, r in extract(device).items()}

    def test_missing_without_kmsg_is_distinct_from_idle(self):
        rows = self.read([line(0, "wlan0: Event SCAN_STARTED"), poll(1, 2048, 2),
                          line(2, "heartbeat"), poll(3, 5120, 7), poll(4, 5120, 7)])
        self.assertEqual(rows[0], dict(rx=None, kib=None, scan=True, down=False,
                                       k=False, kscan=0, kms=0, roam=0))
        self.assertIsNone(rows[1]["rx"])
        self.assertIsNone(rows[2]["kib"])
        self.assertEqual((rows[3]["rx"], rows[3]["kib"]), (2.5, 1.5))
        self.assertEqual((rows[4]["rx"], rows[4]["kib"]), (0, 0))

    def test_100ms_counter_rates_use_the_same_endpoints_as_the_model(self):
        lines = [poll(i // 10, i*i*1024, i).replace(b".125", f".{i%10}00".encode()) for i in range(20)]
        rows = self.read(lines)
        self.assertIsNone(rows[0]["rx"])
        self.assertEqual((rows[1]["rx"], rows[1]["kib"]), (10, 19**2 - 9**2))

    def test_resets_switches_and_missing_hilog_do_not_produce_rate(self):
        rows = self.read([poll(0, 0, 0), poll(1, 2048, 5, 2462),
                          poll(2, 4096, 8, 2462, 2), poll(3, 2048, 12, 2462, 2),
                          poll(5, 3072, 17, 2462, 2)])
        self.assertNotIn(4, rows)
        for r in rows.values():
            self.assertEqual((r["rx"], r["kib"]), (None, None))

    def test_explicit_down_without_poll_and_reconnect(self):
        rows = self.read([poll(0, 0, 0), line(1, "wlan0: CTRL-EVENT-DISCONNECTED"),
                          line(2, "heartbeat"), line(3, "wlan0: CTRL-EVENT-CONNECTED"),
                          poll(3, 3000, 8)])
        self.assertTrue(rows[1]["down"] and rows[2]["down"])
        self.assertFalse(rows[3]["down"])
        self.assertIsNone(rows[3]["rx"])

    def test_match_only_unique_same_second_main_interface(self):
        rows = self.read([poll(0, 0, 0), poll(1, 1024, 3),
                          poll(1, 9000, 80, iface="wlan1"), line(1, "wlan1: Event SCAN_STARTED"),
                          poll(2, 2048, 5), line(3, "heartbeat")],
                         [kernel(1, 2, STATION), kernel(1, 2, SCAN), kernel(1, 3, SCAN),
                          kernel(1, 2, "hmac_scan_print_scan_record_info::scan comp duration time:203ms"),
                          kernel(1, 2, "hmac_roam_main_change_state::[0]->[1]"),
                          kernel(2, 2, STATION), kernel(2, 3, STATION), kernel(2, 2, SCAN),
                          kernel(3, 2, STATION), kernel(4, 2, STATION)])
        self.assertEqual(rows[1], dict(rx=3, kib=1, scan=False, down=False,
                                       k=True, kscan=1, kms=203, roam=1))
        self.assertFalse(rows[2]["k"])
        self.assertEqual(rows[2]["kscan"], 0)
        self.assertFalse(rows[3]["k"])
        self.assertNotIn(4, rows)
