import unittest

from wifi_qoe.kmsg import parse_kmsg, wlan0_kmsg


SIGNAL = (-61, 420, 27)
STATION = b"wal_cfg80211_get_station::rssi[-61] chload[420] noise[-89] snr[27]"
SCAN = b"hmac_scan_print_scan_params::Now Scan channel_num[5] in [20]ms"
COMPLETE = b"hmac_scan_print_scan_record_info::scan comp,scan_status:0, duration time:204ms."
ROAM = b"hmac_roam_main_change_state::[0]->[1]"


def record(vap, message):
    return parse_kmsg(b"11-17 17:54:20.729 <1> [123.123456] [MPXX][W][vap:%d]" % vap + message)


class KmsgTest(unittest.TestCase):
    def test_only_the_matching_vap_contributes(self):
        observations = [
            record(2, STATION),
            record(1, STATION.replace(b"420", b"421")),
            record(1, COMPLETE), record(1, ROAM),
            record(2, SCAN), record(2, ROAM), record(2, ROAM.replace(b"[1]", b"[4]")),
            record(2, b"wal_cfg80211_get_station::cost_time[10]"),
        ]
        self.assertEqual(wlan0_kmsg(observations, SIGNAL), {
            "k_station": 1, "k_scan_start": 1, "k_roam": 2, "k_station_cost": 10,
        })

    def test_scan_duration_available_at_completion_only(self):
        self.assertEqual(wlan0_kmsg([record(5, STATION), record(5, COMPLETE)], SIGNAL),
                         {"k_station": 1, "k_scan_ms": 204})
        self.assertEqual(wlan0_kmsg([record(5, COMPLETE)], SIGNAL), {})

    def test_ambiguous_or_unmatched_signal_is_excluded(self):
        observations = [record(5, STATION), record(4, STATION), record(5, SCAN)]
        self.assertEqual(wlan0_kmsg(observations, SIGNAL), {})
        self.assertEqual(wlan0_kmsg(observations, (-62, 420, 27)), {})

    def test_unattributed_events_and_invalid_signals_are_excluded(self):
        self.assertEqual(record(0, SCAN), {})
        self.assertEqual(record(1, STATION.replace(b"-61", b"100")), {})
        self.assertEqual(record(1, STATION.replace(b"-89", b"-128")), {})
        self.assertEqual(record(1, ROAM.replace(b"[0]", b"[2]")), {})
        self.assertEqual(parse_kmsg(b"[DUBAI] tcp_pkt:uid:12 rtt_high:24 avg_rtt:3 max_rtt:398"), {})
