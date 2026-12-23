"""USB and local dashboard tests. No physical device is needed or contacted."""
import io
import json
import queue
import threading
import unittest
from datetime import datetime
from http.client import HTTPConnection
from unittest.mock import Mock, patch

import torch

from wifi_qoe import live, live_stream
from wifi_qoe.hdc import relevant, normalize
from wifi_qoe.model import HERE
from wifi_qoe.predict import Predictor
from wifi_qoe.stream import seconds
from wifi_qoe.test_label_signals import poll as main_poll
from wifi_qoe.test_qoe import START, line, poll, raw, tenth


def decisions(rows):
    """Replay scores and metadata must agree, independent of CPU scheduling."""
    result = []
    for row in rows:
        clean = {k: v for k, v in row.items() if k not in ("infer_ms", "qoe_slow", "trees", "field_trial")}
        if "trees" in row:
            clean["trees"] = {k: {f: v for f, v in tree.items() if f != "infer_ms"}
                              for k, tree in row["trees"].items()}
        result.append(clean)
    return result


class LiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model = Predictor()

    def setUp(self):
        self.monitor = live.Monitor(self.model, HERE.parent / "上网慢日志")
        self.addCleanup(self.monitor.command, "stop")

    def test_stale_data_unbound_poll_and_missing_measurements(self):
        session = live.Session("usb", self.model, HERE)
        session.activity(True)
        session.publish({"time": "2026-11-19 20:02:01", "state": "unknown"})
        self.assertEqual(session.snapshot()["phase"], "stale")
        self.assertIn("wlan0", session.snapshot()["note"])
        session.quick("11-19 20:02:02.251", 1, 22, 11, "未触发")
        session.publish({"time": "2026-11-19 20:02:02", "state": "good"})
        self.assertEqual(session.snapshot()["phase"], "live")
        session.last_poll -= 6
        self.assertEqual(session.snapshot()["phase"], "stale")

    def test_terminal_prints_one_qoe_flag_per_settled_second_in_usb_and_demo(self):
        for mode in ("usb", "demo"):
            output = io.StringIO()
            session = live.Session(mode, self.model, HERE, output=output)
            for i, report in enumerate(((125, 5), (472, 4), None, None)):
                row = dict(time=f"2026-11-19 20:02:0{i}", state="warming", report=report)
                if i == 3:
                    row["lag"] = (600, 1)
                for ms in range(0, 1000, 100):
                    session.publish(dict(row, provisional=True, poll_ms=ms))
                session.publish(row)
            self.assertEqual(output.getvalue().splitlines(),
                             ["2026-11-19 20:02:00 QOE_SLOW=0", "2026-11-19 20:02:01 QOE_SLOW=0",
                              "2026-11-19 20:02:02 QOE_SLOW=NA", "2026-11-19 20:02:03 QOE_SLOW=1"])
            output.close()
            session.publish(dict(time="2026-11-19 20:02:04", state="unknown"))
            self.assertEqual(len(session.history), 5)

    def test_ap_baseline_follows_device_time_and_never_restarts_inference(self):
        for mode in ("usb", "demo"):
            with self.subTest(mode=mode), patch.object(live.time, "monotonic") as clock:
                s = self.monitor.session = live.Session(mode, self.model, HERE)
                with self.assertRaises(ValueError):
                    self.monitor.command("stall")
                t = seconds("2026-12-17 23:59:59")
                clock.return_value = 10
                s.update(phase="demo" if mode == "demo" else "live")
                s.activity(True, t + .125)
                s.publish(dict(time="2026-12-17 23:59:58", state="good"))
                clock.return_value = 10.25
                self.monitor.command("stall")
                self.monitor.command("stall")
                self.assertIs(self.monitor.session, s)
                self.assertFalse(s.cancel.is_set())
                self.assertTrue(s.snapshot()["can_mark"])
                self.assertIsNone(s.snapshot()["baseline"][0][1])
                # A late log and loss of primary Wi-Fi must not reset the AP clock.
                s.activity(False, t + .200)
                s.quick("12-17 23:59:59.550", None, None, None, "已断开")
                clock.return_value = 10.875
                self.monitor.command("recover")
                self.monitor.command("recover")
                row = dict(time="2026-12-17 23:59:59", state="bad", score=.72, threshold=.6, truth="未标卡顿")
                s.publish(dict(row, provisional=True, poll_ms=900))
                self.assertNotIn("manual", s.history[0])
                s.publish(row)
                s.publish(dict(time="2026-12-18 00:00:00", state="good"))
                snap = s.snapshot()
                self.assertEqual(snap["baseline"], [(int(t)*1000 + 375, int(t)*1000 + 1000)])
                self.assertEqual(snap["rows"][1], dict(row, manual=True))
                self.assertNotIn("manual", row)
                self.assertFalse(snap["rows"][2]["manual"])
                self.monitor.command("stop")
                self.assertEqual(s.snapshot()["baseline"], snap["baseline"])
                self.assertFalse(s.snapshot()["can_mark"])
                with self.assertRaises(ValueError):
                    self.monitor.command("stall")

    def test_ap_baseline_retains_short_and_long_intervals_past_chart_history(self):
        s = self.monitor.session = live.Session("usb", self.model, HERE)
        t = seconds("2026-12-17 20:45:59")
        with patch.object(live.time, "monotonic") as clock:
            clock.return_value = 1
            s.activity(True, t)
            s.publish(dict(time="2026-12-17 20:45:58", state="unknown"))
            for at, action in ((1.4, "stall"), (1.5, "recover"), (1.6, "stall"), (1.7, "recover")):
                clock.return_value = at
                self.monitor.command(action)
            s.publish(dict(time="2026-12-17 20:45:59", state="unknown"))
            self.assertTrue(s.history[-1]["manual"])
            clock.return_value = 2
            self.monitor.command("stall")
            for i in range(121):
                s.publish(dict(time=live_stream.wall(t + i + 1), state="good"))
            clock.return_value = 123
            self.monitor.command("recover")
            self.assertEqual(len(s.history), 120)
            self.assertTrue(all(row["manual"] for row in s.history))
            self.assertEqual([b-a for a,b in s.snapshot()["baseline"]], [100, 100, 121000])

    def test_device_clock_discards_backlog_bridges_short_gaps(self):
        lines = [START.replace(b"11-19", b"11-18"), START, poll(0, 100), poll(2, 180)]
        data = list(live_stream.device_lines(lines, seconds("2026-11-19 20:02:00"),
                                             threading.Event(), False, Mock(), simulated=True))
        self.assertEqual(data[0], START)
        self.assertEqual(len(data), 4)
        self.assertTrue(data[2].startswith(b"11-19 20:02:01.000 tick"))

    def test_usb_forwarding_delay_does_not_close_the_current_second_early(self):
        # Both messages arrive 500 ms after their device timestamps.
        early = main_poll(0, 10, 1)
        late = main_poll(0, 20, 2).replace(b".125", b".905")
        start = seconds("2026-11-19 20:02:00.625")
        with patch.object(live_stream, "threading", Event=threading.Event), \
                patch.object(live_stream.queue, "Queue") as channel, patch.object(live_stream, "time") as clock:
            channel.return_value.get.side_effect = [early, queue.Empty, late, queue.Empty]
            clock.monotonic.side_effect = [0, 0, .72, .78, 1.20]
            lines = live_stream.device_lines([], start, threading.Event(), False, Mock())
            self.assertEqual(next(lines), early)
            self.assertEqual(next(lines), late)
            self.assertTrue(next(lines).startswith(b"11-19 20:02:01.000 tick"))

    def test_live_scores_equal_replay_when_phone_filters_are_used(self):
        lines = [START, poll(0, 70), poll(1, 45120), line(1, "AVCODEC_JANK_FAULT"),
                 poll(2, 80000), line(3, "wlan0: CTRL-EVENT-DISCONNECTED")]
        expected = list(self.model.output(raw(lines)))
        clean = [normalize(v) for v in lines if relevant(v)]
        actual = list(live_stream.frames(live_stream.features(raw(clean)), self.model))
        for row, (_, decision) in zip(actual, expected):
            self.assertNotIn("truth", row)
            if row["state"] != "down":
                self.assertEqual(row["score"], float(decision[1]))
                self.assertEqual(row["future"], float(decision[3]))
        self.assertEqual(actual[-1]["state"], "down")
        self.assertIsNone(actual[-1]["infer_ms"])

    def test_timings_survive_coalesced_100ms_updates_without_counting_unscored_rows(self):
        session = live.Session("usb", self.model, HERE)
        lines = [START] + [tenth(i) for i in range(30)]
        lines += [line(3, "wlan0: CTRL-EVENT-DISCONNECTED"), line(10, "heartbeat")]
        ticks = [tick for i in range(23) for tick in (i*1_000_000, i*1_000_000 + 123456 + i)]
        with patch("wifi_qoe.predict.perf_counter_ns", side_effect=ticks):
            live_stream.phone_frames(iter(lines), 2026, self.model, session.cancel, session.publish, session.quick)
        snap = session.snapshot()
        rows = snap["rows"]
        self.assertEqual([r["state"] for r in rows[-2:]], ["down", "unknown"])
        self.assertEqual([r["infer_ms"] for r in rows[-2:]], [None, None])
        self.assertIsNone(snap["preview"])
        # No browser refresh until after all 20 previews and 3 settlements.
        self.assertEqual([ms for _, ms, _ in snap["timings"]], [None] + [*range(0, 1000, 100), None]*2)
        self.assertEqual([(at, cost) for at, ms, cost in snap["timings"] if ms is None],
                         [(r["time"], r["infer_ms"]) for r in rows[:3]])
        self.assertEqual([cost for _, _, cost in snap["timings"]], [(123456+i)/1_000_000 for i in range(23)])

    def test_downstream_markers_need_no_model_score_and_do_not_carry_forward(self):
        lines = [line(0, "WifiProService: WIFIPRO_QOE_SLOW received"),
                 line(0, "WifiNetworkMgrExt: detect qoe slow, notify dps").replace(b".250", b".750"),
                 main_poll(1, 100, 1)]
        rows = []
        live_stream.phone_frames(filter(relevant, lines), 2026, self.model, threading.Event(), rows.append, Mock())
        self.assertEqual([r.get("lag") for r in rows], [(250, 1), None])
        self.assertEqual([r["qoe_slow"] for r in rows], ["1", "NA"])
        self.assertIsNone(rows[0]["infer_ms"])
        self.assertNotIn("report", rows[0])

    def test_service_and_app_events_keep_their_own_second_and_first_timestamp(self):
        service = "WifiProService: WIFIPRO_QOE_SLOW received"
        message = "WifiProStateMachine: WifiHasNetState-msgCode=13 is received."
        handled = "WifiProStateMachine: wifi to wifi, app qoe slow"
        lines = [line(0, service).replace(b".250", b".999"),
                 line(1, handled), line(1, message).replace(b".250", b".000"),
                 line(2, service), line(2, handled).replace(b".250", b".460"),
                 line(3, "networkQoeChanged:level=5,channel=2"),
                 line(3, "AdaBoostPredict# Ada_app,index:2,NisPsSlow:1,rssi:-65,rtt:0"),
                 line(4, handled + ", try scan"), main_poll(4, 100, 1)]
        rows = []
        live_stream.phone_frames(filter(relevant, lines), 2026, self.model, threading.Event(), rows.append, Mock())
        self.assertEqual([r.get("slow_events") for r in rows],
                         [{"QOE_SLOW": 999}, {"APP_SLOW": 0}, {"QOE_SLOW": 250, "APP_SLOW": 460}, None, None])
        self.assertEqual([r["qoe_slow"] for r in rows], ["1", "1", "1", "0", "NA"])

    def test_native_qoe_is_same_second_only_and_never_changes_scores(self):
        def decision(t, slow, score, ms):
            message = f"QOE: AdaBoostPredict# Ada,index:2,NisPsSlow:{slow},NProba:{score},rssi:-65,rtt:0"
            return line(t, message).replace(b".250", f".{ms}".encode())

        clean = [START] + [poll(i, i*500) for i in range(4)]
        lines = [*clean[:2], decision(0, 1, 663, 377), decision(0, 0, 250, 810),
                 decision(0, 1, 713, 490), clean[2],
                 decision(1, 1, 900, 330).replace(b"Ada,", b"Ada_app,"),
                 decision(1, 1, 855, 400).replace(b"index:2", b"index:1"),
                 decision(1, 2, 667, 500), clean[3], decision(2, 1, 1001, 301), clean[4],
                 decision(3, 0, 0, 450)]
        out = []
        live_stream.phone_frames(filter(relevant, lines), 2026, self.model, threading.Event(), out.append, Mock())
        settled = [r for r in out if not r.get("provisional")]
        self.assertEqual([r.pop("qoe", None) for r in settled],
                         [(810, 0, 250), None, (301, 1, None), (450, 0, 0)])
        self.assertEqual(decisions(settled), decisions(live_stream.frames(live_stream.features(raw(clean)), self.model)))

    def test_usb_qoe_report_uses_app_level_on_wifi_without_needing_ada(self):
        wifi = "2,1,5,200,0,750,0,-62,4,349,0,2000,52000,3945,10,98,50,0"
        cell = "0,5,4,0,0,320,0,-80,4,99,0,0,0,0,0,0,0,0"

        def report(t, level, ms, main=2, links=(wifi,)):
            msg = (f"NetMgrEnhanced: QOE: [0 0 ffc000]networkQoeChanged:123,0,{level},1,200,"
                   f"750,0,349,{len(links)},{main}," + ",".join(links) + ",[2,-83,831,3935]")
            return line(t, msg).replace(b".250", f".{ms}".encode())

        clean = [START] + [poll(i, i*500).replace(b"rxPackets:5", f"rxPackets:{i+5}".encode())
                           for i in range(4)]
        lines = [*clean[:2], report(0, 5, 421), clean[2], report(1, 4, 803, links=(cell, wifi)),
                 report(1, 5, 502), clean[3], report(2, 5, 701, main=0, links=(cell, wifi)),
                 report(2, 5, 702, links=(cell,)), report(2, 6, 703),
                 line(2, "networkQoeChanged:123,0,5,1,200,750,0,349,1,2,2,1,5"), clean[4]]
        session = live.Session("usb", self.model, HERE)
        source = live_stream.device_lines(lines, seconds("2026-11-19 20:02:01"),
                                          session.cancel, False, session.activity, simulated=True)
        live_stream.phone_frames(source, 2026, self.model, session.cancel, session.publish, session.quick)
        rows = session.snapshot()["rows"]
        self.assertEqual(rows[0]["field_trial"]["modern_tcn"], (None, .60, "warming"))
        self.assertEqual(rows[0]["field_trial"]["hist_gbdt"][2], "idle")
        self.assertEqual(rows[1]["field_trial"]["catboost"][2], "model")
        self.assertEqual([r.pop("report", None) for r in rows], [(421, 5), (803, 4), None, None])
        self.assertEqual([r["qoe_slow"] for r in rows], ["0", "0", "NA", "NA"])
        self.assertEqual(decisions(rows), decisions(live_stream.frames(live_stream.features(raw(clean)), self.model)))

    def test_each_100ms_poll_can_preview_without_advancing_model_history(self):
        session = live.Session("usb", self.model, HERE)
        lines = [START] + [tenth(i) for i in range(30)]
        out = []
        live_stream.phone_frames(iter(lines), 2026, self.model, session.cancel, out.append, session.quick)
        preview = [r for r in out if r.get("provisional")]
        for row in out:
            self.assertEqual(set(row["trees"]), {"hist_gbdt", "catboost"})
            for tree in row["trees"].values():
                self.assertEqual(tree["bad"], tree["score"] >= tree["threshold"])
                self.assertEqual(tree["forecast"], tree["future"] >= tree["future_threshold"])
                self.assertGreaterEqual(tree["infer_ms"], 0)
        self.assertEqual([r["poll_ms"] for r in preview], list(range(0, 1000, 100))*2)
        self.assertEqual([r["rx"] for r in preview], [(i*i - (i-10)**2)*100 for i in range(10, 30)])
        self.assertEqual(session.snapshot()["quick"]["interval"], 100)
        sparse = [START, tenth(9), tenth(19), tenth(29)]
        self.assertEqual(decisions(r for r in out if not r.get("provisional")),
                         decisions(live_stream.frames(live_stream.features(raw(sparse)), self.model)))

    def test_comparison_demo_replays_actual_channel_output(self):
        stop, rows = threading.Event(), []
        with patch.object(stop, "wait", side_effect=lambda delay: delay > 2):
            live_stream.demo(HERE / "demo_logs", self.model, stop, Mock(), rows.append, Mock(), Mock(), compare=True)
        self.assertEqual(rows[0]["time"], "2026-11-19 19:59:56")
        self.assertEqual(rows[0]["qoe"], (883, 1, 623))
        self.assertEqual(rows[0]["report"], (884, 5))
        self.assertEqual(rows[0]["slow_events"], {"APP_SLOW": 895})

    def test_hotspot_loses_upstream_while_wifi_stays_connected(self):
        session = live.Session("usb", self.model, HERE)
        lines = []
        for t in range(27):
            # Cut after 40% of an interval. Uplink packets and stale RTT continue.
            active = min(t, 19.4)
            sent = round(140*active + 6*(t-active))
            tx = round(28000*active + 1000*(t-active))
            lines.append(main_poll(t, round(active*750000), round(active*600))
                         .replace(b"txPackets:2,", f"txPackets:{sent},".encode())
                         .replace(b"txBytes:10,", f"txBytes:{tx},".encode()))
            for tag in ("Ada", "Ada_app"):
                lines.append(line(t, f"AdaBoostPredict# {tag},index:2,rssi:-61,chload:420,uldelay:4,rtt:35"))

        def source():
            for record in lines:
                yield record
                if record.startswith(b"11-19 20:02:22.125"):
                    snapshot = session.snapshot()
                    self.assertEqual(snapshot["rows"][-1]["time"][-2:], "21")
                    row = snapshot["preview"]
                    self.assertEqual((row["time"][-2:], row["state"], row["threshold"]), ("22", "good", 0.60))
                    self.assertLess(row["score"], 0.60)
                    self.assertIsNone(row["rtt"])  # the rest of this second has not arrived

        live_stream.phone_frames(source(), 2026, self.model, session.cancel, session.publish, session.quick)
        self.assertIsNone(session.snapshot()["preview"])
        final = session.snapshot()["rows"]
        expected = list(live_stream.frames(live_stream.features(raw(lines)), self.model))
        self.assertEqual(decisions(final), decisions(expected))  # no double counting or loss of later evidence
        self.assertEqual(final[22]["rtt"], 35)
        self.assertEqual(final[19]["state"], "good")
        self.assertEqual(next(i for i in range(20, len(final)) if final[i]["state"] == "bad"), 24)
        self.assertEqual(next(i for i in range(20, len(final)) if final[i]["score"] >= .60), 24)

    def test_provisional_warning_never_becomes_a_confirmed_alarm(self):
        session = live.Session("usb", self.model, HERE)
        session.quick("11-19 20:02:02.251", 1, 22, 11, "未触发")
        settled = dict(time="2026-11-19 20:02:01", state="good")
        session.publish(settled)
        closed_at = session.last
        preview = dict(time="2026-11-19 20:02:02", state="bad", provisional=True)
        session.publish(preview)
        snap = session.snapshot()
        self.assertEqual(snap["preview"], preview)
        self.assertEqual(session.last, closed_at)
        self.assertEqual(snap["rows"], [settled])
        confirmed = dict(time=preview["time"], state="good")
        session.publish(confirmed)
        self.assertIsNone(session.snapshot()["preview"])
        self.assertEqual(session.snapshot()["rows"], [settled, confirmed])

    def test_preview_expires_on_disconnect_stale_input_or_stop(self):
        for reason in ("disconnect", "stale", "stop", "reconnect"):
            with self.subTest(reason=reason):
                session = live.Session("usb", self.model, HERE)
                session.quick("11-19 20:02:02.251", 1, 22, 11, "未触发")
                session.publish(dict(time="2026-11-19 20:02:01", state="good"))
                session.publish(dict(time="2026-11-19 20:02:02", state="bad", provisional=True))
                if reason == "disconnect":
                    session.quick("11-19 20:02:02.601", None, None, None, "已断开")
                elif reason == "stale":
                    session.last_poll -= 6
                elif reason == "stop":
                    session.cancel.set()
                else:
                    session.update(phase="connecting")
                self.assertIsNone(session.snapshot()["preview"])
                self.assertEqual(len(session.history), 1)

    def test_usb_long_poll_wakes_on_preview_before_settlement(self):
        session = live.Session("usb", self.model, HERE)
        session.quick("11-19 20:02:02.251", 1, 22, 11, "未触发")
        session.publish({"time": "2026-11-19 20:02:02", "state": "good"})
        revision = str(session.snapshot()["revision"])
        waiting = threading.Event()
        wait = session.changed.wait
        def observe_wait(timeout):
            waiting.set()
            return wait(timeout)
        results = []
        with patch.object(session.changed, "wait", observe_wait):
            thread = threading.Thread(target=lambda: results.append(session.snapshot(revision)))
            thread.start()
            self.assertTrue(waiting.wait(1))
            session.publish({"time": "2026-11-19 20:02:03", "state": "bad", "provisional": True})
            thread.join(timeout=0.5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(results[0]["preview"]["state"], "bad")
        self.assertEqual(results[0]["rows"][-1]["state"], "good")

    @patch("wifi_qoe.live_stream.hdc")
    def test_filter_failure_uses_local_fallback_and_stops_process(self, tool):
        tool.device_now.return_value = datetime(2026, 11, 19, 20, 2, 0)
        tool.start.side_effect = [Mock(stdout=io.BytesIO(b"grep: invalid option\n")),
                                  Mock(stdout=io.BytesIO(START+poll(0, 5)+poll(1, 90)))]
        tool.relevant.side_effect = relevant
        tool.normalize.side_effect = normalize
        stop, received = threading.Event(), []
        def got(row):
            received.append(row)
            stop.set()
        live_stream.stream_phone("hdc", "phone", self.model, stop, Mock(), got, Mock(), Mock())
        self.assertEqual(len(received), 1)
        self.assertEqual([c.kwargs["local_filter"] for c in tool.start.call_args_list], [False, True])
        self.assertEqual(tool.stop.call_count, 2)

    @patch("wifi_qoe.live.hdc")
    def test_multiple_targets_are_not_auto_selected(self, tool):
        tool.targets.return_value = ["first-phone1", "second-phone2"]
        def cancel_when_waiting(delay):
            self.monitor.session.cancel.set()
        s = self.monitor.session = live.Session("usb", self.model, HERE)
        with patch.object(s.cancel, "wait", side_effect=cancel_when_waiting):
            s.usb(False)
        self.assertIsNone(s.target)
        self.assertEqual(len(s.snapshot()["devices"]), 2)
        self.assertNotIn("first-phone1", json.dumps(s.snapshot()))
        tool.request_root.assert_not_called()
        tool.identity.assert_not_called()
        with self.assertRaises(ValueError):
            self.monitor.command("root", live.device_key("first-phone1"))
        with self.assertRaises(ValueError):
            self.monitor.command("usb", "not-connected")

    @patch("wifi_qoe.live.stream_phone")
    @patch("wifi_qoe.live.hdc")
    def test_only_serial_selected_by_user_gets_requested_root(self, tool, connect):
        tool.targets.return_value = ["chosen", "other"]
        tool.identity.side_effect = ["shell", "root"]
        s = self.monitor.session = live.Session("usb", self.model, HERE, "chosen")
        connect.side_effect = lambda *args: s.cancel.set()
        with patch.object(s.cancel, "wait", return_value=False):
            s.usb(True)
        tool.request_root.assert_called_once_with(tool.find_hdc.return_value, "chosen")
        self.assertEqual(s.snapshot()["identity"], "root")

    @patch("wifi_qoe.live.hdc.find_hdc", side_effect=AssertionError("mock used real hardware"))
    def test_mock_unplug_and_resume_are_hardware_free(self, find):
        self.monitor.command("demo")
        self.monitor.command("unplug")
        self.assertEqual(self.monitor.session.snapshot()["phase"], "unplugged")
        with self.assertRaises(ValueError):
            self.monitor.command("root", "phone")
        self.monitor.command("replug")
        self.assertEqual(self.monitor.session.mode, "demo")
        self.monitor.command("stop")
        find.assert_not_called()

    def test_local_only_server_protects_commands(self):
        with live.make_server(self.monitor) as server:
            worker = threading.Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                conn = HTTPConnection(server.host, timeout=4)
                def call(method, path, headers=None):
                    conn.request(method, path, '{"action":"stop"}' if method == "POST" else None,
                                 headers or {})
                    r = conn.getresponse()
                    r.read()
                    return r.status
                headers = {"X-QoE": server.token}
                self.assertEqual(call("GET", "/"), 200)
                self.assertEqual(call("GET", "/state"), 404)
                self.assertEqual(call("GET", "/state", headers), 200)
                self.assertEqual(call("POST", "/control", headers), 403)
                headers["Origin"] = "http://" + server.host
                self.assertEqual(call("POST", "/control", headers), 200)
                self.assertEqual(call("GET", "/../results/hilog.pt", headers), 404)
                conn.close()
            finally:
                server.shutdown()
                worker.join(timeout=2)
