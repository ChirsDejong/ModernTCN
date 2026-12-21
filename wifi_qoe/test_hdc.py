"""The USB adapter can be exercised without touching a real device."""
import subprocess
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

from wifi_qoe import hdc


EXE = Path("测试 目录") / "hdc.exe"


def response(data, code=0):
    return subprocess.CompletedProcess([], code, data)


class HdcTest(unittest.TestCase):
    def test_explicit_override_and_portable_directory(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict("os.environ", {"HDC_PATH": ""}):
            portable = Path(folder) / "hdc.exe"
            other = Path(folder) / "工具 路径" / "hdc.exe"
            other.parent.mkdir()
            portable.touch()
            other.touch()
            with patch.object(hdc, "_TOOLS", Path(folder)):
                self.assertEqual(hdc.find_hdc(), portable)
                for path in (str(other.parent), f'"{other}"'):
                    with patch.dict("os.environ", {"HDC_PATH": path}):
                        self.assertEqual(hdc.find_hdc(), other.resolve())
                with patch.dict("os.environ", {"HDC_PATH": str(other) + ".missing"}):
                    self.assertIsNone(hdc.find_hdc())

    @patch("subprocess.run")
    def test_only_connected_usb(self, run):
        run.return_value = response(
            b"[Info]Start server finish\r\n"
            b"device.01\tUSB\tConnected\tmy phone\thdc\r\n"
            b"192.0.2.1:1234 TCP Connected localhost hdc\n"
            b"device.02 USB Offline localhost hdc\n"
            b"device.03 USB Unauthorized localhost hdc\n"
            b"device.04 USB Connected localhost hdc\n"
            b"device.04 USB Connected localhost hdc\n")
        self.assertEqual(hdc.targets(EXE), ["device.01", "device.04"])
        self.assertEqual(run.call_args.args[0], [str(EXE), "list", "targets", "-v"])
        run.return_value = response(b"[Empty]\r\n")
        self.assertEqual(hdc.targets(EXE), [])
        run.return_value = response(b"usb USB Unauthorized localhost hdc\n")
        with self.assertRaisesRegex(RuntimeError, "未授权"):
            hdc.targets(EXE)

    @patch("subprocess.run")
    def test_root_request_is_never_implicit_and_text_errors_are_detected(self, run):
        run.return_value = response(b"uid=2000(shell) gid=2000(shell)\r\n")
        self.assertEqual(hdc.identity(EXE, "phone"), "shell")
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.args[0], [str(EXE), "-t", "phone", "shell", "id"])
        run.return_value = response(b"[Fail]Device does not support privileged mode")
        with self.assertRaisesRegex(RuntimeError, "root"):
            hdc.request_root(EXE, "phone")
        self.assertEqual(run.call_args.args[0], [str(EXE), "-t", "phone", "smode"])
        run.return_value = response(b"uid=0(root) gid=0(root)")
        self.assertEqual(hdc.identity(EXE, "phone"), "root")

    @patch("subprocess.run")
    def test_wall_time_and_device_timeout(self, run):
        run.return_value = response(b"2026-12-17 00:42:11\r\n")
        self.assertEqual(hdc.device_now(EXE, "phone"), datetime(2026, 12, 17, 0, 42, 11))
        run.side_effect = subprocess.TimeoutExpired("hdc", 6)
        self.assertIsNone(hdc.device_now(EXE, "phone"))
        with self.assertRaisesRegex(RuntimeError, "超时"):
            hdc.targets(EXE)

    @patch("subprocess.Popen")
    def test_select_target_and_fallback_stream_without_local_shell(self, popen):
        for bad in ("-h", "phone;id", "phone && id", "phone\n", "", "127.0.0.1:5555"):
            with self.assertRaises(ValueError):
                hdc.start(EXE, bad)
        popen.assert_not_called()
        hdc.start(EXE, "phone")
        argv = popen.call_args.args[0]
        self.assertEqual(argv[:-1], [str(EXE), "-t", "phone", "shell"])
        self.assertIn("grep --line-buffered", argv[-1])
        self.assertIn("networkQoeChanged", argv[-1])
        self.assertIn("WIFIPRO_QOE_SLOW", argv[-1])
        self.assertNotIn("notify dps", argv[-1])
        self.assertIn("hilog -v time -e", argv[-1])
        self.assertFalse(popen.call_args.kwargs.get("shell"))
        hdc.start(EXE, "phone", local_filter=True)
        self.assertEqual(popen.call_args.args[0][-1], "hilog -v time")

    def test_filter_matches_all_input_families_and_normalizes_timestamp(self):
        prefix = b"12-17 01:02:03.456  123 456 I C00000/wifi/"
        for message in (b"StaStateMachine: SignalPoll,bssid:ab",
                        b"WifiProService: [46f6 0 0]WIFIPRO_QOE_SLOW received",
                        b"WifiProStateMachine: [46f6 0 0]WifiHasNetState-msgCode=13 is received.",
                        b"WifiProStateMachine: wifi to wifi, app qoe slow",
                        b"AIWifiInfo:txRate:1",
                        b"AdaBoostPredict# Ada,index:2,NisPsSlow:0,rssi:-90",
                        b"AdaBoostPredict# Ada_app,index:2,NisPsSlow:0,rssi:-90",
                        b"OnConnectChangedCallBack status:1",
                        b"AfterApLinkedprocess, Receive bssid=ab",
                        b"wlan0: State: COMPLETED -> ASSOCIATING",
                        b"wlan0: CTRL-EVENT-CONNECTED", b"wlan0: CTRL-EVENT-DISCONNECTED",
                        b"wlan0: Event SCAN_STARTED"):
            self.assertRegex(message, hdc._FILTER.encode())
            self.assertTrue(hdc.relevant(prefix + message))
        for message in (b"wlan1: State: COMPLETED", b"wlan0: other", b"WifiNetStats: total/",
                        b"WifiNetworkMgrExt: detect qoe slow, notify dps",
                        b"WifiNetworkMgrExt: detect switch to cellular, notify dps",
                        b"Other: WIFIPRO_QOE_SLOW received",
                        b"Other: WifiHasNetState-msgCode=13 is received.",
                        b"Other: wifi to wifi, app qoe slow",
                        b"WifiProStateMachine: WifiHasNetState-msgCode=15 is received.",
                        b"WifiProStateMachine: WifiHasNetState-msgCode=130 is received.",
                        b"WifiProStateMachine: WifiNoNetState-msgCode=13 is received.",
                        b"WifiNetworkMgrExt: WifiProStateMachine qos count : 3",
                        b"WifiProStateMachine: wifi to wifi, app qoe slow, try scan",
                        b"ADA: AdaBoostPredict# Ada,index:1,rsrp:-97"):
            self.assertFalse(hdc.relevant(prefix + message))
        line = b"  \x1b[32m2026-12-17 01:02:03.456789012 \x1b[0mwlan0: Event SCAN_STARTED\r\n"
        self.assertEqual(hdc.normalize(line), b"12-17 01:02:03.456 wlan0: Event SCAN_STARTED\r\n")
        self.assertEqual(hdc.normalize(prefix), prefix)
        self.assertFalse(hdc.relevant(b"wlan0: State: missing timestamp"))

    def test_stop_does_not_kill_shared_server(self):
        proc = Mock()
        proc.poll.return_value = None
        proc.wait.side_effect = [subprocess.TimeoutExpired("hdc shell", 2), 0]
        hdc.stop(proc)
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()
        proc.stdout.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
