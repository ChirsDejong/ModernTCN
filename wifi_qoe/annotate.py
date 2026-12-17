"""Review playback candidates from local hilog and kmsg without running the QoE model."""
import argparse
import csv
from http.server import ThreadingHTTPServer
from threading import Lock
import json
from pathlib import Path
import secrets
import webbrowser

from .annotation_store import HERE, Store, stamp
from .live import Handler
from .panel import TITLES


def prepare(store):
    """Write separate suggestions, never the reference CSV or a training manifest."""
    summary = []
    for name in store.meta:
        packet = store.load(name)
        obs = packet["obs"]
        candidates = packet["candidates"]
        summary.append(dict(session=name, suggestions=len(candidates),
                            hilog_seconds=len(obs), matched_kmsg_seconds=sum(o[5] for o in obs)))
        print(summary[-1], flush=True)
    # Use full capture segments once. The named case windows can overlap each other.
    with (store.work / "suggestions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(("session", "start", "end", "kind", "source", "evidence",
                         "hilog_seconds", "matched_kmsg_seconds", "scan_ms", "roam", "down", "status"))
        for name in store.meta:
            if store.meta[name]["split"] != "new":
                continue
            packet = store.load(name)
            for e in packet["candidates"]:
                obs = [r for r in packet["obs"] if r[0] < e["end"] and r[0]+1000 > e["start"]]
                writer.writerow((name, stamp(e["start"]), stamp(e["end"]), e["kind"], e["source"],
                                 e["evidence"], len(obs), sum(o[5] for o in obs),
                                 sum(o[7] for o in obs), sum(o[8] for o in obs),
                                 any(o[4] for o in obs), "pending"))
    return summary


class ReviewHandler(Handler):
    def do_GET(self):
        if self.headers.get("Host") != self.server.host:
            return self.reply(403, {})
        if self.path == "/":
            return self.reply(200, self.server.page, "text/html")
        if not self.authorized():
            return self.reply(403, {})
        if self.path == "/windows":
            store = self.server.store
            return self.reply(200, [dict(name=n, title=TITLES.get(n, m["path"]+" · "+stamp(m["lo"])),
                                         split=m["split"], saved=store.draft_path(n).exists())
                                    for n, m in store.meta.items()])
        self.reply(404, {})

    def do_POST(self):
        if not self.authorized() or self.headers.get("Origin") != "http://" + self.server.host:
            return self.reply(403, {})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 4_000_000:
                raise ValueError("请求为空或过大。")
            obj = json.loads(self.rfile.read(n))
            store, name = self.server.store, obj["name"]
            if name not in store.meta:
                raise ValueError("未知窗口")
            with self.server.write_lock:
                if self.path == "/window":
                    return self.reply(200, store.load(name))
                if self.path in ("/save", "/export"):
                    return self.reply(200, store.save(name, obj["draft"], export=self.path == "/export"))
            self.reply(404, {})
        except (OSError, csv.Error, ValueError, KeyError, TypeError, IndexError) as e:
            self.reply(400, dict(error=str(e)))


def make_server(store, port=0):
    # Serialize revisions so two browser tabs cannot overwrite one another.
    server = ThreadingHTTPServer(("127.0.0.1", port), ReviewHandler)
    server.write_lock = Lock()
    server.store = store
    server.host = f"127.0.0.1:{server.server_port}"
    server.token = secrets.token_hex(24)
    server.page = (HERE / "annotate.html").read_text(encoding="utf-8").replace("{{TOKEN}}", server.token)
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent / "上网慢日志")
    parser.add_argument("--prepare-only", action="store_true", help="批量预标注，生成本地建议表后退出")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()
    store = Store(args.root)
    if args.prepare_only:
        prepare(store)
        print(store.work / "suggestions.csv")
        return
    with make_server(store, args.port) as server:
        url = "http://" + server.host + "/"
        print(f"卡顿标注工具 {url}\n草稿及导出目录 {store.work}\n关闭时按 Ctrl+C。", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
