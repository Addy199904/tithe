"""Chat with a model in the browser. The page and everything else stay on this computer."""
import json
import os
import queue
import select
import socket
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .codec.cudrv import process_vram_bytes

PORT = 8091                    # 8090 belongs to the Gemma version


class Worker(threading.Thread):
    """Owns the model: everything on the graphics card happens in this one thread. open(mode) returns something with answer() and chat."""

    def __init__(self, open_model, name, size, mode):
        super().__init__(daemon=True)
        self.open, self.mode, self.jobs, self.ready = open_model, mode, queue.Queue(), queue.Queue()
        self.stats = dict(name=name, file=size, mode=None, modes=False, think=False, memory=None, tokens=0, used=0, room=0, loading=True)

    def load(self, mode):
        self.stats["loading"] = True
        R = self.open(mode)
        self.stats.update(mode=R.mode, modes=hasattr(R, "e"), think="enable_thinking" in R.chat.template, tokens=0, used=0, loading=False, room=R.e.spec.ctx if hasattr(R, "e") else 0)
        return R

    def run(self):
        try:
            R = self.load(self.mode)
        except BaseException as x:
            return self.ready.put(x)
        self.ready.put(None)
        while True:
            job, out, stop = self.jobs.get()
            try:
                mode = job.get("mode")
                if R is None or mode and mode != R.mode and hasattr(R, "e"):
                    R = R and R.close()
                    R = self.load(mode or self.mode)
                if not mode and not stop.is_set():
                    self.answer(R, job, out, stop)
            except Exception as x:
                out.put(dict(e=str(x) or type(x).__name__))
                if hasattr(R, "e") and not isinstance(x, ValueError):      # something went wrong on the card: load the model again before the next answer
                    R = R.close()
            out.put(dict(d=1))

    def answer(self, R, job, out, stop):
        kw = dict(enable_thinking=bool(job.get("think"))) if self.stats["think"] else {}
        g, n, t = R.answer(job["messages"], 1 << 20 if hasattr(R, "e") else 2048, job.get("temperature"), **kw), 0, 0
        for s in g:
            n, t = n + 1, t or time.time()
            out.put(dict(t=s) if s else dict(p=round(100 * getattr(R, "progress", 0))))
            v = getattr(R, "speed", None)
            self.stats["tokens"] = v["wrote"] / v["write_time"] if v and v["wrote"] else 0 if v else n / max(time.time() - t, .01)
            self.stats["used"] = len(getattr(R, "have", ()))
            if stop.is_set():
                g.close()
                break


def serve(open_model, path, mode="auto", port=PORT, browser=True):
    w = Worker(open_model, os.path.splitext(os.path.basename(os.path.abspath(path)))[0], os.path.getsize(path) if os.path.isfile(path) else 0, mode)
    w.start()
    while w.is_alive() or not w.ready.empty():               # wait in pieces, so that Ctrl+C works
        try:
            x = w.ready.get(timeout=.5)
            break
        except queue.Empty:
            pass
    if x is not None:
        raise x
    page = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "chat.html"), "rb").read()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, kind, body):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def ours(self):
            """Only the page itself may talk to the model, not other web sites that are open in the browser."""
            here = {f"{h}:{self.server.server_port}" for h in ("127.0.0.1", "localhost")}
            if self.headers.get("Host") in here and self.headers.get("Origin") in {None, *("http://" + h for h in here)}:
                return True
            self.send(403, "text/plain", b"forbidden")

        def do_GET(self):
            if not self.ours():
                return
            if self.path == "/stats":
                w.stats["memory"] = process_vram_bytes()
                self.send(200, "application/json", json.dumps(w.stats).encode())
            elif self.path == "/":
                self.send(200, "text/html; charset=utf-8", page)
            else:
                self.send(404, "text/plain", b"not found")

        def do_POST(self):
            if not self.ours():
                return
            job, out, stop = json.loads(self.rfile.read(int(self.headers["Content-Length"]))), queue.Queue(), threading.Event()
            w.jobs.put((job, out, stop))
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                while True:
                    try:
                        x = out.get(timeout=.2)
                    except queue.Empty:
                        x = None
                    if select.select([self.connection], [], [], 0)[0] and not self.connection.recv(1, socket.MSG_PEEK):
                        raise OSError                        # the page was closed, or "Stop" was pressed
                    if x:
                        self.wfile.write((json.dumps(x) + "\n").encode())
                        self.wfile.flush()
                        if "d" in x:
                            break
            except OSError:
                stop.set()

    class Server(ThreadingHTTPServer):
        allow_reuse_address = False                          # on Windows, "reuse" would share the port with another program

    for p in range(port, port + 10):
        try:
            s = Server(("127.0.0.1", p), Handler)
            break
        except OSError:
            if p == port + 9:
                raise
    url = f"http://127.0.0.1:{s.server_port}/"
    print(f"The chat is ready at {url}  (close this window to stop)", flush=True)
    if browser:
        webbrowser.open(url)
    s.serve_forever()
