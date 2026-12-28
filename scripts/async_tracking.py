import queue
import threading


class AsyncTracker:
    def __init__(self, factory, options):
        self._queue = queue.Queue(maxsize=256)
        self._done = threading.Event()

        def run():
            try:
                tracker = factory(**options)
                while not self._done.is_set() or not self._queue.empty():
                    try:
                        method, args, kwargs = self._queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    getattr(tracker, method)(*args, **kwargs)
                tracker.finish()
            except Exception as exc:
                print(f"[SWANLAB] Optional logger stopped ({type(exc).__name__}). Local logs retained.", flush=True)

        self._worker = threading.Thread(target=run, name="metrics", daemon=True)
        self._worker.start()

    def _send(self, method, args, kwargs):
        if not self._worker.is_alive() or self._done.is_set():
            return
        try:
            self._queue.put_nowait((method, args, kwargs))
        except queue.Full:
            pass

    def log(self, metrics, step=None):
        self._send("log", (dict(metrics),), {"step": step})

    def log_summary(self, data):
        self._send("log_summary", (dict(data),), {})

    def log_table(self, *args, **kwargs):
        self._send("log_table", args, kwargs)

    def finish(self):
        self._done.set()
        self._worker.join(timeout=2.0)
