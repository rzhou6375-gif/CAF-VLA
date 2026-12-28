import os
import queue
import threading


class AsyncTracker:
    def __init__(self, factory, options):
        self._queue = queue.Queue(maxsize=256)
        self._done = threading.Event()
        self._dropped = 0

        def run():
            tracker = None
            overflow_reported = False
            try:
                tracker = factory(**options)
                while not self._done.is_set() or not self._queue.empty():
                    if self._dropped and not overflow_reported:
                        print("[SWANLAB] state=queue_full", flush=True)
                        overflow_reported = True
                    try:
                        method, args, kwargs = self._queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    getattr(tracker, method)(*args, **kwargs)
            except Exception:
                print("[SWANLAB] state=worker_failed", flush=True)
            finally:
                if tracker is not None:
                    try:
                        tracker.finish()
                    except Exception:
                        print("[SWANLAB] state=finish_failed", flush=True)
                if self._dropped:
                    print(f"[SWANLAB] state=queue_dropped count={self._dropped}", flush=True)

        self._worker = threading.Thread(target=run, name="metrics", daemon=True)
        self._worker.start()

    def _send(self, method, args, kwargs):
        if not self._worker.is_alive() or self._done.is_set():
            return
        try:
            self._queue.put_nowait((method, args, kwargs))
        except queue.Full:
            self._dropped += 1

    def log(self, metrics, step=None):
        self._send("log", (dict(metrics),), {"step": step})

    def log_summary(self, data):
        self._send("log_summary", (dict(data),), {})

    def log_table(self, *args, **kwargs):
        self._send("log_table", args, kwargs)

    def finish(self):
        self._done.set()
        try:
            timeout_s = max(1.0, float(os.environ.get("SWANLAB_FINISH_TIMEOUT_S", "").strip() or "15.0"))
        except ValueError:
            timeout_s = 15.0
        self._worker.join(timeout=timeout_s)
        if self._worker.is_alive():
            print("[SWANLAB] state=finish_pending", flush=True)
