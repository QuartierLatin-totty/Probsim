"""How does a running server behave when heavy experiments arrive together? (P4-01)

    python benchmarks/loadtest.py --url http://127.0.0.1:5000 --heavy 4

Sends ``--heavy`` identical-sized experiments at once (different seeds, so no cache hit), then keeps
sending a small experiment and reports how long the small ones had to wait while the heavy ones ran.
Standard library only. Run it against a test server, never against one that others are using.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request


def post(url: str, body: dict, timeout: float = 120) -> tuple[str, float]:
    """(outcome, seconds); outcome is "200", "422:deadline_exceeded", "conn-error", ..."""
    request = urllib.request.Request(url + "/api/v1/experiments", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            response.read()
            outcome = str(response.status)
    except urllib.error.HTTPError as exc:
        try:
            outcome = f"{exc.code}:{json.load(exc)['error']['code']}"
        except (ValueError, KeyError):
            outcome = str(exc.code)
    except OSError:
        outcome = "conn-error"
    return outcome, time.perf_counter() - started


def experiment(n: int, trials: int, seed: int) -> dict:
    return {"generator": {"id": "iid", "params": {}}, "statistic": {"id": "mean", "params": {}},
            "n": n, "trials": trials, "seed": seed}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:5000")
    ap.add_argument("--heavy", type=int, default=4, help="number of simultaneous heavy experiments")
    ap.add_argument("--heavy-trials", type=int, default=600_000, help="trials of each heavy experiment (n=1000)")
    args = ap.parse_args(argv)
    seed = int(time.time()) * 1000
    heavy: list[tuple[str, float]] = []
    threads = [threading.Thread(target=lambda i=i: heavy.append(post(args.url, experiment(1000, args.heavy_trials, seed + i))))
               for i in range(args.heavy)]
    for t in threads:
        t.start()
    time.sleep(0.5)  # let the heavy requests reach the server first
    small: list[tuple[str, float]] = []
    k = 0
    while any(t.is_alive() for t in threads):
        k += 1
        small.append(post(args.url, experiment(30, 10_000, seed + 100 + k)))
        time.sleep(0.25)
    for t in threads:
        t.join()
    print(f"heavy x{args.heavy}: " + ", ".join(f"{o} {s:.1f}s" for o, s in sorted(heavy, key=lambda r: r[1])))
    if small:
        waits = [s for _, s in small]
        failed = sum(o != "200" for o, _ in small)
        print(f"small requests during that time: {len(small)}, median {statistics.median(waits):.3f}s, "
              f"worst {max(waits):.2f}s, failed {failed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
