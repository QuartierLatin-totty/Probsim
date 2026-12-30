"""Loaded automatically by ``gunicorn 'wsgi:app'`` when started from this directory.

Heavy experiments may occupy as many sync workers as there are slots (ADR 0003), so there must be
more workers than slots, or small requests have to wait behind them. ``-w`` on the command line wins.
"""
from probsim.service.slots import configured_capacity

_slots = configured_capacity()
workers = max(4, _slots + 2)


def when_ready(server):
    if server.cfg.worker_class_str == "sync" and server.cfg.workers <= _slots:
        server.log.warning(
            "%d sync workers for %d heavy-run slots: heavy experiments can occupy every worker. "
            "Use more workers than slots, or lower PROBSIM_HEAVY_SLOTS.", server.cfg.workers, _slots)
