"""A small JSON cache on disk, shared by every gunicorn worker.

The app runs 3 workers so background work in one can't stall page loads,
but each worker's in-memory caches start cold: the first visit to each
worker paid the full cost of, say, building the Matchup Board (~4s) or
fetching every ESPN league. Values stored here are visible to all workers
(and survive a restart). JSON-serializable values only; writes are atomic.
"""
import hashlib
import json
import os
import tempfile
import time

_DIR = os.path.join(
    os.path.dirname(os.environ.get('DB_PATH', '')) or
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'instance'),
    'shared_cache')


def _path(key):
    return os.path.join(_DIR, hashlib.sha1(key.encode()).hexdigest() + '.json')


def get(key, ttl):
    """The cached value if it was stored less than `ttl` seconds ago, else None."""
    try:
        with open(_path(key)) as f:
            entry = json.load(f)
    except (OSError, ValueError):
        return None
    if time.time() - entry.get('ts', 0) >= ttl:
        return None
    return entry.get('value')


def put(key, value):
    try:
        os.makedirs(_DIR, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=_DIR, suffix='.tmp')
        with os.fdopen(fd, 'w') as f:
            json.dump({'ts': time.time(), 'value': value}, f)
        os.replace(tmp, _path(key))
    except (OSError, TypeError, ValueError):
        try:
            os.unlink(tmp)
        except (OSError, UnboundLocalError):
            pass
