"""In-process index of the dataset's parsed sample_*.json sidecars.

Every dataset/training endpoint needs "all sidecars, parsed" -- and at
thousands of frames, re-reading each file per request took ~10s on the Pi
(SD card + a CPU busy with inference) and the polling training page kept
the server permanently mid-scan.

At ~52k sidecars (~105k directory entries, Sep 2026) even a per-request
re-stat of every entry cost 1-3s of Pi CPU, and with the training page
polling that was a near-continuous core stolen from NCNN inference (~1 FPS
while the page was open). So the index is event-driven and keeps bulk work
off request threads:

- In-process writers (labeling/batch endpoints) call ``upsert(stem)`` after
  editing a sidecar in place: one stat + one parse.
- A directory mtime change (a frame captured, a sample pruned) triggers a
  NAMES-ONLY sync: list the names, then stat + parse only new ones and drop
  vanished ones.
- Both only note what changed. The next reader folds all of it into one new
  list, so 20,000 deleted photos cost one pass and not 20,000 list copies
  (Dec 2026: minutes at 0.4 FPS after a clean-up at 136k photos).
- The full re-stat of everything (startup build, then daily, or after
  ``invalidate()``) runs on a background thread at BACKGROUND_NICE when
  ``start()`` was called. Readers wait for the first build; during a later
  one they get the rows as they stand.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import suppress
from operator import itemgetter
from pathlib import Path
from typing import Callable
# Bound at import: tests that fake ``threading.Thread`` to run serve()'s
# uvicorn threads inline must not run this daemon's loop on their thread.
from threading import Thread as _Thread

from doggy.core.priority import BACKGROUND_NICE, WEB_WORKER_NICE, lower_thread_priority

_SUFFIX = ".json"
_PREFIX = "sample_"
_FULL_RESCAN_SECONDS = 24 * 3600.0
_REFRESH_POLL_SECONDS = 5.0

_ROW_KEYS = ("wall_time", "reasons", "event_id", "labeled_at", "auto_label", "disputed",
             "human_boxes")

Entry = tuple[tuple[int, int], dict]


def _row(meta: dict) -> dict:
    """What the listings, the counts and the clean-up read. Whole sidecars
    took 660 MB at 136k photos, these rows 140. A frame a person judged
    keeps everything: there are few, and their boxes are looked at."""
    if meta.get("human_label"):
        return meta
    row = {key: meta[key] for key in _ROW_KEYS if key in meta}
    if "prelabels" in meta:
        row["prelabels"] = None  # the big model has looked
    return row


def _parse(path: str) -> dict | None:
    # A sidecar that fails to parse is skipped, not fatal -- capture may be
    # mid-write; the next mtime bump re-parses it.
    try:
        with open(path, "rb") as fh:
            return _row(json.loads(fh.read()))
    except (OSError, ValueError, AttributeError):
        return None


class SidecarIndex:
    """Thread-safe: web workers call snapshot() concurrently."""

    def __init__(self, dataset_dir: Path | str) -> None:
        self._dir = Path(dataset_dir)
        self._lock = threading.Lock()
        self._scanning = threading.Lock()  # one full scan at a time
        self._cache: dict[str, Entry] = {}
        # Bumps whenever the index content changes. Consumers key derived
        # aggregates (chip counts, byte totals) on this, so a warm request
        # does no per-sidecar Python work at all -- that loop cost,
        # amplified by GIL contention with the inference thread, was what
        # kept the pages slow even after parse caching.
        self._generation = 0
        # Sorted by stem. Readers iterate it outside the lock, so it is
        # replaced whole and never changed in place.
        self._snapshot: list[tuple[str, dict]] = []
        # Rows that differ from _snapshot, for the next reader (None = gone).
        self._changed: dict[str, dict | None] = {}
        self._sizes: dict[str, int] = {}  # every sample_* file name -> bytes
        self._dir_mtime_ns: int | None = None
        self._full_scanned_at = 0.0
        self._dirty = True
        self._built = threading.Event()
        self._refresher: _Thread | None = None
        self._stop = threading.Event()

    @property
    def generation(self) -> int:
        return self._generation

    # -- background refresher ---------------------------------------------

    def start(self, ready: Callable[[list[tuple[str, dict]]], None] | None = None) -> None:
        """Warm the index and keep the daily full re-stat off request
        threads: a daemon thread at BACKGROUND_NICE does both. ``ready`` gets
        the first complete snapshot, on that thread."""
        if self._refresher is not None:
            return
        self._refresher = _Thread(target=self._refresh_loop, args=(ready,),
                                  name="sidecar-index", daemon=True)
        self._refresher.start()

    def stop(self) -> None:
        self._stop.set()

    def _refresh_loop(self, ready: Callable[[list[tuple[str, dict]]], None] | None = None) -> None:
        lower_thread_priority(BACKGROUND_NICE)
        while not self._stop.is_set():
            try:
                self._run_full_scan()
            except Exception:  # a vanished file mid-scan must not kill the thread
                logging.getLogger("doggy").exception("sidecar index: full scan failed; retrying next tick")
            self._built.set()  # also after a failure: nobody waits for good
            if ready and not self._dirty:
                try:
                    ready(self.snapshot())
                except Exception:
                    logging.getLogger("doggy").exception("sidecar index: the first-snapshot task failed")
                ready = None
            self._stop.wait(_REFRESH_POLL_SECONDS)

    def _run_full_scan(self) -> None:
        """Scan everything if it is due. The slow part runs without the lock,
        so readers and label saves don't wait for the daily one."""
        with self._scanning:
            if not (self._dirty or time.monotonic() - self._full_scanned_at
                    >= _FULL_RESCAN_SECONDS):
                return
            self._dirty = False
            try:
                dir_mtime = self._dir_mtime()
                cache, sizes = self._full_scan()
            except Exception:
                self._dirty = True
                raise
            with self._lock:
                before, self._cache, self._sizes = self._cache, cache, sizes
                for stem, entry in list(cache.items()):  # _refresh_one can drop one
                    if before.get(stem) is not entry:
                        self._changed[stem] = entry[1]
                        if stem in before:  # maybe edited again while the scan ran
                            self._refresh_one(stem)
                for stem in before.keys() - cache.keys():  # gone, or just created
                    self._changed[stem] = None
                    self._refresh_one(stem)
                self._publish()
                self._dir_mtime_ns = dir_mtime
                self._full_scanned_at = time.monotonic()

    # -- public API ----------------------------------------------------------

    def invalidate(self) -> None:
        """Force a full re-stat (ops / restores). Runs on the refresher when
        started, inline on the next snapshot() otherwise."""
        self._dirty = True

    def upsert(self, stem: str) -> None:
        """An in-process writer edited (or created) ``stem``'s sidecar: refresh
        that one entry. In-place writes don't move the directory mtime, so
        without this the change would wait for the daily rescan."""
        with self._lock:
            self._refresh_one(stem)

    def snapshot(self) -> list[tuple[str, dict]]:
        """(stem, meta) for every parseable sidecar, sorted by stem."""
        return self.versioned()[0]

    def versioned(self) -> tuple[list[tuple[str, dict]], int]:
        """The snapshot with ITS generation, for callers that cache numbers
        made from it: reading the two apart can file old rows under a new
        generation."""
        if self._refresher is not None:
            self._built.wait()
        else:
            self._run_full_scan()
        with self._lock:
            # Read BEFORE the work: a file landing mid-way moves it again and
            # forces the next call to sync.
            dir_mtime = self._dir_mtime()
            if dir_mtime != self._dir_mtime_ns:
                lower_thread_priority(WEB_WORKER_NICE)
                self._sync_names()
                self._dir_mtime_ns = dir_mtime
            self._publish()
            return self._snapshot, self._generation

    def sizes(self) -> dict[str, int]:
        """Bytes of every sample_* file (frames + sidecars; thumbs live in
        their own subdirectory) by name, as of the last snapshot()."""
        with self._lock:
            return dict(self._sizes)

    def sample_bytes(self) -> int:
        """Total size of every sample_* file, maintained incrementally by the
        scans."""
        self.snapshot()
        return sum(self._sizes.values())

    # -- internals (caller holds the lock) ----------------------------------

    def _dir_mtime(self) -> int | None:
        try:
            return self._dir.stat().st_mtime_ns
        except OSError:
            return None

    def _publish(self) -> None:
        """Fold every noted change into one new list: one pass, however many
        there are."""
        if not self._changed:
            return
        rows = [row for row in self._snapshot if row[0] not in self._changed]
        rows += [(stem, meta) for stem, meta in self._changed.items() if meta is not None]
        rows.sort(key=itemgetter(0))
        self._snapshot, self._changed = rows, {}
        self._generation += 1

    def _forget(self, name: str) -> None:
        self._sizes.pop(name, None)
        stem = name.removesuffix(_SUFFIX)
        if stem != name and self._cache.pop(stem, None) is not None:
            self._changed[stem] = None

    def _refresh_one(self, stem: str) -> None:
        """Stat + parse one sidecar, or drop it if it is gone. One caught
        mid-write is dropped too, which leaves its name unknown: the next
        directory change reads it again."""
        path = self._dir / f"{stem}{_SUFFIX}"
        try:
            stat = path.stat()
        except OSError:
            self._forget(path.name)
            return
        key = (stat.st_mtime_ns, stat.st_size)
        cached = self._cache.get(stem)
        if cached is not None and cached[0] == key:
            return
        meta = _parse(str(path))
        if meta is None:
            self._forget(path.name)
            return
        self._sizes[path.name] = stat.st_size
        self._cache[stem] = (key, meta)
        self._changed[stem] = meta

    def _sync_names(self) -> None:
        """Directory mtime moved (add/delete): list the names WITHOUT stat,
        then stat + parse only names we have never seen and drop names that
        vanished. In-place edits are the writers' job (upsert)."""
        try:
            listed = os.listdir(self._dir)
        except FileNotFoundError:
            listed = []
        names = set(listed)
        for name in [n for n in self._sizes if n not in names]:
            self._forget(name)
        for name in [n for n in listed if n not in self._sizes and n.startswith(_PREFIX)]:
            path = self._dir / name
            if name.endswith(_SUFFIX):
                self._refresh_one(name[:-len(_SUFFIX)])
            elif path.is_file():
                with suppress(FileNotFoundError):  # cleaned up this moment
                    self._sizes[name] = path.stat().st_size

    def _full_scan(self) -> tuple[dict[str, Entry], dict[str, int]]:
        """Stat every sample_* entry; re-parse sidecars whose (mtime, size)
        moved. The startup build and the daily safety net. Runs WITHOUT the
        lock and changes nothing itself."""
        cache: dict[str, Entry] = {}
        sizes: dict[str, int] = {}
        if not self._dir.is_dir():
            return cache, sizes
        with os.scandir(self._dir) as entries:
            for entry in entries:
                name = entry.name
                if not name.startswith(_PREFIX) or not entry.is_file():
                    continue
                try:
                    stat = entry.stat()
                except FileNotFoundError:  # cleaned up while the scan runs
                    continue
                if name.endswith(_SUFFIX):
                    stem = name[:-len(_SUFFIX)]
                    key = (stat.st_mtime_ns, stat.st_size)
                    cached = self._cache.get(stem)
                    if cached is None or cached[0] != key:
                        meta = _parse(entry.path)
                        if meta is None:
                            continue  # unknown, as in _refresh_one: read again later
                        cached = (key, meta)
                    cache[stem] = cached
                sizes[name] = stat.st_size
        return cache, sizes
