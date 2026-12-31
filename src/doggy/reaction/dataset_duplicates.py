"""Removes near-duplicate training photos, by itself, before the clean-up
applies the storage limit.

A photo goes when an older kept photo has the same label, almost the same
64-bit hash, and no block of a small grayscale copy that differs by more than
MAX_BLOCK_CHANGE. The hash alone is not safe: the counter fills most of the
picture, so it pairs different people, and people with empty counters. The
blocks catch a dog-sized change. (Dec 2026, 54,630 real photos: 84% of the
empty ones, 19% of the dogs and 5% of the people were duplicates.)

Only photos the jury labeled go. FINGERPRINTS holds one record per kept
photo, so each photo is decoded once and a restart goes on where it stopped."""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

import cv2
import numpy as np

from doggy.reaction.capture_policy import (
    DEDUP_EXEMPT_REASONS,
    DEDUP_HAMMING_FLOOR,
    dhash_gray,
)
from doggy.reaction.dataset_prune import LET_OTHERS_IN, delete_sample, sidecar_writes

if TYPE_CHECKING:
    from doggy.web.sidecar_index import SidecarIndex

log = logging.getLogger("doggy")

_MB = 1_048_576
FINGERPRINTS = ".fingerprints"
MAX_BLOCK_CHANGE = 15  # gray levels, in any one block of the thumbnail
LOOK_BACK = 400        # only the newest photos with a matching hash
# One photo, then a rest, so that most of a core stays with the detector. For
# 136,000 photos the rests alone are 45 minutes.
PACE_SECONDS = 0.02
# Deleted in groups: every change to the folder makes an open page list it.
BATCH = 500
# Photos saved for the sound itself, or marked by the user, are never removed.
# Later photos of the same visit can be.
_EXEMPT = {*DEDUP_EXEMPT_REASONS, "user_marked_fp"}
# The verdicts the jury gives; a photo with another one repeats nothing.
_CODES = {"dog": 1, "person": 2, "empty": 3}
_THUMB = (32, 24)
_RECORD = np.dtype([("ms", "<i8"), ("hash", "<u8"), ("thumb", "u1", _THUMB[0] * _THUMB[1])])


def _label(meta: dict) -> str | None:
    return meta.get("human_label") or (meta.get("auto_label") or {}).get("verdict")


def _removable(meta: dict) -> bool:
    return bool(meta.get("auto_label") and not meta.get("human_label")
                and not meta.get("disputed") and not _EXEMPT & set(meta.get("reasons", [])))


def _fingerprint(photo: Path) -> np.ndarray | None:
    gray = cv2.imread(str(photo), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return None
    thumb = cv2.resize(gray, _THUMB, interpolation=cv2.INTER_AREA).ravel()
    return np.array((int(photo.stem.removeprefix("sample_")), dhash_gray(gray), thumb), _RECORD)


def _alike(photo: np.ndarray, other: np.ndarray | None) -> bool:
    return (other is not None
            and np.bitwise_count(photo["hash"] ^ other["hash"]) < DEDUP_HAMMING_FLOOR
            and cv2.norm(photo["thumb"], other["thumb"], cv2.NORM_INF) <= MAX_BLOCK_CHANGE)


class _Kept:
    """The kept photos: hashes in memory (17 bytes each), thumbnails on disk
    (100 MB at 136k photos)."""

    def __init__(self, file: BinaryIO, room: int) -> None:
        self._file = file
        # A power cut can leave half a record at the end.
        whole = file.seek(0, os.SEEK_END) // _RECORD.itemsize
        file.truncate(whole * _RECORD.itemsize)
        file.seek(0)
        self.count = 0
        self.ms = np.zeros(whole + room, "<i8")
        self.codes = np.zeros(whole + room, np.uint8)  # 0 = gone, or no such label now
        self._hashes = np.zeros(whole + room, "<u8")
        while data := file.read(_RECORD.itemsize * 4096):
            part = np.frombuffer(data, _RECORD)
            end = self.count + len(part)
            self.ms[self.count:end], self._hashes[self.count:end] = part["ms"], part["hash"]
            self.count = end

    def add(self, photo: np.ndarray, code: int) -> None:
        if self._file.write(photo.tobytes()) != _RECORD.itemsize:
            raise OSError("the card is full")  # the next start drops the half
        i = self.count
        self.ms[i], self._hashes[i], self.codes[i] = photo["ms"], photo["hash"], code
        self.count += 1

    def repeated_by(self, photo: np.ndarray, code: int) -> int | None:
        """The time of the older kept photo that this one repeats."""
        n = self.count
        alike = np.flatnonzero(
            (np.bitwise_count(self._hashes[:n] ^ photo["hash"]) < DEDUP_HAMMING_FLOOR)
            & (self.ms[:n] < photo["ms"]) & (self.codes[:n] == code))
        for i in alike[:-LOOK_BACK - 1:-1]:
            thumb = os.pread(self._file.fileno(), _THUMB[0] * _THUMB[1],
                             int(i) * _RECORD.itemsize + _RECORD.fields["thumb"][1])
            if cv2.norm(np.frombuffer(thumb, np.uint8), photo["thumb"],
                        cv2.NORM_INF) <= MAX_BLOCK_CHANGE:
                return int(self.ms[i])
        return None


def _still_repeats(photo: Path, kept: Path, label: str) -> bool:
    """The last look, at both photos' own files."""
    try:
        mine, other = (json.loads(p.with_suffix(".json").read_text()) for p in (photo, kept))
        return (_removable(mine) and _label(mine) == label == _label(other)
                and kept.is_file())
    except (OSError, ValueError, AttributeError):
        return False


def _delete(found: list[tuple[Path, Path, str]]) -> tuple[int, int]:
    removed, freed = 0, 0
    for photo, kept, label in found:
        with sidecar_writes:
            if _still_repeats(photo, kept, label):
                freed += delete_sample(photo)
                removed += 1
        time.sleep(LET_OTHERS_IN)
    return removed, freed


def remove_duplicates(dataset_dir: Path, index: SidecarIndex, before: str) -> None:
    """Look at every labeled photo older than the stem ``before`` that has no
    record yet, oldest first."""
    rows = [row for row in index.snapshot() if _label(row[1]) and row[0] < before]
    with open(dataset_dir / FINGERPRINTS, "a+b", buffering=0) as file:
        kept = _Kept(file, room=len(rows))
        place = {f"sample_{ms}": i for i, ms in enumerate(kept.ms[:kept.count].tolist())}
        todo = []
        for stem, meta in rows:
            if stem in place:
                kept.codes[place[stem]] = _CODES.get(_label(meta), 0)
            else:
                todo.append((stem, meta))
        del place, rows
        found: list[tuple[Path, Path, str]] = []
        for done, (stem, meta) in enumerate(todo, 1):
            image, label = dataset_dir / f"{stem}.jpg", _label(meta)
            photo, code = _fingerprint(image), _CODES.get(label, 0)
            if photo is not None:
                older = kept.repeated_by(photo, code) if code and _removable(meta) else None
                twin = dataset_dir / f"sample_{older}.jpg"
                # Its record is not proof: a power cut can spoil that, or the photo.
                if older is not None and _alike(photo, _fingerprint(twin)):
                    found.append((image, twin, label))
                else:
                    try:
                        kept.add(photo, code)
                    except OSError:
                        _delete(found)  # makes room for the next clean-up
                        raise
            if len(found) == BATCH or done == len(todo):
                removed, freed = _delete(found)
                log.info("dataset: removed %d duplicate photos, freed %d MB "
                         "(looked at %d of %d new photos)", removed, freed // _MB, done, len(todo))
                found = []
            time.sleep(PACE_SECONDS)
