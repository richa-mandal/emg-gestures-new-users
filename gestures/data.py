"""Load the 3DC recordings, drop duplicated ones and cut them into short windows."""

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal

FS = 1000                  # samples per second
WINDOW, STEP = 200, 100    # 200 ms windows, a new one every 100 ms
GLITCH = 8000              # normal EMG stays far below this; radio glitches reach 32,000

GESTURES = [
    "rest", "radial deviation", "wrist flexion", "ulnar deviation", "wrist extension",
    "supination", "pronation", "power grip", "open hand", "chuck grip", "pinch grip",
]


@dataclass
class Windows:
    """All windows of the dataset, with what we know about each one."""

    x: np.ndarray          # windows x channels x samples
    gesture: np.ndarray    # label, 0 to 10
    person: np.ndarray
    cycle: np.ndarray      # 0-3 = first session, 4-7 = second session

    def pick(self, mask):
        return Windows(self.x[mask], self.gesture[mask], self.person[mask], self.cycle[mask])


def list_recordings(root):
    """Return {(person, cycle, gesture): path}. Cycles 4-7 are the second session."""
    found = {}
    for path in Path(root).glob("Participant*/*/EMG/*.txt"):
        person = int(path.parts[-4].removeprefix("Participant"))
        cycle, gesture = map(int, re.search(r"gesture_(\d+)_(\d+)", path.name).groups())
        session = 0 if path.parts[-3] == "train" else 4
        found[person, session + cycle, gesture] = path
    return found


def drop_shared_recordings(recordings):
    """Remove recordings that appear under more than one person.

    In this copy of the dataset, persons 19 and 21 have identical files, and 13
    files are shared by persons 13 and 14. If they stayed, a "new" person could
    already be in the training data. When a whole person is a copy we keep one of
    the two; when only some files are shared we cannot tell whose they are, so
    both copies go.
    """
    owners = defaultdict(list)
    for key, path in recordings.items():
        owners[hashlib.md5(path.read_bytes()).hexdigest()].append(key)
    shared = [keys for keys in owners.values() if len({k[0] for k in keys}) > 1]

    per_pair = defaultdict(int)
    for keys in shared:
        per_pair[tuple(sorted({k[0] for k in keys}))] += 1
    files_of = lambda person: sum(1 for key in recordings if key[0] == person)
    copies = {pair[1] for pair, n in per_pair.items() if n == files_of(pair[1])}

    drop = {key for key in recordings if key[0] in copies}
    for keys in shared:
        if not copies & {k[0] for k in keys}:
            drop.update(keys)
    return {key: path for key, path in recordings.items() if key not in drop}


def clean(emg):
    """Clip radio glitches, then remove slow movement noise below 20 Hz."""
    sos = signal.butter(4, 20, "highpass", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, np.clip(emg, -GLITCH, GLITCH), axis=0)


def cut(emg):
    """Cut (time x channels) into overlapping windows (n x channels x samples)."""
    if len(emg) < WINDOW:
        return np.empty((0, emg.shape[1], WINDOW), dtype=np.float32)
    view = np.lib.stride_tricks.sliding_window_view(emg, WINDOW, axis=0)
    return view[::STEP].astype(np.float32)


def load(root="data/3DC", keep_shared=False, cache=None):
    """Load everything as one Windows object. The first call is slow, later ones use a cache."""
    cache = Path(cache or f"data/windows{'_all' if keep_shared else ''}.npz")
    if cache.exists():
        saved = np.load(cache)
        return Windows(*(saved[name] for name in ("x", "gesture", "person", "cycle")))

    recordings = list_recordings(root)
    if not keep_shared:
        recordings = drop_shared_recordings(recordings)
    parts, labels = [], []
    for key, path in sorted(recordings.items()):
        windows = cut(clean(np.loadtxt(path, delimiter=",", ndmin=2)))
        parts.append(windows)
        labels += [key] * len(windows)
    person, cycle, gesture = np.array(labels).T
    data = Windows(np.concatenate(parts), gesture, person, cycle)
    cache.parent.mkdir(exist_ok=True)
    np.savez(cache, x=data.x, gesture=gesture, person=person, cycle=cycle)
    return data
