"""Four classic EMG features per channel, and two ways to put people on the same scale."""

import numpy as np


def extract(x):
    """Turn windows (n x channels x samples) into features (n x 4*channels).

    - log RMS: how strongly the muscle works
    - log waveform length: how much the signal moves in total
    - zero crossings and slope changes: how fast it wiggles
    """
    step = np.diff(x, axis=2)
    rms = np.sqrt(np.mean(x**2, axis=2))
    length = np.mean(np.abs(step), axis=2)
    crossings = np.mean(x[:, :, 1:] * x[:, :, :-1] < 0, axis=2)
    turns = np.mean(step[:, :, 1:] * step[:, :, :-1] < 0, axis=2)
    return np.hstack([np.log(rms + 1), np.log(length + 1), crossings, turns]).astype(np.float32)


def standardise(features, person, reference):
    """Subtract each person's own mean and divide by their own spread.

    `reference` marks the windows used to measure mean and spread. No gesture
    labels are needed, so a new user only has to wear the armband and move.
    """
    out = np.empty_like(features)
    for p in np.unique(person):
        mine = person == p
        base = features[mine & reference]
        out[mine] = (features[mine] - base.mean(axis=0)) / (base.std(axis=0) + 1e-6)
    return out


def scale_signal(x, person, reference):
    """The same idea for the raw signal: divide every channel by the person's own RMS."""
    out = np.empty_like(x)
    for p in np.unique(person):
        mine = person == p
        out[mine] = x[mine] / np.sqrt(np.mean(x[mine & reference] ** 2, axis=(0, 2)))[:, None]
    return out
