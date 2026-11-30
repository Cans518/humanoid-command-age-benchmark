"""Generate delivery traces in 20 ms ticks. Frame zero bootstraps each receiver."""
import numpy as np


def delivery_trace(frames, profile, seed=0):
    ticks = np.arange(frames)
    drop = np.zeros(frames, dtype=bool)
    rng = np.random.default_rng(seed)
    if profile.startswith("delay"):
        delay = np.full(frames, int(profile[5:]))
    else:
        delay = np.zeros(frames, dtype=int)
        for start in range(1, frames - 79, 80):
            offset = rng.integers(77)
            slots = (offset + np.arange(4) * 20) % 80 if profile == "isolated" else offset + np.arange(4)
            drop[start + slots] = True
        if profile == "mixed":
            delay = rng.integers(0, 3, size=frames)
    arrival = ticks + delay
    arrival[0] = 0
    usable = (~drop) & (arrival < frames)
    latest = np.zeros(frames, dtype=int)
    np.maximum.at(latest, arrival[usable], ticks[usable])
    latest = np.maximum.accumulate(latest)
    assert np.all(latest <= ticks)
    return latest, int(drop.sum())
