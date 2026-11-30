"""Application-level packet delivery trace generators at 50 Hz (h = 20 ms).

Supports:
  - Fixed sustained delays: delay0, delay1, delay2, delay3, delay4
  - Paired equal-PER loss schedules (4.97% drop, 368/7409 packets):
      * spaced_5pct : 4 isolated drops per 80-tick block (20 ticks apart)
      * burst_5pct  : 4 consecutive drops per 80-tick block (80 ms outage)
  - Industrial wireless/wired stochastic profiles:
      * tsn_jitter  : 0% loss, bounded 1-tick release overrun (p=0.15)
      * urllc_mixed : 4.97% 4-tick bursts + independent delay in {0,1,2} ticks
      * ge_wireless : Gilbert-Elliott 2-state Markov fading channel + fade jitter
"""
import numpy as np


def delivery_trace(frames: int, profile: str, seed: int = 0):
    """Return (latest_idx, dropped_count, raw_drop_mask, raw_delay_ticks).

    Frame 0 always arrives on time (d_0 = 0, not dropped) to bootstrap the receiver.
    Superseded out-of-order packets never overwrite newer commands.
    """
    ticks = np.arange(frames, dtype=np.int64)
    drop = np.zeros(frames, dtype=bool)
    delay = np.zeros(frames, dtype=np.int64)
    rng = np.random.default_rng(seed)

    if profile.startswith("delay"):
        d = int(profile[5:])
        delay[:] = d
    elif profile in ("spaced_5pct", "burst_5pct", "urllc_mixed"):
        for start in range(1, frames - 79, 80):
            offset = int(rng.integers(77))
            if profile == "spaced_5pct":
                slots = (offset + np.arange(4) * 20) % 80
            else:
                slots = offset + np.arange(4)
            drop[start + slots] = True
        if profile == "urllc_mixed":
            delay = rng.integers(0, 3, size=frames, dtype=np.int64)
    elif profile == "tsn_jitter":
        # Deterministic Ethernet/TSN with occasional 1-tick guardband/release miss
        delay = (rng.random(frames) < 0.15).astype(np.int64)
    elif profile == "ge_wireless":
        # Gilbert-Elliott 2-state Markov wireless channel:
        #   Good state (0): p_loss = 0.005, delay = 0
        #   Bad  state (1): p_loss = 0.85,  delay in {1, 2} ticks
        #   P(G->B) = 0.015, P(B->G) = 0.25 -> pi_B = 0.0566, mean burst ~4 ticks (80 ms)
        #   Expected PER ~ 0.9434*0.005 + 0.0566*0.85 = 5.28%
        p_gb, p_bg = 0.015, 0.25
        state = 0
        u_trans = rng.random(frames)
        u_loss = rng.random(frames)
        u_jit = rng.integers(1, 3, size=frames, dtype=np.int64)
        for t in range(1, frames):
            if state == 0:
                if u_trans[t] < p_gb:
                    state = 1
            else:
                if u_trans[t] < p_bg:
                    state = 0
            if state == 0:
                drop[t] = u_loss[t] < 0.005
                delay[t] = 0
            else:
                drop[t] = u_loss[t] < 0.85
                delay[t] = u_jit[t]
    else:
        raise ValueError(f"Unknown channel profile: {profile}")

    drop[0] = False
    delay[0] = 0
    arrival = ticks + delay
    usable = (~drop) & (arrival < frames)
    latest = np.zeros(frames, dtype=np.int64)
    np.maximum.at(latest, arrival[usable], ticks[usable])
    latest = np.maximum.accumulate(latest)
    assert np.all(latest <= ticks)
    return latest, int(drop.sum()), drop, delay
