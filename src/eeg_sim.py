"""
Synthetic EEG generator for three mental states: focused, relaxed, drowsy.

The signal model follows well-known patterns from EEG research:
  * Relaxed (eyes closed): strong alpha rhythm (8-13 Hz), largest over the back of the head (Oz, Pz)
  * Focused (active task): alpha is suppressed, beta (13-30 Hz) rises, mostly over frontal/central sites
  * Drowsy: alpha fades, slow theta (4-8 Hz) and delta (1-4 Hz) waves take over

Each channel = background 1/f-like noise + bursty band oscillations + occasional eye-blink artifacts.
Every simulated "subject" gets their own alpha peak frequency and band gains, so the model has to
generalise across people instead of memorising one brain.

The same equations are mirrored in docs/app.js so the live browser demo produces comparable signals.
No real participant data is used anywhere in this project.
"""
import numpy as np

FS = 128                      # sampling rate (Hz)
CHANNELS = ["Fz", "Cz", "Pz", "Oz"]
STATES = ["focused", "relaxed", "drowsy"]
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}

# Peak amplitude (microvolts) of each band's oscillation, per state
STATE_AMP = {
    "focused": {"delta": 6.0, "theta": 7.0, "alpha": 6.0, "beta": 9.0, "gamma": 2.0},
    "relaxed": {"delta": 6.0, "theta": 6.0, "alpha": 20.0, "beta": 4.5, "gamma": 1.6},
    "drowsy":  {"delta": 11.0, "theta": 14.0, "alpha": 8.0, "beta": 3.5, "gamma": 1.4},
}
# How strongly each band shows up at each electrode (scalp topography), order = CHANNELS
TOPO = {
    "delta": [1.0, 1.0, 0.9, 0.8],
    "theta": [1.0, 0.9, 0.7, 0.6],
    "alpha": [0.35, 0.5, 0.85, 1.0],
    "beta":  [1.0, 0.9, 0.7, 0.6],
    "gamma": [1.0, 0.8, 0.6, 0.6],
}
BLINK_RATE = {"focused": 0.25, "relaxed": 0.0, "drowsy": 0.12}   # blinks per second
BLINK_TOPO = [1.0, 0.45, 0.15, 0.05]
NOISE_AMP = 7.0
N_OSC = 3                    # oscillators per band
FREQ_JITTER = 0.12           # frequency wander, as a fraction of the band width


def make_subject(rng):
    """Random per-person traits: overall gain, band gains, alpha peak and oscillator frequencies."""
    alpha_peak = rng.uniform(8.8, 11.5)
    freqs = {}
    for b, (lo, hi) in BANDS.items():
        if b == "alpha":
            freqs[b] = list(np.clip(alpha_peak + rng.normal(0, 0.4, N_OSC), 8.0, 12.9))
        else:
            freqs[b] = list(rng.uniform(lo + 0.2, hi - 0.2, N_OSC))
    return {
        "gain": float(np.exp(rng.normal(0, 0.2))),
        "band_gain": {b: float(np.exp(rng.normal(0, 0.18))) for b in BANDS},
        "alpha_peak": float(alpha_peak),
        "freqs": {b: [float(f) for f in fs] for b, fs in freqs.items()},
    }


def generate(subject, state, seconds, rng):
    """Continuous multichannel EEG (µV) for one subject in one state. Returns array (channels, samples)."""
    n = int(seconds * FS)
    t = np.arange(n) / FS
    amp = STATE_AMP[state]
    out = np.zeros((len(CHANNELS), n))

    # slowly drifting "how strongly am I in this state" factor (AR(1) on log scale, ~4 s memory)
    a = np.exp(-1 / (4 * FS))
    z = np.zeros(n)
    e = rng.normal(0, np.sqrt(1 - a * a) * 0.35, n)
    for i in range(1, n):
        z[i] = a * z[i - 1] + e[i]
    intensity = np.exp(z)

    for b in BANDS:
        for f in subject["freqs"][b]:
            phase = rng.uniform(0, 2 * np.pi)
            env_f = rng.uniform(0.2, 0.8)          # bursts: amplitude waxes and wanes
            env = 0.65 + 0.35 * np.sin(2 * np.pi * env_f * t + rng.uniform(0, 2 * np.pi))
            # real brain rhythms are not pure tones: the frequency wanders a little (AR(1) drift, ~0.5 s memory)
            lo, hi = BANDS[b]
            sd = FREQ_JITTER * (hi - lo)
            ad = np.exp(-1 / (0.5 * FS))
            dn = rng.normal(0, sd * np.sqrt(1 - ad * ad), n)
            drift = np.zeros(n)
            for i in range(1, n):
                drift[i] = ad * drift[i - 1] + dn[i]
            inst_f = np.clip(f + drift, lo, hi)
            wave = np.sin(2 * np.pi * np.cumsum(inst_f) / FS + phase) * env
            band_amp = amp[b] * subject["band_gain"][b] / np.sqrt(N_OSC)
            # the state's signature band follows the intensity drift
            if (state, b) in {("focused", "beta"), ("relaxed", "alpha"), ("drowsy", "theta")}:
                wave = wave * intensity
            for c in range(len(CHANNELS)):
                out[c] += band_amp * TOPO[b][c] * wave

    # background noise: AR(1) "pink-ish" noise + a little white noise, independent per channel
    for c in range(len(CHANNELS)):
        w = rng.normal(0, 1, n)
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = 0.95 * x[i - 1] + w[i]
        out[c] += NOISE_AMP * x / 3.2 + rng.normal(0, 1.5, n)

    # eye blinks: big slow bumps over the front of the head
    n_blinks = rng.poisson(BLINK_RATE[state] * seconds)
    for _ in range(n_blinks):
        t0 = rng.uniform(0, seconds)
        bump = 110 * np.exp(-0.5 * ((t - t0) / 0.08) ** 2)
        for c in range(len(CHANNELS)):
            out[c] += BLINK_TOPO[c] * bump

    return out * subject["gain"]


def epochs(signal, seconds=2.0, step=1.0):
    """Cut a continuous recording into overlapping windows: (n_epochs, channels, samples)."""
    w, s = int(seconds * FS), int(step * FS)
    starts = range(0, signal.shape[1] - w + 1, s)
    return np.stack([signal[:, i:i + w] for i in starts])
