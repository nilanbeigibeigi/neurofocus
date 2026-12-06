"""
Feature extraction: Welch power spectrum -> band power per channel.

Kept deliberately simple (and written out by hand) so docs/app.js can reproduce it exactly in the browser.
"""
import numpy as np
from eeg_sim import FS, BANDS, CHANNELS

NPERSEG, NOVERLAP = 128, 64


def welch(x):
    """Power spectral density of a 1-D signal (Hann window, 50% overlap, mean removed per segment)."""
    win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(NPERSEG) / NPERSEG)   # periodic Hann
    scale = 1.0 / (FS * (win ** 2).sum())
    step = NPERSEG - NOVERLAP
    psds = []
    for i in range(0, len(x) - NPERSEG + 1, step):
        seg = x[i:i + NPERSEG]
        seg = (seg - seg.mean()) * win
        p = np.abs(np.fft.rfft(seg)) ** 2 * scale
        p[1:-1] *= 2
        psds.append(p)
    freqs = np.fft.rfftfreq(NPERSEG, 1 / FS)
    return freqs, np.mean(psds, axis=0)


def feature_names():
    names = [f"log_{b}_{ch}" for ch in CHANNELS for b in BANDS]
    return names + ["theta_beta_Fz", "alpha_rel_Oz", "slow_fast_Cz"]


def extract(epoch):
    """epoch: (channels, samples) -> feature vector."""
    bp = {}
    feats = []
    for c, ch in enumerate(CHANNELS):
        f, p = welch(epoch[c])
        df = f[1] - f[0]
        for b, (lo, hi) in BANDS.items():
            m = (f >= lo) & (f < hi)
            bp[(b, ch)] = p[m].sum() * df
            feats.append(np.log10(bp[(b, ch)] + 1e-9))
    total_oz = sum(bp[(b, "Oz")] for b in BANDS)
    feats.append(np.log10(bp[("theta", "Fz")] / bp[("beta", "Fz")]))
    feats.append(bp[("alpha", "Oz")] / total_oz)
    feats.append(np.log10((bp[("delta", "Cz")] + bp[("theta", "Cz")]) / (bp[("beta", "Cz")] + bp[("gamma", "Cz")])))
    return np.array(feats)
