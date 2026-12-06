# NeuroFocus: a live EEG brain-state classifier

**Neuroscience × AI.** A simulated 4-channel EEG streams in real time. Lab-standard signal processing turns it into brain-rhythm power, and a machine-learning model reads whether the brain is **focused**, **relaxed** or **drowsy**, live in your browser.

**[▶ Live demo](https://nilanbeigibeigi.github.io/neurofocus/)** · built by [Nilan Beigi](https://nilanbeigibeigi.github.io/Nilan-Portfolio/)

![NeuroFocus live demo](docs/screenshot.png)

> Simulated data only. This is an educational project, not a medical device. No real participant data is used.

## Results

| Model | Accuracy on unseen people | Macro F1 |
|---|---|---|
| **Logistic Regression** (used in the demo) | **95.1%** | 0.951 |
| Random Forest | 94.0% | 0.940 |

The models are evaluated with **subject-wise cross-validation** (GroupKFold, 6 folds). The model is always tested on "people" it never saw during training. That's the honest way to evaluate EEG models, because brains differ a lot between people.

Dataset: 6,408 two-second epochs from 24 synthetic subjects (90 s per state each), 23 features.

| Raw signal | Power spectrum |
|---|---|
| ![raw](results/raw_eeg.png) | ![spectra](results/spectra.png) |

| Confusion matrix | What the model relies on |
|---|---|
| ![cm](results/confusion_matrix.png) | ![features](results/feature_importance.png) |

The model learned the same signatures neuroscientists describe. **Frontal beta** (Fz) marks focus, **occipital alpha** (Oz, Pz) marks relaxation, and **theta** marks drowsiness.

## How it works

1. **Simulate the brain** (`src/eeg_sim.py`). Each electrode (Fz, Cz, Pz, Oz) combines three things:
   - 1/f-like background noise
   - bursty oscillations in five bands (delta, theta, alpha, beta, gamma), whose frequency drifts slightly like real rhythms
   - eye-blink artifacts

   Each state changes the band strengths according to known EEG patterns:
   - Relaxed: strong posterior alpha
   - Focused: alpha suppressed, frontal beta rises
   - Drowsy: theta and delta take over

   Every simulated person gets their own alpha peak frequency and band gains.
2. **Process the signal** (`src/features.py`). A Welch power spectral density (Hann window, 1 s segments, 50% overlap) runs on each 2 s window.
3. **Extract features**: log band power for 5 bands × 4 electrodes, plus three ratios (theta/beta at Fz, relative alpha at Oz, slow/fast at Cz).
4. **Classify** (`src/train.py`). Logistic regression and random forest are compared. The logistic model's weights are exported to `docs/model.json`.
5. **Run live** (`docs/app.js`). The browser re-implements the simulator, the Welch spectrum and the model in plain JavaScript, with no libraries. It predicts every 0.5 s.

## Run it yourself

```bash
pip install -r requirements.txt
python src/train.py            # builds data/, results/ and docs/model.json
cd docs && python -m http.server 8000   # open http://localhost:8000
```

## Project structure

```
src/eeg_sim.py      EEG simulator (states, topography, artifacts, per-person variation)
src/features.py     Welch PSD + band-power features
src/train.py        dataset, subject-wise CV, charts, model export
data/               generated feature table (CSV)
results/            charts + metrics.json
docs/               live web demo (GitHub Pages)
```

## Limitations and next steps

- Real EEG is noisier and varies more between people. Expect lower accuracy on real recordings.
- Next step: train on a public EEG dataset (for example, eyes-open vs eyes-closed or mental-workload recordings) and compare to the synthetic baseline.
- Possible extension: connect a consumer headset (Muse or OpenBCI) to stream real signals into the same pipeline.

**Tech:** Python (NumPy, scikit-learn, pandas, Matplotlib), JavaScript (Canvas, hand-written DFT), signal processing, machine learning.
