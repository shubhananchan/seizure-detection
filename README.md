# Seizure Detection — ML-Based Epileptic Seizure Detection from EEG

An LSTM pipeline (plus a small Flask app) that reads raw EEG recordings (EDF format) and flags epileptic seizure activity — built to cut down the hours a neurologist spends scrolling through signal by hand.

🩺 Indian Patent No. 592441, granted 16 June 2026 — *AI-Driven EEG System for Real-Time Epileptic Seizure Detection, Classification, and Remote Diagnosis*
🥇 CREST Gold Award (2025) · 🎖 IRIS 2024–25 National Fair Finalist ([paper](./docs/IRIS%202024-25%20Research%20Paper%20-%20Improved%20Epileptic%20Seizure%20Detection%20with%20Machine%20Learning.pdf))

## Why I built this

This one didn't start in a lab. It started at a dinner table, in a conversation with a neurologist neighbor about how much of her diagnostic day was just *reading* — scrolling hour after hour of EEG trace, by eye, looking for the handful of seconds that actually mattered. A cousin's own seizure diagnosis, delayed for exactly that reason, made the problem concrete rather than abstract.

I'd just finished a machine learning course under Prof. Pavlos Protopapas at Harvard SEAS and wanted to point it at something real, so I went and asked the people who actually do this work — neurologists and EEG technicians — what made their job slow. The answer wasn't "the model isn't accurate enough." It was that the raw signal is enormous, noisy, and every patient's baseline looks slightly different, so a human has to do the pattern-matching a machine should be faster at. That reframing — *this is a data problem wearing a medical costume* — is what turned it from a course project into something I kept building on for over a year.

I treated the signal the way I treat any big, unfamiliar system: break it into pieces small enough to reason about, then put them back together. A multi-hour EEG trace became overlapping 5-second windows; each window became a handful of statistical, frequency-band, and wavelet features instead of raw voltage; the class imbalance in real seizure data (seizures are rare — that's the whole point) got corrected before the model ever saw it. The LSTM on top of that is almost the easy part.

The thing I'm most particular about is the UI. It would've been easy to ship a model that just prints "seizure" or "not seizure" and call it done — but a neurologist who can't see *why* the model flagged a segment has no reason to trust it, and no way to catch it when it's wrong. So the Flask app renders the raw trace with the flagged windows highlighted, and lets a clinician confirm or override each call. That feedback is what the whole project is actually for: not replacing the diagnosis, just getting a human to the right five seconds of signal faster.

## How it works

1. **Load & filter** — read the EDF recording (`pyedflib`), band-pass filter 0.5–45 Hz with a Butterworth filter to strip drift and high-frequency noise.
2. **Window** — slice the cleaned signal into 5-second windows with 2.5-second overlap, so no seizure onset falls neatly between two windows.
3. **Feature extraction**, per window:
   - Statistical: mean, standard deviation, variance, skew, kurtosis
   - Band power: delta/theta/alpha/beta/gamma, via Welch PSD
   - Wavelet energy: 5-level discrete wavelet decomposition (`db5`)
4. **Class balancing** — SMOTE to correct for how rare true seizure segments are in the (anonymized, NEDC-sourced) training data, so the model isn't just rewarded for guessing "normal."
5. **Classify** — a two-layer LSTM (128 → 64 units) trained with stratified k-fold cross-validation, early stopping, and checkpointing on the best fold.
6. **Serve** — a Flask app (`application/`) takes an uploaded `.edf` file, runs it through the same pipeline, and renders the trace with likely-seizure windows highlighted (Plotly) for a clinician to review.

## Results

~95% classification accuracy on held-out EEG segments, cutting the time to flag a seizure-relevant stretch of signal by roughly 85% versus manual review — the basis for the CREST Gold Award and the IRIS National Fair finalist paper in [`docs/`](./docs).

## Contents

- [`model_3.py`](./model_3.py) — preprocessing, feature extraction, and LSTM training (cross-validation, checkpointing)
- [`preprocess.py`](./preprocess.py) — EEG signal preprocessing utilities
- [`application/`](./application) — the Flask web app (`app.py`, templates, trained model)
- [`saved_models1/`](./saved_models1) — per-fold models, final model, and the preprocessed feature cache
- [`docs/`](./docs) — the IRIS research paper write-up

## Data

Trained and tested on anonymized EEG recordings sourced from the NEDC EEG corpus. The raw `.edf` files aren't included here — they're covered by a data-use agreement and aren't mine to redistribute.

## Disclaimer

A research and competition project, not a certified diagnostic tool.
</content>
