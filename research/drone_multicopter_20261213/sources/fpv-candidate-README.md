# Acoustic Dataset — Shahed-type and FPV Drone Signatures

Preprocessed audio segments used to train and evaluate the classification models
described in the accompanying paper.

## Contents

`drone_audio_dataset.zip` contains both classes in separate folders:

```
drone_audio_dataset/
├── shahed/     [N1] clips — Shahed-type loitering munition signatures
├── fpv/        [N2] clips — FPV / small quadrotor signatures
└── sources.csv Source URL and timestamp for every clip
```

## Audio specification

All clips share a uniform format:

- **Sample rate:** 16,000 Hz
- **Bit depth:** 16-bit PCM
- **Channels:** Mono
- **Clip length:** [N] s, uniform across both classes
- **Container:** WAV (RIFF)

The 16 kHz rate was selected for compatibility with the YAMNet front end, which
expects 16 kHz mono input.

## Preprocessing

Source recordings were manually screened to exclude segments containing clipping,
dropouts, narration or commentary, background music, and overlapping non-target
sources. Retained material was downmixed to mono, resampled to 16 kHz, and cut to
uniform-length segments. Verified across the released set: no clipped samples and
negligible DC offset.


## Signal characteristics

The two classes are spectrally distinct, which motivates the acoustic approach
taken in the paper:

**Shahed class** — Energy is concentrated in a narrow low-frequency band, with
approximately 81% of total spectral power between 200 and 500 Hz. A harmonic
series is present with a fundamental near 227 Hz and clearly resolved partials at
roughly 453, 660, 914, 1117, and 1359 Hz. Content above 2 kHz is negligible.

**FPV class** — Energy is broadband and concentrated in the upper bands, with the
majority of spectral power above 2 kHz. Low-frequency content below 500 Hz
accounts for a small fraction of total power. Profiles vary with platform: higher-RPM
racing builds place more energy above 4 kHz, while consumer platforms such as the
DJI Avata peak nearer 3 kHz.

## Notice

These segments are brief excerpts of third-party material, extracted and shared
solely for non-commercial academic research in acoustic drone detection. Copyright
in the underlying recordings remains with the original rights holders. Anyone with
a claim regarding specific material may open an issue and the material will be
removed.

## Citation

[TBC]
