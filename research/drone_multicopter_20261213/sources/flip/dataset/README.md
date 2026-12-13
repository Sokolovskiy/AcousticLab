# UAV Acoustic Dataset, version 1.1.0

This recording-level dataset preserves synchronized signals from a 16-channel cross array for passive ground-based monitoring of small drones. The accompanying manuscript is being prepared for the Journal of the Audio Engineering Society.

## Scope

- 273 physical multichannel recordings: 200 UAV-positive recordings and 73 target-absent recordings.
- The negative class contains 28 self-collected real-background recordings and 45 controlled re-recordings of CC0 FSD50K non-UAV sounds.
- 4,368 mono WAV files (16 channels per recording), 48 kHz, 16-bit linear PCM.
- 7.2212 h after counting each physical recording once rather than counting channels separately.
- One JSON metadata document per physical recording.

Controlled replay recordings are explicitly marked `controlled_replay` and must not be described as naturally occurring field background. Original FSD50K identifiers and source provenance are retained in each JSON document.

## Layout

```text
data/
  real_uav/<session_id>/<recording_id>/
  real_background/<session_id>/<recording_id>/
  replayed_non_uav/<session_id>/<recording_id>/
metadata/
schemas/recording_metadata.schema.json
scripts/audit_release.py
release_audit_report.json
```

Each recording directory contains channels `ch-00` through `ch-15` and one recording-level JSON document. `metadata/recordings.csv`, `files.csv`, `sessions.csv`, `experimental_design.csv`, `recommended_splits.csv`, and `legacy_id_mapping.csv` provide flat indexes. `experimental_design.csv` now covers all 273 recordings and carries `split_group_id` for the relevant background/replay groups.

## Reuse and split rules

Split by physical `recording_id` before windowing. Keep all windows and all channels from one recording in one subset. Use `nominal_condition_id` for UAV condition-held-out analyses and `split_group_id`/the grouping rule in `recommended_splits.csv` to keep related background acquisitions or replay categories together when required.

Twelve newly added recordings had recorder stop-buffer tails differing by complete 4096-byte blocks. Only the time interval shared by all 16 channels was released; at most 4,096 samples (85.33 ms) were removed from an affected channel. Per-recording details are stored in `final_dataset_build_report.json` and the JSON quality-control warnings. Source RAW files were not modified.

## Integrity

The final audit covered all 273 JSON documents and 4,368 WAV files. Every recording has channels 0--15, all files are readable 48 kHz/16-bit/mono PCM, within-recording sample counts are equal, and the automated metadata geometry/event audit reports no errors. The report is stored in `release_audit_report.json`.

The audit uses Python 3.10 or newer and has no third-party dependencies. From the release directory, run:

```text
python scripts/audit_release.py --root .
```

The default run checks every WAV against its recorded SHA-256 digest and overwrites `release_audit_report.json`. Add `--no-hash` for a faster structural and metadata check. The script checks recording-ID uniqueness across JSON and indexes, the 16-channel WAV structure, event bounds, target-absent null fields, the distance/azimuth/elevation labels computed from each UAV's recorded Cartesian coordinates, and the completeness and consistency of `experimental_design.csv` and `recommended_splits.csv`. It also checks that controlled-replay items retain their FSD50K source identifiers. The script never changes audio or recording metadata.

`base_release_build_report.json` documents the historical 1.0.0 input (212 recordings). `final_dataset_build_report.json` and `release_audit_report.json` describe this 1.1.0 release (273 recordings).

## License and citation

The recordings and metadata are licensed under CC BY 4.0, approved by the dataset owner on 23 October 2026. The creators are WHL and Peng Chen, Southeast University. See `CITATION.cff` and the repository record for citation information.
