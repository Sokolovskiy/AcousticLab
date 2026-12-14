---
license: other
task_categories:
  - audio-classification
tags:
  - drone
  - uav
  - acoustic-detection
  - c-uas
  - audio
  - wake-word-detection
  - log-mel
  - challenge-5
pretty_name: Unified Drone-Acoustic C-UAS
size_categories:
  - 100K<n<1M
configs:
- config_name: clips
  data_files:
  - split: train
    path: clips/train-*.parquet
  - split: validation
    path: clips/validation-*.parquet
  - split: test
    path: clips/test-*.parquet
- config_name: windows_5s
  data_files:
  - split: train
    path: windows_5s/train-*.parquet
  - split: validation
    path: windows_5s/validation-*.parquet
  - split: test
    path: windows_5s/test-*.parquet
dataset_info:
- config_name: clips
  features:
  - name: sample_id
    dtype: string
  - name: source
    dtype: string
  - name: source_repo
    dtype: string
  - name: source_file
    dtype: string
  - name: audio
    dtype: audio
    sampling_rate: 16000
  - name: orig_sampling_rate
    dtype: int32
  - name: duration_s
    dtype: float32
  - name: window_index
    dtype: int32
  - name: window_start_s
    dtype: float32
  - name: window_sec
    dtype: float32
  - name: sound_class
    dtype:
      class_label:
        names: ['drone_buzz', 'vehicle_mechanical', 'explosion', 'ambient_outdoor', 'unknown']
  - name: has_drone_audio
    dtype: bool
  - name: labeled
    dtype: bool
  - name: source_label
    dtype: string
  - name: group_id
    dtype: string
  - name: split
    dtype:
      class_label:
        names: ['train', 'validation', 'test']
  - name: text
    dtype: string
  - name: drone_model
    dtype: string
  - name: distance_m
    dtype: float32
  - name: altitude_m
    dtype: float32
  - name: azimuth_deg
    dtype: float32
  - name: yaw_deg
    dtype: float32
  - name: speed_mps
    dtype: float32
  - name: throttle
    dtype: string
  - name: environment
    dtype: string
  - name: non_drone_source
    dtype: string
  - name: weather
    dtype: string
- config_name: windows_5s
  features:
  - name: sample_id
    dtype: string
  - name: source
    dtype: string
  - name: source_repo
    dtype: string
  - name: source_file
    dtype: string
  - name: orig_sampling_rate
    dtype: int32
  - name: duration_s
    dtype: float32
  - name: window_index
    dtype: int32
  - name: window_start_s
    dtype: float32
  - name: window_sec
    dtype: float32
  - name: sound_class
    dtype:
      class_label:
        names: ['drone_buzz', 'vehicle_mechanical', 'explosion', 'ambient_outdoor', 'unknown']
  - name: has_drone_audio
    dtype: bool
  - name: labeled
    dtype: bool
  - name: source_label
    dtype: string
  - name: group_id
    dtype: string
  - name: split
    dtype:
      class_label:
        names: ['train', 'validation', 'test']
  - name: text
    dtype: string
  - name: drone_model
    dtype: string
  - name: distance_m
    dtype: float32
  - name: altitude_m
    dtype: float32
  - name: azimuth_deg
    dtype: float32
  - name: yaw_deg
    dtype: float32
  - name: speed_mps
    dtype: float32
  - name: throttle
    dtype: string
  - name: environment
    dtype: string
  - name: non_drone_source
    dtype: string
  - name: weather
    dtype: string
  - name: clip_sample_id
    dtype: string
  - name: spectrogram
    dtype: image
---

# Unified Drone-Acoustic C-UAS Dataset

A single Hugging Face dataset unifying public drone-acoustic corpora with the
Paris Hackathon 2026 **Challenge 5 (acoustic-visual C-UAS)** pack, normalized to
one schema so the same data can drive the challenge baseline (MobileNetV3-Small on
224x224 log-mel PNGs of 5 s windows) or any other architecture (raw-audio CRNNs,
transformers, handcrafted-feature models).

## Configs

| config | rows | contents |
|---|---|---|
| `clips` | one row per source clip | full-length audio (16 kHz mono WAV, `audio` column) + unified labels + rich metadata |
| `windows_5s` | one row per 5.0 s window | challenge-format window: **224x224 log-mel PNG** (`spectrogram`) + labels + metadata + `clip_sample_id` to join raw window audio from `clips` |

Each config has `train` / `validation` / `test` splits.

## Schema (both configs)

| column | type | meaning |
|---|---|---|
| `sample_id` | string | unique row id (`<source>__<file>__w<idx>` for windows) |
| `source` | string | provenance key: `dads`, `droneaudioset`, `itu-aris`, `bucket-drone`, `drone-test2`, `dronedata`, `zenodo-15190811`, `uavirbase`, `challenge5` |
| `source_repo` | string | original HF/Zenodo repo or local pack |
| `source_file` | string | original relative path / file name |
| `audio` | Audio(16 kHz) | `clips` only: mono, resampled to 16 kHz, PCM-16 WAV bytes |
| `orig_sampling_rate` | int32 | sampling rate in the source |
| `duration_s` | float32 | true (unpadded) duration of this row |
| `window_index`, `window_start_s`, `window_sec` | int32/float32 | windowing info (0 / 0 / clip length in `clips`; idx / start / 5.0 in `windows_5s`) |
| `sound_class` | ClassLabel | challenge mapping: `drone_buzz`, `vehicle_mechanical`, `explosion`, `ambient_outdoor`, `unknown` |
| `has_drone_audio` | bool | **wake target** for Challenge 5 (`wake_triggered` ground truth) |
| `labeled` | bool | false only for the held-out `challenge5` test clips |
| `source_label` | string | original label text (`label=1`, `data_type=drone-only`, `drone_interval_03`, `class_code=OO`, ...) |
| `group_id` | string | recording/session/interval group — **split at group boundaries to avoid leakage** |
| `split` | ClassLabel | `train` / `validation` / `test` |
| `text` | string | free-text provenance / description |
| `spectrogram` | Image | `windows_5s` only: 224x224 RGB log-mel PNG rendered exactly like the challenge pack (hann, n_fft=1024, hop=354, center-pad, slaney mel x224 area-normed 0-8 kHz, power=2, dB top_db=80, per-image min-max, low freq at bottom); `challenge5` rows store the organizers' own precomputed PNGs verbatim |
| `clip_sample_id` | string | `windows_5s` only: `sample_id` of the parent row in `clips` (join for raw window audio) |
| `drone_model` | string | UAV make/model when known (e.g. `DJI Mavic 3 cine`, `drone2`, `DJI Matrice 300 RTK`) |
| `distance_m` | float32 | source-to-mic distance in metres (-1 = unknown) |
| `altitude_m` | float32 | source height/altitude in metres (-1 = unknown) |
| `azimuth_deg` | float32 | bearing of source relative to microphone, degrees (-1 = unknown; -2 = moving, see `speed_mps`) |
| `yaw_deg` | float32 | source orientation (Front=0, Right=90, Back=180, Left=270) (-1 = unknown) |
| `speed_mps` | float32 | source speed m/s when known (0 = hover/static, -1 = unknown, -2 = moving but unmeasured) |
| `throttle` | string | rotor throttle category when known (`low`/`high`, DroneAudioSet) |
| `environment` | string | recording environment (`outdoor urban`, `indoor room`, ...) |
| `non_drone_source` | string | what a negative clip actually contains (`speech commands`, `speaker playback`, `other object`, ...) |
| `weather` | string | weather/location notes when available (UaVirBASE, Zenodo 15190811) |

## Label mapping to the Challenge-5 classes

- `drone_buzz` / `has_drone_audio=true`: any source recording with a UAV present
  (DADS label 1, ITU `drone`, bucket `drone/data/1`, DroneAudioSet `drone-only` &
  `drone-with-source`, drone-test2 label 1, DroneData `T*` sessions, Zenodo
  15190811 all wavs incl. `sekwencja` speech-in-drone-presence, UaVirBASE sessions,
  challenge5 `has_drone_audio=true`).
- `ambient_outdoor` / false: DADS label 0, ITU `background`, bucket `drone/data/0`,
  DroneAudioSet `source-only` (speaker sources), drone-test2 label 0 (`other`), DroneData `NO` sessions, challenge5 non-drone classes.
- `vehicle_mechanical`: challenge5 clips + `esc50` vehicle/mechanical categories (engine, helicopter, chainsaw, siren, ...) + `audioset` vehicle/engine segments. DroneData `OO` "other objects" sessions map to `unknown` with `non_drone_source="other object ..."`.
- `explosion`: challenge5 clips + `shared` (SHAReD / INL high-explosive detonations, distance & yield in metadata) + `audioset` explosion-family segments (Explosion, Gunshot, Fireworks, Burst, Eruption, Boom).
- `unknown` / `labeled=false`: challenge5 **test** split (held out by organizers).

## Split policy (leakage-safe)

- `challenge5` rows keep the official split (train/valid/test).
- `itu-aris` rows keep the official `split_interval_disjoint.json` assignment
  (segments overlap 50 %, so interval-disjoint splitting is required).
- all other external rows are assigned by a deterministic **group hash**
  (`md5(source|group_id) % 100` -> 90% train / 5% validation / 5% test), so no
  `group_id` appears in two splits.

## Sources

| source key | origin | license | notes |
|---|---|---|---|
| `challenge5` | local Paris Hackathon 2026 pack (62 x 5 s clips) | challenge pack | 48 train / 8 valid labeled, 6 test held out |
| `dads` | HF `geronimobasso/drone-audio-detection-samples` (DADS) | MIT | **all 180 320 clips** (39 shards), binary drone / no-drone |
| `droneaudioset` | HF `ahlab-drone-project/DroneAudioSet` | MIT | **all 394 shards** (drone-only / drone-with-source / source-only); 8-channel float64 arrays downmixed to mono; paths encode drone model, mic distance, throttle, speaker loudness, room |
| `itu-aris` | HF `imm61/itu-aris-lab-acoustic-drone-dataset` | CC-BY-4.0 | full 5 491 x 1 s segments, group-disjoint splits |
| `bucket-drone` | HF bucket `yaroslav2005/drone-datasets-bucket` `drone/` | see bucket | 11 329 wavs + metadata.csv (DroneAudioDataset layout) |
| `drone-test2` | same bucket `drone_all_test_datasets_2/` | see bucket | 8 parquet shards, binary drone/other |
| `dronedata` | same bucket `DroneData/data.zip` | see bucket | `.wav` previews of 112 labeled sessions (NO/OO/T1/T2/T3/T6) extracted via range-reads; the 64 MB `.bin` files are radar data (not audio) and are excluded |
| `zenodo-15190811` | Zenodo 15190811 (Miesikowska, UAV + speech outdoors) | CC-BY-4.0 | **all 17 drone zips x 90 wavs = 1 530 files** (OLYMPUS LS-11); file names encode drone id / altitude / distance / date; the PDF model + place/weather table is parsed into `drone_model` / `environment` / `weather` |
| `uavirbase` | Zenodo 15391924 (UaVirBASE, multi-mic UAV SSL) | CC-BY-4.0 | **all 132 sessions**; `Microphone_array/<sess>/output.wav` downmixed to mono; `label.json` parsed into drone model, distance, height, azimuth, rotation->yaw, movement, weather |
| `shared` | Harvard Dataverse doi:10.7910/DVN/ROWODP (**SHAReD** smartphone high-explosive recordings) + INL extended 10-min recordings | CC0 | explosion snippets (`microphone_data`) + ambient snippets per event/phone; INL 10-min tapes chunked to 5 s and energy-labeled; `distance_from_explosion_m` / `source_yield_kg` / phone model parsed into metadata; source of the dataset used in PMC11511011 (Sensors 24(21):6688) |
| `esc50` | GitHub `karolpiczak/ESC-50` (also used by PMC11511011) | CC-BY-NC-3.0 | **all 2 000 clips** (50 classes, 5 folds); vehicle/mechanical categories -> `vehicle_mechanical`, the rest -> `ambient_outdoor`, category kept in `non_drone_source` / `text` |
| `audioset` | AudioSet (research.google.com/audioset) via HF mirror `agkphysics/AudioSet` | CC-BY-4.0 | explosion-family (Explosion, Gunshot/gunfire, Fireworks, Burst/pop, Eruption, Boom) -> `explosion`; vehicle/engine family -> `vehicle_mechanical`; YouTube `video_id` + ontology labels kept in `source_file` / `non_drone_source` |

The bucket's `didgeridoo-earth-drone-v2` clips (141 files) are a **musical instrument**, not a UAV, and were deliberately excluded.

Zenodo record 7477569 (UAV **image** dataset, COCO/YOLO/VOC) is visual, not acoustic:
it is intentionally excluded from this audio dataset; use it for the optical
(RF-DETR) side of the C-UAS pipeline.

## Usage

```python
from datasets import load_dataset

ds = load_dataset("Tonic/unified-drone-acoustic-cuas", "windows_5s")
row = ds["train"][0]
row["spectrogram"]                                       # 224x224 RGB PIL image
row["has_drone_audio"], row["sound_class"]               # wake + class targets
row["clip_sample_id"]                                    # join key into the clips config

clips = load_dataset("Tonic/unified-drone-acoustic-cuas", "clips")
clip = clips["train"][0]
clip["audio"]["array"], clip["audio"]["sampling_rate"]   # 16 kHz mono numpy array

# challenge baseline: feed row["spectrogram"] straight into the MobileNetV3 ONNX
# (input [1,3,224,224] in [0,1]); raw-audio models can use the clips config instead.

# leakage-safe custom split: group by group_id
from collections import defaultdict
g = defaultdict(list)
for i, gid in enumerate(ds["train"]["group_id"]):
    g[gid].append(i)
```


## Row counts (from build manifest)

| config | split | rows | by source |
|---|---|---|---|
| clips | test | 11130 | bucket-drone=534, challenge5=6, dads=9089, drone-test2=247, droneaudioset=105, esc50=144, itu-aris=824, shared=88, uavirbase=13, zenodo-15190811=80 |
| clips | train | 187256 | bucket-drone=10265, challenge5=48, dads=162317, drone-test2=4548, droneaudioset=1257, dronedata=112, esc50=1744, itu-aris=3844, shared=1644, uavirbase=107, zenodo-15190811=1370 |
| clips | validation | 10833 | bucket-drone=530, challenge5=8, dads=8914, drone-test2=239, droneaudioset=63, esc50=112, itu-aris=823, shared=52, uavirbase=12, zenodo-15190811=80 |
| windows_5s | test | 14915 | bucket-drone=534, challenge5=6, dads=9706, drone-test2=247, droneaudioset=2445, esc50=144, itu-aris=824, shared=88, uavirbase=104, zenodo-15190811=817 |
| windows_5s | train | 242468 | bucket-drone=10265, challenge5=48, dads=176453, drone-test2=4548, droneaudioset=29319, dronedata=333, esc50=1744, itu-aris=3844, shared=1644, uavirbase=908, zenodo-15190811=13362 |
| windows_5s | validation | 13781 | bucket-drone=530, challenge5=8, dads=9667, drone-test2=239, droneaudioset=1467, esc50=112, itu-aris=823, shared=52, uavirbase=96, zenodo-15190811=787 |

## Caveats

- External negatives are heterogeneous (urban/indoor backgrounds, speech, music);
  they map to `ambient_outdoor` only coarsely — keep `source`/`source_label` to filter.
- `vehicle_mechanical` and `explosion` outside the challenge pack come from `shared` / `esc50` / `audioset` (see Sources).
- `energy_savings_pct` / optical inactivity in Challenge 5 is a duty-cycle proxy, not
  measured energy.
