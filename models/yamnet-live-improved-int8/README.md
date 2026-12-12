# YAMNet live INT8 — ESP32-S3 N16R8 candidate

Model: `yamnet-google-verified-int8.tflite` · **4,044,176 bytes** · 521 original classes.
Derived from original Google weights by BatchNorm folding, positive activation-channel rescaling and real-audio PTQ; no gradient training. The FP32 transformation is numerically checked.

Input: int8 [1,96,64] log-magnitude mel; output: int8 [1,521] independent sigmoid scores. See `deployment.json` for all quantization parameters and the exact frontend.

Validation-selected threshold **0.085**, raw int8 cutoff **-106**, applies to 103 validated MIDs. Other classes have not been threshold-calibrated in this study; the contract uses a manual 0.3 cutoff for them.

`inference_contract.h` contains numeric constants and a per-class threshold mask only. It is not a complete or board-tested firmware implementation. Audio frontend, TFLM arena, operator registration, capture buffering, ESP-NN parity and measured latency remain board work.

Operators present in this file:

- CONV_2D v3 × 14
- DEPTHWISE_CONV_2D v3 × 13
- FULLY_CONNECTED v4 × 1
- LOGISTIC v2 × 1
- MEAN v2 × 1
- RESHAPE v1 × 1

Pretrained Google YAMNet weights: Apache-2.0; original source: [Google YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet). The audio calibration corpus is referenced by provenance hashes, and is not included in this bundle.
