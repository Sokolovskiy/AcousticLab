# Acoustic Model Lab — YAMNet FP32 vs EfficientAT MN04

Поточний застосунок використовує **оригінальні Google YAMNet FP32 та EfficientAT MN04 FP32**. INT8 не використовується у GUI й не конвертується під час ініціалізації. Історичні INT8-файли збережено для аудиту.

## Запуск

Windows 10/11 x64, Python **3.11 x64**, зафіксовані `requirements.txt` / `requirements-lock.txt`.

```powershell
cd C:\Projects\AcousticLab
powershell -ExecutionPolicy Bypass -File .\scripts\install.ps1 -RunTests
.\scripts\run.ps1
```

У поточній папці середовище й ваги вже готові. Перший installer завантажує оригінальні weights і mappings із SHA256 verify. `-SkipModels` пропускає завантаження; воно доступне через Model Manager. Після встановлення inference працює offline. Додаткова PTQ-конвертація не потрібна.

## Аналіз

Виберіть Microphone, Windows Loopback або Audio File і натисніть Start. Автоматичне захоплення вимкнено. Loopback використовує native sample rate endpoint; усі канали зводяться до mono для аналізу. WAV, MP3, FLAC, OGG; для файлів є Pause/Play, Stop та seek.

Live defaults: **0.975 s context, 0.5 s hop, одне найновіше pending window**. Моделі мають незалежні workers та preprocessing. Enabled вимикає inference, але залишає weights у RAM. EfficientAT навчався на довших clips: короткий live-контекст може впливати на результати.

Без capture packets понад 0.5 s поточні прогнози й графіки очищуються, статус No incoming audio. При поновленні loopback створюється новий epoch/context. Stop також очищує поточні результати. Classification History видалено.

- Live Analysis: реальний PCM, waveform/FFT/spectrogram, RMS/peak/dBFS, Top-K, latency, queue delay, audio age.
- Classes: усі оригінальні індекси/MID, пошук, сортування, динаміка класу.
- Input Mels: фактичні різні front ends обох моделей.
- Comparison: лише однакові source intervals, join за AudioSet MID; 521 спільний клас. Scores не є еквівалентними каліброваними ймовірностями.
- Benchmark: single/both modes, warmup, prep/inference/total, percentiles, RTF та process CPU/RSS. Process RSS не є RAM окремої моделі чи прогнозом ESP32 memory.
- Evaluation: JSON/CSV `file,mids`, multi-label Precision/Recall/F1/AP, per-class errors, export JSON. CSV MIDs розділяються `;`, file paths відносні до annotations.
- Model Manager: download/verify/cache, фактичні sizes, precision і provenance.

Settings у `%LOCALAPPDATA%\AcousticModelLab\settings.json`. Старі INT8 налаштування автоматично мігрують на FP32. TensorFlow threads задаються при старті через `TF_NUM_INTRAOP_THREADS` / `TF_NUM_INTEROP_THREADS` (типово 2); PyTorch threads — у Performance. Restore Defaults → Save відновлює defaults.

## Активні моделі

YAMNet: оригінальні Google `yamnet.h5`, **15 296 092 bytes**, 3 751 369 model variables включно з BatchNorm statistics, 521 клас, Apache-2.0. Офіційний Google preprocessing: mono16k, periodic Hann400/hop160/FFT512 magnitude, 64 HTK Mel bands125–7500, log offset .001, 96×64 patches/hop48. FP32 core отримує всі оригінальні масиви ваг із точною перевіркою рівності. Independent sigmoid та mean patches; квантування і softmax відсутні.

EfficientAT: офіційний `mn04_as_mAP_432.pt`, MobileNetV3 width0.4, **983 599 parameters**, **4 066 513 bytes**, 527 класів, FP32 CPU, MIT. Офіційний `AugmentMelSTFT.eval()`: mono32k, pre-emphasis.97, Hann800/hop320/FFT1024, 128 Kaldi Mel, fmax15000; аугментації вимкнені.

## Перевірка

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/compare_fp32_models.py
```

Результати порівняння — `docs/fp32-model-comparison.md`; чистий CPU benchmark — `docs/fp32-model-benchmark.json`; CSV та всі вектори — `reports/fp32-model-comparison/`. Перевірено 52 реальні записи та 477 live-вікон. Тести включають відповідність оригінальному Google waveform model, GUI file pipeline, idle/resume, codecs, queues/timestamps, MID та settings migration.

Фізичне microphone/loopback capture і чутне playback автоматично не запускаються; потрібні Start та дозволи Windows на вашому пристрої. Застосунок запускається з вихідної папки; MSI/EXE installer та ESP32-порт не створювалися. Попередній README збережено у `docs/README-legacy-int8.md`; старі INT8 звіти не описують поточний активний YAMNet.
