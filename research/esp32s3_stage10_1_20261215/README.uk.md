# Stage 10.1 — Gain & Limiter Impact on YAMNet

[Звіт](REPORT.uk.md), [метрики CSV](metrics.csv), [метрики JSON](metrics.json),
[результати кожного вікна](per-window.json), [вхідні SHA-256 та рівні](inputs.json).

Один реальний запис мови INMP441, чотири його похідні зі Stage 9.1,
стандартна 521-класна YAMNet FP32/W8A16/W16A16. 19 спільних вікон на файл,
228 фактичних виконань класифікатора. Оригінальна canonical class map
зафіксована повністю (індекси, MID та назви) в class-map.json.

## Відтворення

Не запускати генерацію повторно у завершеному каталозі. Скопіювати лише
Python-код та README до нового каталогу `research/NEW` того самого рівня.
Потрібні точні WAV Stage 9.1, моделі та залежності Stage 4–10 з manifest.json.
Використовувати незмінні середовища з відповідними `*-pip-lock.txt`;
не встановлювати пакети у поточні середовища. Команди з кореня репозиторію:

```powershell
.venv/Scripts/python.exe research/NEW/capture_context.py
.venv/Scripts/python.exe research/esp32s3_stage10_20261215/seal.py --verify
.venv/Scripts/python.exe research/NEW/experiment.py prepare
research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe research/NEW/experiment.py w8a16
research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe research/NEW/experiment.py w16a16
.venv/Scripts/python.exe research/NEW/summarize.py
.venv/Scripts/python.exe research/NEW/validate.py
.venv/Scripts/python.exe research/NEW/seal.py
.venv/Scripts/python.exe research/NEW/seal.py --verify
git diff --check
```

Для історично точного повтору використати початковий HEAD із run-context.json
та код цього дослідження в новому каталозі. Перший і останній архівні patches
Stage 10 перевіряються при виконанні: FP32 tolerance 1e-5; W8A16/W16A16 —
побітовий збіг integer outputs. Float64 diagnostic dispatch відповідає Stage 10;
frozen scales та quantization configs не змінюються. Вхідний INT16 clipping
обліковується окремо від аудіорівнів у `w8a16.json`/`w16a16.json`.

Автотести перевіряють парні метрики на контрольних прикладах, межі вікон,
нічиї, повноту 521 outputs, перерахунок результатів, рівні PCM, відповідність
mel першого й останнього вікна незміненому PCM кожного WAV та шкалу
спектрограм. Фактичні команди перевірок, exit codes й логи — checks.json
та validation/. Додатково перевіряються repository pytest, тести Stage 9.1
і Stage 10, цілісність Stage 10 та незмінність попередніх tracked файлів.

## Артефакти й умови використання

Код, звіт, графіки, компактні метрики, environment locks і manifest — у Git.
`prepared/*.npy` містять усі scores, mel patches та спектрограми, виключені
з Git загальними правилами репозиторію. Шлях, розмір, SHA-256, призначення,
відновлення та backup status кожного масиву й upstream dependency — у manifest.
Перевірка завершених результатів: `seal.py --verify` без inference.
Незалежна зовнішня резервна копія критичних локальних артефактів не підтверджена.

WAV не копіюються й не публікуються; походження та транспортні метадані —
Stage 9.1 `results/speech-10s/source.json`, алгоритм — `ALGORITHM.uk.md`.
Додатковий дозвіл на розповсюдження запису цим дослідженням не встановлюється.
Публічний YAMNet/frontend — TensorFlow Authors, Apache-2.0:
[`vendor/yamnet/LICENSE`](../../vendor/yamnet/LICENSE), походження ваг та hashes —
[`Stage 4 fp32-source.json`](../esp32s3_stage4_20261215/fp32-source.json).
Reference ESP-PPQ та його source review успадковані зі Stage 5/6, hashes
перевіряються перед запуском. Нових завантажень, калібрування, навчання,
змін firmware, Extended 522 або використання Final Holdout немає.
