# Stage 10 — YAMNet Input Amplitude Sensitivity

Результати: [звіт](REPORT.uk.md), [JSON](metrics.json), [CSV](metrics.csv),
[окремі категорії](per-category.csv), [аудіорівні кліпів](audio.csv).
Це експеримент зі стандартною публічною **521-класною** YAMNet.

Дані, розбиття, human labels, атрибуція та ліцензії — незмінні
[Stage 7](../esp32s3_stage7_20261215/README.uk.md),
[джерела й умови](../esp32s3_stage7_20261215/SOURCES.uk.md).
Нових завантажень, навчання, калібрування або підбору порогів немає.
Final Holdout не використовується. ESP32 та Extended 522 не змінюються.

Фіксовані PCM gains: ×0,1 / ×0,5 / ×1 / ×2. Вся вибірка для перших трьох;
×2 — лише для всіх кліпів із peak <0,5 після canonical resampling.
Це погоджений користувачем headroom-піднабір з власним baseline й усіма
чотирма рівнями. Жодного clipping, AGC, limiter або denoising.

## Відтворення

Команди виконувати з кореня репозиторію. **Не запускати генерацію повторно
в завершеному каталозі.** Для нового запуску скопіювати тільки Python-код,
README, `.gitignore` та `.gitattributes` до нового каталогу того самого рівня
в `research/`; замінити шлях `NEW` нижче. Старі результати не перезаписувати.
Для історично точного відтворення використати окремий checkout початкового
HEAD з `run-context.json` та цей код як новий untracked research-каталог.

Потрібні точні локальні inputs Stage 4–7 та `models/yamnet-reference.h5`.
Їхні шляхи, розміри та SHA-256 записані в `manifest.json/upstream`;
умови відновлення — у manifests і README відповідних Stage 4–7.
Не встановлювати пакети в наявні середовища. Збережені повні `pip freeze`
для обох runtime: `fp32-pip-lock.txt` та `reference-pip-lock.txt`.

```powershell
.venv/Scripts/python.exe NEW/capture_context.py
.venv/Scripts/python.exe research/esp32s3_stage7_20261215/verify.py
.venv/Scripts/python.exe NEW/experiment.py prepare
.venv/Scripts/python.exe NEW/run_inference.py
.venv/Scripts/python.exe NEW/summarize.py
.venv/Scripts/python.exe NEW/validate.py
.venv/Scripts/python.exe NEW/normalize.py
.venv/Scripts/python.exe NEW/seal.py
.venv/Scripts/python.exe NEW/seal.py --verify
git diff --check
```

`run_inference.py` запускає шість ізольованих CPU-процесів у frozen ESP-PPQ
середовищі Stage 3: по три contiguous shards на формат, один Torch thread.
Кожне вікно виконується окремо тим самим executor Stage 6, без batching
або зміни арифметики. Злиття перевіряє межі, shape і hashes shards.
`verify_reference.py` послідовно повторює 48 probes на межах shards та
архівних baseline-вікнах; integer outputs мають збігатися побітово.

FP32 frontend і model викликаються через `tf.function`, як у Stage 7.
Baseline повторно перевіряється на **кожному** вікні проти збережених mel
та FP32 scores з допуском 1e-5. У підсумкових baseline метриках усіх
форматів використано точні архівні Stage 7 outputs. Поріг незмінний 0,5;
window 0,975 с, hop 0,5 с, resampling 16 kHz, mel 96×64,
internal patch hop 48 mel frames. Clip scores — середнє по вікнах.

Precision/Recall/F1 та mAP використовують human labels шести класів;
решта виходів Unknown. Stability порівнює **той самий формат** із власним
незміненим PCM по всіх 521 виходах. Top-5 — intersection/5, не exact-set match.
У `per-category.csv` stability/audio належать позитивним кліпам категорії,
а classification використовує також усі її відомі негативи. AP одного
класу дорівнює його одноелементному mAP.

Bootstrap успадковує 2000 paired uploader draws і seed 20261215 зі Stage 7.
Стовпці `ci95` у JSON містять межі та число defined repeats; компактні CSV
містять point estimates. Повні per-file рівні збережено в `inputs.json`
і `audio.csv`. `clipping_fraction` — частка abs(PCM) ≥1, а не доказ
попереднього analog clipping; saturating clip не виконується.

## Перевірки та артефакти

Команди й фактичні exit codes — `checks.json`, логи — `validation/`,
підсумок — [VALIDATION.uk.md](VALIDATION.uk.md).
Включено repository pytest без обходу перевірок, регресії Stage 1–9.2,
тести Stage 10, probes reference, попередні manifests і перевірку
незмінності всіх попередніх tracked файлів відносно початкового HEAD.
Завершений каталог перевіряється `seal.py --verify` без inference.

`manifest.json` фіксує всі Git-артефакти (крім самого manifest),
критичні виключені масиви/сирі логи та залежності за SHA-256 і розміром.
`normalize.py` приводить текст до LF та прибирає кінцеві пробіли для Git; точні байти змінених текстів
зберігаються локально як `.raw`, операції та hashes — у `normalization.json`.
Mel і всі 521 outputs для кожного вікна лишаються локально в `prepared/`,
включно з shards; великі масиви не додаються у звичайний Git.
`spectrogram-candidates.json` — невикористаний проміжний cache;
опубліковані paired приклади визначаються `spectrogram-examples.json`.
**Незалежна зовнішня резервна копія не підтверджена.** Умови відновлення
та статус backup збережено окремо для кожного виключеного артефакту.

Графіки F1/mAP/Top-1 збережено в PNG та SVG; log-mel — PNG зі спільною
колірною шкалою для всіх gains одного прикладу. Це похідні ілюстрації,
а не нові вимірювання фізичної відстані чи hardware performance.
