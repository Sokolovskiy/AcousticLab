# Stage 4 — повнорозмірна стандартна YAMNet / ESP-DL

Результати, вимірювання та межі висновків: [REPORT.uk.md](REPORT.uk.md).
Цей каталог є окремим експериментом зі стандартною публічною 521-класною
YAMNet; production Extended із 522 категоріями та Stage 1–3 не змінюються.
Початковий HEAD і фінальний Stage 3: `b54711cdc373bf93c7ad272af0709563fb411633`.
Початкова гілка `main`, робоче дерево було чистим. Push не виконується.

## Відтворення

Для повторення створити **новий research-каталог**, скопіювати лише код,
firmware, defaults та README. Скрипти відмовляються перезаписувати завершені
результати. Не запускати preparation/build/capture поверх цього досліду.

Джерела ESP-DL, ESP-PPQ та ESP-IDF зафіксовані Git SHA в
`source-manifest.json`. Використано незмінні checkout Stage 3; CMake читає
ESP-DL звідти. Середовище TensorFlow — коренева `.venv`; ESP-PPQ — окреме
`research/esp32s3_stage3_20261214/deps/python`. Обидва Python 3.11;
ESP-IDF має окремий Python 3.14. Точні знімки пакетів — три `*-pip-lock.txt`.
Не встановлювати ESP-PPQ поверх робочого TensorFlow-середовища.

```powershell
.venv/Scripts/python.exe -X utf8 research/esp32s3_stage4_20261215/prepare_fp32.py
research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe -X utf8 research/esp32s3_stage4_20261215/quantize.py w8a8
research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe -X utf8 research/esp32s3_stage4_20261215/quantize.py w8a16
research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe -X utf8 research/esp32s3_stage4_20261215/quantize.py w16a16
research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe -X utf8 research/esp32s3_stage4_20261215/verify_fp32_onnx.py
research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe -X utf8 research/esp32s3_stage4_20261215/audit_binary.py
research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe -X utf8 research/esp32s3_stage4_20261215/audit_clipping.py
. C:/Espressif/tools/Microsoft.v6.1.PowerShell_profile.ps1
./research/esp32s3_stage4_20261215/build.ps1 espdl-w8a8
```

`prepare_fp32.py` потребує незмінних локальних оригінальних аудіо з
`research/non_music_expansion_20261213/development-manifest.json` та
`models/yamnet-reference.h5`; SHA-256 перевіряється перед використанням.
Усі джерела, ліцензії, attribution та вибрані записи є в `data-manifest.json`.
Final Holdout не читається. Групування враховує source/uploader, speaker,
book/chapter через union усіх group keys. Калібрування й evaluation
мають різні групи та SHA-256 аудіо. Це дослідницький поділ Development,
а не фінальне незалежне оцінювання якості.

Перевірка FP32 Keras/PyTorch виконується перед кожним PTQ; окремий ONNX
audit перевіряє той самий незмінний FP32-граф на всіх 336 патчах.
BatchNorm зливається з Conv штатним ONNX export, ReLU — штатним ESP-PPQ.
Backbone, ваги до PTQ, sigmoid і всі 521 scores збережені. Frontend та
допоміжний embedding-вихід waveform API не виконуються на MCU.

`export_config=False` вимикає затратний текстовий дамп мільйонів ваг;
компактні конфігурації шарів — `audit-*.json`, фактичні serialized metadata —
`binary-audit-*.json` і `export-descriptions/*.info`. Жодних змін upstream
exporter/runtime немає. Початкові спроби й журнали збережені окремо;
їхні артефакти не використовуються для апаратного benchmark.

## Плата

Перед будь-яким записом зберегти повний попередній Flash:

```powershell
python -m esptool --chip esp32s3 --port COM42 --baud 921600 read-flash 0 0x1000000 research/esp32s3_stage4_20261215/pre-stage4-flash.bin
./research/esp32s3_stage4_20261215/run.ps1 espdl-w8a8 -Port COM42
```

Повторити build/run для двох інших форматів. Збірки використовують один
активний build-каталог, тому **не запускати build паралельно**. Кожна
завершена збірка зберігається у власний `runs/<variant>` перед наступною.
Run використовує збережені BIN, а не активний build. На формат — три
апаратні reset/boot без вимикання живлення, 8 входів × 5 timed inference,
по одному warm-up на вхід і один додатковий профільний прохід на boot.
Перед кожним проходом вхід відновлюється memcpy та перевіряється memcmp.
Timed region — тільки `model.run()`. UART, refill, перевірка та delay
не включені. Профільний прохід відокремлений від розподілу latency.

Після завершення відновити `pre-stage4-flash.bin` за адресою 0, перевірити
Flash командою verify-flash і повторним читанням усіх 16 MiB та SHA-256.
Фактичний фінальний стан — `final-device-state.json`.
Для штатного відновлення після завершення всіх серій передбачено
`restore.ps1 -Port COM42` в активованому ESP-IDF середовищі.

## Перевірки

```powershell
C:/Espressif/tools/python/v6.1/venv/Scripts/python.exe research/esp32s3_stage4_20261215/verify_elf.py
.venv/Scripts/python.exe research/esp32s3_stage4_20261215/analyze.py
.venv/Scripts/python.exe research/esp32s3_stage4_20261215/verify.py
.venv/Scripts/python.exe -m unittest discover -s research/esp32s3_stage4_20261215 -p test_benchmark.py -v
.venv/Scripts/python.exe -m pytest -q
research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe research/esp32s3_stage4_20261215/freeze.py
git diff --check
```

Integrity перевіряє тотожність вбудованих ELF-моделей/входів, розрядності,
power-of-two scales, нульові zero points, кількість шарів і всі виходи.
Числова розбіжність desktop/device залишається результатом дослідження:
її величина та `desktop_device_bit_exact` збережені без допуску, що приховує
помилку. Успішні тести аналізатора не означають числову придатність моделі.

`freeze.py` запускати останнім після звіту та всіх перевірок. Первинні UART
зберігаються локально як `*.txt.raw`, нормалізовані копії не змінюють BENCH
JSON. `evidence-manifest.json` містить хеші збережених компактних доказів;
`excluded-artifacts.json` — шляхи, розміри, SHA-256, призначення, відновлення
та статус backup великих файлів. Незалежного backup не підтверджено.
Моделі, аудіо, BIN/ELF/MAP та великі масиви у звичайний Git не додаються.

## Ліцензії

YAMNet і TensorFlow Models — Apache-2.0; ESP-PPQ — Apache-2.0;
ESP-DL — MIT. Копії notices — `third-party-licenses/`. Для аудіо збережено
індивідуальні ліцензії/attribution/URLs з існуючого корпусу; оригінали
не змінені та повторно не розповсюджуються в цьому каталозі.
