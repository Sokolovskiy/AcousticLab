# Stage 3 — ізольований стенд ESP-DL

Результати й межі висновків: [REPORT.uk.md](REPORT.uk.md). Первинні вимірювання:
`runs/<variant>/device-01..03.txt`; компактні результати: `summary.json`.
Вихідний HEAD AcousticLab: `f1b3f28b99b806534b82b2146c9478970be3fa44`;
початкова гілка `main`, сторонніх незакомічених змін не було.

Стенд використовує власний **ненавчений нейтральний CNN**, синтетичні дані,
три формати ESP-DL та два TFLite. Це не акустичний класифікатор і не
дослідження якості розпізнавання категорій. Extended та попередні Stage
незмінні; Final Holdout, мікрофон і навчання не використовуються.

## Середовище та відновлення

Актуальні на 14.12.2026 джерела зафіксовані в `source-manifest.json`:

- ESP-DL 3.3.17, Git `e7eba2388d892a71d99c2c9baf3d8e5dbac0cf1a`;
- ESP-PPQ 1.3.16, Git `8af54796548b9b43c0b55420499ad9a300b1bc8c`;
- ESP-IDF 6.1, Git `fff9895c82d744c7237be8847347bdd1b07c6643`;
- esp-tflite-micro 1.4.4, esp-nn 1.6.0 — наявні managed components
  `research/esp32s3_benchmark_20261212/firmware/managed_components/`;
- dl_fft 0.8.0, esp_new_jpeg 1.0.2 — `firmware/dependencies.lock`;
- Python 3.11.9: PyTorch 2.5.1 CPU, TensorFlow 2.15.1, NumPy 1.26.4;
  toolchain Python 3.14.6 — окреме ESP-IDF середовище.

Відновити відповідні Git checkout у `deps/esp-dl` і `deps/esp-ppq`.
У `.venv` кореня потрібні залежності `desktop-pip-lock.txt`.
ESP-PPQ встановлюється **в окремий локальний venv** `deps/python`; під час
досліду він читав PyTorch та NumPy із `.venv` через локальний
`deps/python/Lib/site-packages/acousticlab.pth`. Це не змінює `.venv`.
Стан обох середовищ збережено в `desktop-pip-lock.txt` та
`esp-ppq-pip-lock.txt`. Другий файл — знімок доступних пакетів, а не
команда встановлення TensorFlow разом із новішим `ml_dtypes`:
TensorFlow запускався виключно з першого середовища.

Для чистого окремого середовища ESP-PPQ установити CPU PyTorch 2.5.1,
NumPy 1.26.4, protobuf 4.25.9 та локальний pinned checkout ESP-PPQ;
точні версії його інших залежностей наведено у знімку пакетів.
Файл `esp-ppq-pip-lock.txt` містить локальний шлях до checkout, відповідний
Git SHA в `source-manifest.json` є обов'язковою частиною фіксації.

## Підготовка та збірка

Команди нижче виконуються з кореня репозиторію. `prepare.py` відмовляється
перезаписувати готові каталоги variants. Для нового досліду треба створити
нову копію стенда, щоб зберегти завершені результати.

```powershell
.venv/Scripts/python.exe research/esp32s3_stage3_20261214/prepare.py tflm
research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe research/esp32s3_stage3_20261214/prepare.py espdl
. C:/Espressif/tools/Microsoft.v6.1.PowerShell_profile.ps1
& ./research/esp32s3_stage3_20261214/build.ps1 espdl-w8a8
```

Інші variants: `espdl-w8a16`, `espdl-w16a16`, `tflm-w8a8`, `tflm-w8a16`.
Всі збірки послідовно використовують один активний build-каталог
`runs/espdl-w8a8/build`, але кожний завершений ELF/BIN/MAP, sdkconfig,
dependency lock, size.json і build-summary копіюються у власний run.
Паралельні збірки цього стенда заборонені через спільний build-каталог.
Обидва компоненти доступні CMake; у програмі обирається лише один runtime.
Compile-time stripping ESP-DL вимкнено; розмір прошивки не є мінімально
можливим розміром runtime.

## Апаратний протокол

Перед першим записом повністю прочитати 16 MiB Flash у
`pre-stage3-flash.bin`, зберегти його SHA-256 та перевірити журнал читання.
Потрібна фізична ESP32-S3 N16R8; у цьому досліді це COM42, rev. 0.2.
Після наявності резервного образу та завершеної збірки:

```powershell
& ./research/esp32s3_stage3_20261214/run.ps1 espdl-w8a8 -Port COM42
```

Скрипт записує тільки збережені бінарники variant і робить три апаратні
скидання; кожна серія містить 8 входів × 20 вимірювань та по 2 warm-up
перед кожним входом. Живлення між скиданнями не вимикається.
Перед **кожним** inference, включно з warm-up, виконуються memcpy та
memcmp із незмінним входом у Flash. Вони, UART-вивід та vTaskDelay(1)
не входять у timed region. ESP-DL — single core, TFLM — один main task;
CPU 240 MHz, Flash/PSRAM 80 MHz, Flash DIO, PSRAM octal.
Перша ініціалізація моделі вимірюється окремо від inference.

Завершивши дослід, відновити **точний попередній** повний образ Flash
через esptool write-flash за адресою 0; перевірити Flash повторним читанням
і порівнянням SHA-256. Фактичний стан цього досліду — `final-device-state.json`.

## Аналіз і перевірки

```powershell
.venv/Scripts/python.exe research/esp32s3_stage3_20261214/freeze.py
.venv/Scripts/python.exe research/esp32s3_stage3_20261214/analyze.py
python research/esp32s3_stage3_20261214/verify.py --elf-only
.venv/Scripts/python.exe research/esp32s3_stage3_20261214/verify.py --graphs-only
.venv/Scripts/python.exe research/esp32s3_stage3_20261214/normalize.py
.venv/Scripts/python.exe research/esp32s3_stage3_20261214/freeze.py
.venv/Scripts/python.exe -m unittest discover -s research/esp32s3_stage3_20261214 -p test_analyze.py -v
.venv/Scripts/python.exe -m pytest -q
git diff --check
```

`freeze.py` зберігає вихідні UART-байти як `*.uart.raw` та створює
LF-копії без кінцевих пробілів. Тотожність усіх BENCH JSON подій перевіряється;
обидва SHA-256 зберігаються в `transcript-provenance.json`. Правила whitespace
Git не послаблюються. В `source-review` збережені офіційні вихідні файли та
документація з нормалізацією whitespace; manifest містить окремі хеші оригіналів
і копій. Перевірка ELF порівнює реальні вбудовані модель та входи з desktop
reference; перевіряє 16-byte alignment і відсутність FP32 тензорів у графах.
`normalize.py` також зберігає первинні IDF sdkconfig/locks як
`*.original.raw`, нормалізує текстові копії для Git та фіксує provenance
в `metadata-normalization.json`. Вміст конфігураційних значень не змінюється.
Після staging та успішного whitespace check `finalize.py` перевіряє hashes,
стан плати та створює підсумкові `validation.json` і `evidence-manifest.json`.

Критичні локальні артефакти: `excluded-artifacts.json`, їх SHA-256,
призначення та умови відновлення. Незалежної резервної копії не підтверджено.
Повторний експорт/збірка з pinned залежностями може відтворити експеримент;
тотожність байтів приймається лише після перевірки SHA-256. Унікальний
попередній образ Flash не можна відновити із вихідного коду.

## Походження й ліцензії

Нейтральні ваги та входи згенеровані `prepare.py`; зовнішні pretrained
моделі, аудіо та датасети відсутні. Розмір нового графа перевірено: 196
параметрів, моделі мають лише кілобайти. Бінарні моделі та прошивки
залишаються поза звичайним Git, код, звіт, UART-події, метрики, manifests,
lock-файли й attribution — у Git. ESP-DL — MIT, ESP-PPQ — Apache-2.0;
повні notices збережено в `source-review/<project>/LICENSE`.
Ліцензії TFLM, ESP-NN та їх залежностей зберігаються в pinned компонентах
попереднього стенда; додаткові notices — `third-party-licenses/`.
