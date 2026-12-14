# Stage 1 — ESP32-S3 N16R8, YAMNet Extended INT16×8

Дата: 14 грудня 2026 року, Europe/Kyiv. Початковий HEAD:
`14a8c8543d5b095b2679320e7b0f8a3ad0bac996`. Початкове робоче дерево чисте.

**Фізичне виконання моделі підтверджено. Для поточного застосунку з hop 0,5 с
ця реалізація непридатна до роботи в реальному часі:** середній Invoke
43.540 с, тобто 87.1 інтервалів hop.
Це співвідношення розраховане з фактичного часу, а не окреме вимірювання.
Висновок стосується зафіксованих моделі, реалізацій операторів і memory placement.
Успішні AllocateTensors/Invoke та місткість пам'яті підтверджено.
Числову еквівалентність потрібно оцінювати окремо за наведеними нижче
фактичними розбіжностями; якість загального розпізнавання цим ресурсним
smoke benchmark не підтверджена.

## Платформа та залежності

Фізична ESP32-S3 QFN56 rev. 0.2, embedded PSRAM 8 МБ AP_3v3, Flash 16 МБ;
Flash ID manufacturer 0x68, device 0x4018. Підключення USB–UART CH343,
COM42, консоль 115200 baud; прошивання 921600 baud. Початковий Win32_SerialPort
показував тільки Bluetooth-порти; повторний PnP inventory та esptool виявили плату.
Ідентифікація Flash: [flash-id.txt](run-01/flash-id.txt), USB inventory:
[usb-inventory.json](run-01/usb-inventory.json).

CPU 240 МГц; Flash DIO 80 МГц; octal PSRAM 80 МГц із boot memory test.
ESP-IDF 6.1.0 commit `fff9895c82d744c7237be8847347bdd1b07c6643`;
Xtensa GCC 15.2.0 `esp-15.2.0_20251204`; CMake 4.0.3; build Python 3.14.6;
esp-tflite-micro 1.4.4; esp-nn 1.6.0. SDK не має змінених tracked-файлів,
лише generated untracked `tools/requirements/requirements.merged.txt`.
Desktop: Python 3.11.9, TensorFlow 2.15.1, NumPy 1.26.4;
TFLite builtin без default delegates, один CPU-потік.
Повні pip snapshots та component hashes збережено в `run-03/*lock*`.
Task watchdog увімкнений із panic, timeout 60 с, підписані benchmark-task
та idle tasks; його reset і `vTaskDelay(1)` відбуваються між завершеними Invoke.

## Аудит моделі та повторне використання

Використано наявний ESP-IDF-проєкт, resolver, embedding через assembler incbin,
memory telemetry, ELF verifier і числовий колектор. Додано окремий Stage 1
прапорець, sdkconfig і параметризовану кількість повторів без дублювання компонентів.
Попереднє дослідження 2026-12-12 стосувалося 521 класу та не мало апаратних
вимірювань; його результати не переносилися на Extended.

Модель: `research/extended_formats_20261212/runs/extended-04/Extended-INT16x8.tflite`; версія `Formats 2026-12-12 / extended-04`;
SHA-256 `07e9925e43217215a64ef629431ad0e87b5ae86a834b4d2251b77b8ffc442c80`; 4183152 байти.
Хеш збігається з `models/registry.json`, export manifest та payload у фінальному ELF.
Архітектуру, ваги, квантування й класифікаційні пороги не змінювали.
Карта зберігає всі 522 індекси, MID, назви та порядок, включно з `521: Drone`;
SHA-256 `0ab739025688d9f1dea8a78c7168dcfb6533a43a63e158be721eb30e14c3d287`.

| Тензор | Форма | Тип | Байти | Scale | Zero point |
| --- | --- | --- | ---: | ---: | ---: |
| Вхід | [1,96,64] | INT16 | 12288 | 0.00021081439626868814 | 0 |
| Вихід | [1,522] | INT16 | 1044 | 3.0517578125e-05 | 0 |

На платі перевірено типи, rank/dims, byte counts, scale та zero point;
інакше прошивка завершує benchmark як помилковий. Сирі виходи збережено повністю.

| Оператор | Версія | Кількість | Типи входів → виходів |
| --- | ---: | ---: | --- |
| SHAPE | 1 | 1 | INT16 → INT32 |
| STRIDED_SLICE | 2 | 1 | INT32, INT32, INT32, INT32 → INT32 |
| PACK | 2 | 1 | INT32, INT32, INT32, INT32 → INT32 |
| RESHAPE | 1 | 1 | INT16, INT32 → INT16 |
| CONV_2D | 3 | 14 | INT16, INT8, INT64 → INT16 |
| DEPTHWISE_CONV_2D | 3 | 13 | INT16, INT8, INT64 → INT16 |
| MEAN | 2 | 1 | INT16, INT32 → INT16 |
| FULLY_CONNECTED | 4 | 1 | INT16, INT8, INT64 → INT16 |
| LOGISTIC | 2 | 1 | INT16 → INT16 |

Усі ці оператори зареєстровані наявним resolver і фактично виконані на платі.
INT16×8 Conv2D, DepthwiseConv2D, FullyConnected з INT64 bias проходять
reference integer paths; Logistic INT16 також reference; Mean INT16 використовує
common helper. ESP-NN s8 fast paths призначені для INT8 і до цих INT16 входів
не застосовуються. SHAPE/STRIDED_SLICE/PACK/RESHAPE — стандартні micro kernels.
Докази dispatch, рядки та SHA локальних джерел: [operator-audit.json](operator-audit.json).
Per-operator апаратний профайлер не встановлювався; частки часу окремих вузлів невідомі.

## Компіляція та Flash

Фінальний `run-03`: build exit 0, ELF payload verification PASS,
esptool write verification PASS. App BIN: 4561248 байти;
SHA-256 `040997e3819d849c63d224bf09f126a72c620d615b48bc14e01eb61e38b51f22`. Bootloader 21120
байт, partition table 3072 байти.
Factory partition 0x10000…0xffffff, місткість 0xff0000 байт. Модель й входи
відображаються з Flash; FP32-модель на плату не переносили.

Статичні memory regions за MAP/esp-idf-size, окремо від heap:

| Region | Використано, байт |
| --- | ---: |
| DIRAM | 47670 |
| IRAM | 16384 |

## Апаратні вимірювання

Джерела: [сирий журнал](run-03/device.txt), [машиночитані результати](run-03/device-results.json).
Один reset, шість різних входів, один warm-up на кожен, потім три timed Invoke:
18 вимірюваних плюс 6 прогрівальних виконань. Init: 110.702 мс
від app_main до отримання тензорів, включно зі службовим baseline printf;
ранній boot і PSRAM memory test не включені. Це не чистий час AllocateTensors.
Inference timer охоплює тільки Invoke; memcpy, frontend, serial та затримки
між викликами виключені. P95 — NumPy percentile з лінійною інтерполяцією;
описує лише цю невелику серію.

| Статистика inference | Секунди |
| --- | ---: |
| Мінімум | 43.539469 |
| Середнє | 43.539977 |
| Медіана | 43.540112 |
| P95 | 43.540197 |
| Максимум | 43.540204 |

Tensor arena у PSRAM: резерв 6291456 байт,
TFLM `arena_used_bytes()` 388044 байт.
Мінімально працездатний резерв не шукався; невикористана частина зарезервованої
arena залишається недоступною загальному heap.

| Heap | Total | Free baseline | Free allocated | Free complete | Minimum free | Largest block complete | Peak used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Внутрішня SRAM heap | 447243 | 384371 | 384371 | 384371 | 384371 | 286720 | 62872 |
| PSRAM heap | 8388608 | 8386280 | 2094820 | 2094820 | 2094820 | 2064384 | 6293788 |

Усі значення — байти. Peak used = total − minimum free. Незалежні піки SRAM
та PSRAM не означають одночасний сумарний пік; статичні секції не входять до
heap-таблиці. Monitor працює від app_main, ранній boot не охоплено.
Найменший stack watermark: 13784 байт.
Largest blocks та всі проміжні free/minimum значення збережено в сирому журналі.
Heap drift між першим і останнім завершеним входом:
SRAM 0 байт,
PSRAM 0 байт.
Це короткочасне спостереження, не доказ відсутності довготривалих витоків.
Помилок Invoke/ініціалізації та watchdog reset у фінальній серії не виявлено;
reset reason 1 (POWERON після EN reset), один boot у capture,
додаткове спостереження 5 с після complete. Watchdog fault injection не проводився.

## Числова відповідність і загальні звуки

Шість існуючих нейтральних записів ESC-50: стукіт, клавіатура, пилосос,
наливання води, кашель, краплі води. Використано перше вікно 0,975 с та
незмінний desktop frontend із resampling 16 кГц, patch 96×64 та internal hop 48.
Аудіофронтенду, мікрофона, I²S, Wi-Fi і змін desktop-застосунку немає.
Входи PC/device однакові побайтово, SHA-256
`9ddbfdca13667e56148cd28adfc2a30b4b4928da1108b36cf96a428f23cba7e4`; перевірені в ELF.
Final Holdout нового корпусу не відкривався і не використовувався.
ESC-50 має CC BY-NC 3.0; джерела, attribution та WAV SHA — у prepared manifest.

Порівняння всіх 6 × 522 сирих виходів ESP32 із desktop INT16×8:
bit exact **False**, max LSB 29951.0,
max absolute error 0.914031982422, mean absolute error 0.0077817583145,
RMSE 0.0408512100753, top-1 agreement 0.333333.
Production numerical tolerance не задавався й не підбирався.
Числова еквівалентність не підтверджена: спостерігаються розбіжності сирих виходів та/або ranking. Це невирішена проблема відповідності PC/device; прийнятність похибки зміною порогів не встановлювалася.
Перевірки SHA джерела, ELF payload та esptool flash verification пройшли;
контракт форми/типу/квантування на платі збігається. Це звужує проблему,
але не встановлює причину: runtime, окремі оператори та робота з пам'яттю
потребують подальшої локалізації; доведеного дефекту конкретного kernel немає.
Незалежно повторено 24 desktop Invoke із заморожених inputs.bin та ще
24 через TFLite BUILTIN_REF: обидва режими побайтово відтворюють збережені
desktop-виходи. Результати: [desktop-revalidation.json](desktop-revalidation.json),
[desktop-reference-revalidation.json](desktop-reference-revalidation.json).
Отже, кількість повторів на ПК і вибір builtin/reference desktop kernels
не пояснюють спостережувані розбіжності.
Підміна runtime-залежностей або виправлення зовнішніх kernels у цьому етапі
не виконувалися. Для локалізації потрібне окреме порівняння проміжних активацій.

Фактичний top-1 ESP32 (діагностика без порогів):

| Вхід | Індекс | Категорія моделі | Score |
| --- | ---: | --- | ---: |
| door_wood_knock | 521 | Drone | 0.331146 |
| keyboard_typing | 521 | Drone | 0.285767 |
| vacuum_cleaner | 521 | Drone | 0.244354 |
| pouring_water | 521 | Drone | 0.326477 |
| coughing | 521 | Drone | 0.285767 |
| water_drops | 498 | Sound effect | 0.321808 |

Extended FP32 використано лише на ПК як числовий еталон на тих самих float mel
patches: max abs 0.069773018, mean abs 0.000419486,
top-1 agreement із desktop INT16×8 1.000000.
Це порівняння форматів, а не перевірка правильності назв класів.
Наприклад, desktop top-1 Drone для клавіатури/пилососа та Animal для кашлю демонструє,
що числова відповідність не доводить коректну загальну класифікацію.
Пороги та модель для виправлення цих випадків не змінювалися.

## Помилки, обмеження та відтворення

Початкова збірка `run-01` була відхилена compiler format checks через `%d`
для `int32_t`; виправлено явними приведеннями до int без обходу перевірок.
Основну консоль перемкнуто на фактично підключений USB–UART CH343.
Збір журналу `run-02` із 10 timed Invoke на вхід зупинено після двох вимірювань
43,539475 та 43,539660 с; це неповний діагностичний capture, не успішна серія.
Через тривалість inference фінальний протокол заздалегідь скорочено до
трьох повторів на вхід; його дані не змішувалися з run-02.
Початкові невдалі підготовки збережено локально як scratch; валідні manifests
prepared-04/05 фіксують відповідні протоколи.

Підтверджено виконання з пам'яттю цієї плати, але поточний час набагато
перевищує 0,975 с window і 0,5 с hop. Придатність до безперервної загальної
класифікації в конфігурації застосунку **не підтверджена; за latency — непридатна**.
Можливе лише повільне виконання готових тензорів у зафіксованій конфігурації.
Не досліджувалися мінімальна arena, інші placements, оптимізації операторів,
довготривалі витоки, температурна стабільність, енергоспоживання чи аудіотракт.

Відтворення: [README.uk.md](README.uk.md). Незмінні моделі, конфігурації,
код, версії та SHA: [evidence-manifest.json](evidence-manifest.json).
Перед прошиванням прочитано всі 16 МБ початкової Flash до
`run-01/preexisting-flash.bin`; SHA-256
`bfb9e51e2c50c9753ebb1aa92ad88e136f2421c69d62af45584b9766d09b8419`.
Фінальну benchmark-прошивку залишено на платі. Моделі, WAV, tensor arrays,
BIN/ELF/MAP і backup не включені до звичайного Git; шляхи, SHA, призначення
та відновлення наведені в evidence manifest. Незалежна зовнішня резервна
копія цих виключених артефактів не підтверджена.

Автоматичні перевірки: 7 Stage 1 collector tests і 6 попередніх collector tests
PASS; Python syntax checks PASS; ESP-IDF build PASS; ELF payload integrity PASS;
physical flash verify PASS; повний physical capture PASS;
PC/device comparison виконано, його числові результати наведені вище без
автоматичного прийняття розбіжностей як допустимих.
Фінальні Git-перевірки та список змінених файлів: [validation.json](validation.json),
[CHANGED_FILES.txt](CHANGED_FILES.txt). Push не виконувався.
