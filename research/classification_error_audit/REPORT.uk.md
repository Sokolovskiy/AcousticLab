# Діагностика джерел помилок класифікації YAMNet

Дата: 12 грудня 2026 року. Початковий HEAD: `50dad4568e34cba27c524cb9030d7f9e1fa9e073`, тег `v0.1.0-research-baseline`. Початкове робоче дерево чисте. Дослідження діагностичне: код застосунку, моделі, карти категорій, пороги, window/hop та попередні дослідження не змінено.

Основний результат: частина розбіжностей із розміткою вже присутня в Original FP32; PTQ INT8 додає суттєві відхилення до відображення результатів. На перевіреному ідентичному PCM додаткового спотворення score фоновим worker або таблицею UI не знайдено. Виявлено окремі прогалини відображення застарілих результатів. Причинний зв'язок цих прогалин з історичними контрприкладами не встановлено.

## Метод і межі доказів

Повторний великий benchmark не проводився. Повторно використано [остаточне незалежне дослідження](../independent_extended_20261212/REPORT.final.uk.md), його `plan.json`, native integer outputs, mel, часові score та списки підтверджених/неоднозначних помилок; також звіти [форматів квантування](../quantization_formats_20261212/REPORT.uk.md), [Extended](../extended_formats_20261212/REPORT.uk.md), [QAT](../qat_household_20261212/REPORT.uk.md) і попередні журнали сесій. Джерела з SHA-256: [evidence-manifest.json](run-05/evidence-manifest.json), [historical-journals.json](historical-journals.json).

Нові вимірювання обмежено діагностикою десяти першоджерел: дев'ять FSD50K та один ESC-50. Правило вибору: перший збережений контрприклад із точною позитивною міткою потрібної категорії; за його відсутності — перший позитивний запис плану; за відсутності FSD — інший наявний корпус. Це описовий відбір, не незалежна оцінка частоти помилок. Усього перевірено 188 збережених вікон; для кожного із шести адаптерів на першому вікні кожного джерела виконано прямий та фоновий інференс — 60 пар. Історичні покліпові score усереднено по вікнах лише для порівняння з попередньою оцінкою; такі середні не видаються за один результат Live.

Окремо класифіковано всі **90 збережених контрприкладів шести потрібних моделей**, по 15 на модель: [attribution.json](error-analysis-01/attribution.json), [зведення](error-analysis-01/summary.json). Позначки причин можуть перекриватися. Ці списки навмисно містять важкі випадки, тому їхні частки не є показниками якості всього корпусу. Непозитивний top-1 за прямими мітками не завжди є фактично неправильним звуком: враховано словник розмітки, ієрархію та допустимі супутні звуки.

## Фактичний pipeline

```mermaid
flowchart TD
 A[Microphone: sounddevice float32 mono] --> D[AudioBlock: native rate, position, epoch]
 B[WASAPI loopback: paFloat32 bytes → frames × channels] --> D
 C[File: soundfile float32 frames × channels] --> D
 D --> E[Engine input LatestQueue 64; oldest block may be dropped]
 E --> F[WindowBuffer: arithmetic channel mean; gap/epoch reset]
 F --> G[0.975 s context, 0.5 s hop at source rate]
 G --> H[Immutable AudioWindow → bounded worker queue]
 H --> I[Per-window scipy resample_poly → 16 kHz mono]
 I --> J[Zero padding; 400-sample periodic Hann; hop 160; FFT 512]
 J --> K[Magnitude → 64 Mel bands 125–7500 Hz → log with offset 0.001]
 K --> L[96 × 64 patches; internal patch hop 48 frames]
 L --> M[FP32 input or round/clip integer quantization]
 M --> N[Keras Original or TFLite Extended → independent sigmoid]
 N --> O[Integer output dequantization → mean over patches]
 O --> P[Prediction: complete 521/522 score vector]
 P --> Q[Session and capture-epoch checks]
 Q --> R[Per-class thresholds → stable descending rank → Top-5/10/All]
 R --> S[Score table, rounded numbers and progress bars]
```

Original FP32 використовує офіційний TensorFlow frontend; Extended — NumPy frontend. Обидва починаються з того самого `src.dsp.resample`. Порядок важливий: спочатку формуються вікна на частоті джерела, потім ресемплюється кожне вікно. У попередньому незалежному дослідженні файли спершу приводилися до 48 кГц; це контрольований replay, а не вимірювання фізичного мікрофона.

Реалізація: [audio.py](../../src/audio.py), [engine.py](../../src/engine.py), [DSP](../../src/dsp.py), [NumPy frontend](../../src/models/yamnet.py), [Original FP32](../../src/models/yamnet_fp32.py), [адаптери Extended](../../src/models/yamnet_extended.py), [Prediction](../../src/models/base.py), [UI](../../src/ui/widgets.py), [керування сесіями](../../src/ui/main_window.py).

## Перевірки preprocessing

| Етап | Фактична перевірка та результат | Межа висновку |
|---|---|---|
| Capture | `_deliver` з ідентичними float32 blocks; overflow змінює epoch і discontinuity | Фізичні пристрої, драйвери, Windows enhancements та AGC не вимірювалися |
| PCM decoding | SHA-256 аудіобайтів і декодованого PCM збігаються з попереднім планом; synthetic PCM16 round-trip при 5 частотах: max error ≤ 3.052×10⁻⁵ | Перевірено WAV/soundfile; апаратне захоплення не є PCM16 |
| Channel mixing | `mean(axis=1)` збережено; ідентичні стереоблоки дають ті самі mel, що offline slice | Контрольна протифаза повністю скасовується: властивість усереднення, не доведена причина історичних помилок |
| Resampling | 16/32/44.1/48/96 кГц, по 3 synthetic windows: streaming buffer → frontend та offline slice → frontend точно збігаються | Не порівнювали інший ресемплер чи фізичну частоту пристрою |
| Normalization | Інспекція: float32 PCM без peak/RMS normalization; є amplitude-preserving resampling і channel mean | Низький RMS сам по собі не доводить причину помилки; нормалізацію не змінювали |
| Buffer/window | 188 реальних вікон: PCM slices і збережені NumPy mel збігаються поелементно; gap скидає контекст, queue drop accounting правильний | Неперервність за штучних blocks не гарантує відсутності втрат на перевантаженому пристрої |
| Short file/tail | Music 330035 коротший за контекст; одне історичне padded window відтворене через `WindowBuffer.finish()` | До завершення файлу це не повне Live window; поточний застосунок надсилає tail після EOF |
| Log-Mel | Official vs NumPy на перших 10 вікнах: max abs mel 0.000948906; max abs FP32 score 0.0000223517 | Мала числова відмінність підтверджена; тотожності frontend немає, великих помилок не пояснює в цій вибірці |
| Input tensor | Форми, dtype, class count, per-tensor scales перевірено фактичними адаптерами | Внутрішні activation ranges усіх шарів не трасувалися |
| Input quantization | Незалежна round/clip формула точно збіглася; у першому Music patch PTQ clipping 1/6144, у решті відібраних перших patch — 0 | Це не аудит clipping усіх patches корпусу; внутрішнє saturation не спростоване |

Числові докази: [preprocessing.json](run-05/preprocessing.json), [controlled-pcm.json](run-05/controlled-pcm.json), [counterexamples.json](run-05/counterexamples.json). Поточний `finish()` може випустити додаткове неповне останнє вікно, тоді як попередній benchmark для довгих записів брав тільки повні вікна. Збіг 188 вікон стосується саме їхнього перетину; повні timeline file/benchmark не оголошуються тотожними.

## Інференс, тензори та postprocessing

Вхід усіх Extended `[1,96,64]`, вихід `[1,522]`; Original FP32 — `[N,96,64] → [N,521]`. FP16 тут має FP32 I/O, ваги зберігаються у FP16.

| Extended формат | Input dtype | Input scale / zero point | Output dtype | Output scale / zero point |
|---|---|---|---|---|
| FP32 | float32 | не застосовується | float32 | не застосовується |
| FP16 | float32 | не застосовується | float32 | не застосовується |
| PTQ INT8 | int8 | 0.04186844080686569 / 37 | int8 | 0.00390625 / −128 |
| INT16×8 | int16 | 0.00021081439626868814 / 0 | int16 | 0.000030517578125 / 0 |
| QAT-trained INT8 | int8 | 0.04731453210115433 / 18 | int8 | 0.00390625 / −128 |

Докази: [tensor-contracts.json](run-05/tensor-contracts.json), контрольні SHA-256 моделей у тому самому файлі. На всіх 188 відібраних історичних вікнах integer native outputs деквантуються **точно** у збережені float score. Signed INT8 враховується правильно: `(q − zero_point) × scale`. Помилки масштабу, зміщення або повторного sigmoid у перевіреному шляху не знайдено.

У п'яти TFLite-графах є `LOGISTIC`, немає `SOFTMAX`; офіційна голова використовує sigmoid. Сума score не примушується до одиниці. Перші 521 `ClassLabel` усіх адаптерів точно збігаються з Original; перевіряються індекс, MID і назва. Adapter перевіряє форму, скінченність та діапазон score; агрегація — арифметичне середнє patches, без додаткового усереднення історії Live у панелі.

Фоновий `InferenceWorker` проти прямого `adapter.predict`: **60/60 точних збігів**. Current vs historical: максимальна різниця 2.23517×10⁻⁵, виникає в Original через офіційний frontend замість спільного NumPy mel попереднього досліду. Докладні результати: [replay.json](run-05/replay.json). Це перевірка реального worker на ідентичному PCM; не запис акустичного відтворення через колонки та мікрофон.

## UI, пороги, ранжування й застарілі результати

`ModelPanel.refresh` спочатку застосовує `score >= per-class threshold`, потім стабільно ранжує, тоді обмежує кількість рядків. Для Extended загальні класи мають експериментальний default 0.3; окремий поріг додаткової колонки залишається чинним. Original може використовувати профіль 103 класів лише за сумісних SHA та протоколу; решта класів мають ручний поріг. Ці deployment-правила відрізняються від уніфікованого 0.3 у попередньому quality benchmark.

Для 60 векторів покліпових score реальний Qt panel відобразив правильні назви і `round(score,4)`, з правильними accepted rows. Заголовок округлює до 3 знаків, Classes — до 5, progress bar — до 1/1000; це відображення, не зміна сирих score. Тест із сімома прийнятими класами підтвердив: Top-5 приховує два, All повертає сім, Show below-threshold повертає всі 521; вектор не змінюється. Тому коректні multi-label класи можуть бути невидимими через поріг або ліміт рядків. Це не їхнє видалення з результату моделі.

Поточне перемикання моделей заборонене під час engine/task; `models_loaded` очищує latest, traces і панель. Статична перевірка `load_models`, `set_busy`, `models_loaded` та наявні `test_extended_formats_app.py` підтверджують контроль ідентичності й явний вибір experimental formats. Сесія перевіряється в `receive`; для capture додатково перевіряються activity та epoch. Старі/зупинені сесії і capture epoch відкинуто в діагностичних тестах.

Підтверджені прогалини, залишені без виправлення:

1. **File seek:** `receive` не перевіряє epoch для `FileSource`. Діагностична передача результату старого interval при position=10 с оновлює latest і панель. Це доведена відсутність guard; реальну частоту race після інтерактивного seek не виміряно.
2. **Disabled panel:** toggle очищує worker queue і змінює state, але зберігає поточний Prediction. Уже поставлений у Qt queue результат не перевіряє enabled у `receive` та повертає стан ACTIVE. Контрольний тест відтворює це без зміни worker/моделі.

Докази: [test_ui_diagnostics.py](test_ui_diagnostics.py), [журнал остаточних тестів](verified-tests.txt). Ці characterization tests проходять, якщо відтворено описану поточну поведінку; це не твердження, що застарілі результати обробляються коректно. Три історичні session journals містять конфігурації/пороги/події, але не PCM та не score vectors; зіставити ці UI-прогалини з конкретними старими звуковими помилками за ними неможливо.

## Репрезентативні приклади

Нижче score **цільової загальної категорії**, усереднені по наявних повних вікнах; короткий Music має один padded patch. Ранг цільового класу та повні top-5 шести моделей: [counterexamples.json](run-05/counterexamples.json). Відсутність саме цієї категорії в top-1 не рівнозначна помилці всіх позитивних міток.

| Категорія / source ID | Original FP32 | Extended FP32 | FP16 | PTQ INT8 | INT16×8 | QAT INT8 | Інтерпретація доказів |
|---|---:|---:|---:|---:|---:|---:|---|
| Speech / 186147 | .01680 | .01680 | .01676 | .02300 | .01573 | .00543 | Низький speech уже в FP32; Typing/keyboard можуть бути допустимими супутніми мітками |
| Music / 330035 | .89250 | .89250 | .89316 | .42188 | .90350 | .22266 | QAT змінює позитивний Music на Pulse; short clip, змішані впливи QAT навчання та INT8 |
| Bird vocalization / 154835 | .08911 | .08911 | .08913 | .03702 | .08344 | .04204 | FP32 ранжує Animal вище конкретної вокалізації; ієрархічна/неповна відповідність |
| Water / 137749 | .43765 | .43765 | .43826 | .32216 | .44016 | .56538 | Water залишається прийнятим multi-label; Liquid/Trickle зверху не доводять несправність |
| Walk, footsteps / 118984 | .22933 | .22933 | .22982 | .12826 | .20132 | .24577 | Original raw top-1 правильний, але score < .3; додатковий вихід змінює raw rank без зменшення FP32 score |
| Computer keyboard / 424752 | .59749 | .59749 | .59602 | .10703 | .60223 | .62292 | PTQ пригнічує правильний позитив до порога; input clipping першого patch = 0; це до UI |
| Vacuum cleaner / ESC 159346 | .03206 | .03206 | .03219 | .03863 | .02815 | .06033 | Уже низький у FP32; ESC дає позитивну, не вичерпну негативну розмітку |
| Printer / 209526 | .05167 | .05167 | .05165 | .07812 | .05266 | .16152 | В усіх форматах score < .3; FP32 top-1 Inside, small room не є доведеним негативним класом FSD |
| Door / 323559 | <.00001 | <.00001 | <.00001 | <.00001 | .00003 | <.00001 | Music замість Door/Squeak уже у FP32; розбіжність підтверджена словником FSD, без незалежного прослуховування |
| Sawing / 22717 | .03356 | .03356 | .03348 | .03675 | .03370 | .04181 | FP32 top-1 Tools; перевіряти всю множину міток та ієрархію, а не лише назву Sawing |

Waveform, фактичний перший Log-Mel, часові FP32 score кількох класів і порівняння шести форматів є для всіх десяти джерел у `run-05/case-*.png`. Waveform для компактного графіка проріджено; розрахунки виконано на повному PCM. Mel axis — номер смуги, не лінійна частота. Time score — кінець вікна, не точний onset події.

![Keyboard: до UI видно пригнічення PTQ](run-05/case-0041.png)

![Door: розбіжність присутня вже у FP32](run-05/case-0307.png)

Повна таблиця MAE/RMSE/max по всіх вікнах цих прикладів: [deviations.csv](run-05/deviations.csv). Для контексту, **повторно використані**, а не заново виміряні глобальні числа попереднього досліду (усі придатні вікна 605 записів, перші 521 виходи): FP16 MAE .000013/max .013629; PTQ .004375/1.0; INT16×8 .000299/.420421; QAT .003518/.988612. Джерело — [остаточний попередній звіт](../independent_extended_20261212/REPORT.final.uk.md) та його `errors/numerical-deviations.json`.

## Атрибуція та перевірені гіпотези

За 90 раніше відібраними контрприкладами:

| Модель | Випадків | General top-1 Original не збігається з прямою позитивною міткою | Регресія general top-1 проти Extended FP32 | Додаткова колонка витісняє правильний general top-1 |
|---|---:|---:|---:|---:|
| Original FP32 | 15 | 15 | — | — |
| Extended FP32 | 15 | 15 | — | 0 |
| Extended FP16 | 15 | 15 | 0 | 0 |
| Extended PTQ INT8 | 15 | 5 | 10 | 0 |
| Extended INT16×8 | 15 | 12 | 0 | 3 |
| Extended QAT INT8 | 15 | 5 | 9 | 1 |

QAT-рядок означає сукупний вплив навчання й integer export. Відділити їх цим порівнянням не можна. Для PTQ/INT16×8 відмінність локалізується у форматі/експорті та виконанні integer model; точний внутрішній шар чи причина calibration не встановлені. Докази й семантичні застереження для **кожного** випадку збережено в [attribution.json](error-analysis-01/attribution.json). Історичні статуси confirmed/ambiguous не посилюються новими припущеннями.

Підтверджено: початкова модель може пропускати достовірні мітки; PTQ може пригнічувати активні загальні класи до UI; деякі правильні raw top-1 не проходять чинний поріг; 522-й незалежний вихід може погіршувати raw top-k без зміни 521 FP32 score; Top-k приховує частину multi-label; є дві описані прогалини stale-result UI.

Не підтримані перевіреними даними гіпотези: переплутана class map, неправильний signed zero point, застосування softmax, додатковий sigmoid або зіпсоване деквантування, зміна score worker, невідповідність показаних чисел повному вектору понад документоване округлення. Також не знайдено великої offline/Live preprocessing розбіжності **на ідентичних контрольованих входах і зіставлених вікнах**. Це локальні негативні результати, не універсальне доведення відсутності дефектів.

Не перевірено: внесок конкретних integer layers/activation saturation, фізичний capture та AGC, вплив реальної протифази каналів, різних ресемплінг-маршрутів і EOF padding на якість; експертна верифікація анотацій; частота UI race у робочих сесіях. Низький рівень пташиного запису, висока амплітуда Sawing або квантування самі по собі не оголошуються першопричинами. Невідомі класи FSD поза словником, ESC та неанотована додаткова категорія не трактуються як надійні негативи.

## Наступні інженерні дослідження за пріоритетом

1. Трасування внутрішніх integer activation ranges PTQ на вже збережених keyboard/Music та інших парних регресіях: clipping/saturation, похибка шарів, representativeness calibration. Критерій — знайти перший шар суттєвого відхилення на ідентичному mel; чинні ваги не змінювати.
2. Окреме дослідження guards після file seek та disable/re-enable: deterministic queued signal / in-flight result tests з ідентичністю моделі, interval і generation. Поточний аудит лише зафіксував прогалини.
3. Наскрізний capture replay з PCM, epoch, sample indices, queue drops і raw/display score у спільному журналі; апаратний loopback як окремий дослід. Це дозволить перевірити історично непідтверджений зв'язок UI/capture з помилкою.
4. Expert adjudication контрприкладів Door, Bird, Printer, Vacuum та ієрархічних Water/Sawing: прослуховування з часовою multi-label розміткою й окремим unknown mask. Критерій — відділити помилку моделі від недостатньої/неоднозначної розмітки.
5. Порівняння short/tail windows, повного clip mean та часових подій за незмінних production window/hop/threshold; виміряти, які позитиви приховує display Top-k. QAT досліджувати окремо від чистого PTQ, оскільки змінені ваги змішують чинники.

## Відтворення, перевірки та артефакти

З кореня репозиторію:

```powershell
.venv/Scripts/python.exe research/classification_error_audit/audit.py replay-new
.venv/Scripts/python.exe research/classification_error_audit/analyze_errors.py errors-new
.venv/Scripts/python.exe -m pytest -q tests research/classification_error_audit/test_ui_diagnostics.py
.venv/Scripts/python.exe research/classification_error_audit/verify.py
```

Новий каталог run обов'язковий; готові runs не перезаписуються. `audit_journals.py` створює одноразове зведення трьох історичних журналів. Залежності основного runtime — кореневі requirements/lock, версії фактичного середовища — [environment.json](run-05/environment.json). Графіки використовують наявний `research/independent_extended_20261212/deps`; його pinned список — `plot-requirements.txt` попереднього дослідження. Нових залежностей не встановлювали.

Початковий запуск наявного suite: **132 passed**, 66 warnings. Остаточний combined suite: **138 passed**, 66 warnings; 6 нових тестів описують UI behavior. `audit.py run-05`: PASS tensor contracts, PCM/window/mel correspondence, native decoding, 60 worker/direct pairs, actual Qt rendering, controlled resets/drops. [Integrity](run-05/integrity.json): **2308 захищених файлів незмінні** — усі раніше tracked файли, source, profiles, моделі, наявні щільні evidence arrays і settings; перед/після SHA-256. Зовнішні аудіокорпуси не хешувалися цілком повторно; перевірені байти десяти використаних аудіоджерел.

Збережено також проміжні діагностичні runs та невдалі журнали. `run-01` зупинився через відсутність matplotlib у базовому venv (надалі використано наявний deps); `run-02` — через відсутність FSD-позитивів Vacuum (є ESC); `run-03` — через short clip, який потребує finish; `run-04` успішний, але ще без нових raw replay tensors. Остаточний `run-05` зберігає ці tensors. Початкові нові UI tests потребували власного Qt fixture та різних synthetic completion timestamps; production code не змінювали. Помилки інструментарію збережені, перевірки не обходилися.

Новий `run-05/replay-tensors.npz` містить actual official/NumPy mel, quantized input і direct/worker score для replay. Він локальний, виключений із звичайного Git разом із попередніми великими масивами та аудіо; шлях, розмір, SHA-256, призначення, відновлення і непідтверджений backup зазначено в evidence manifest. Значущі raw inputs попередніх NPZ залишено на місці. Код, компактні результати JSON/CSV, таблиці, XML/text перевірок, графіки й manifests залишаються в Git. Незалежна резервна копія не підтверджена; Git не містить усіх бінарних inputs. Умови використання/атрибуції звуку збережено в первинному plan і counterexamples; аудіо не перевидавалося.

Фінальний коміт має повідомлення `research: audit audio classification error sources`; його hash та остаточний Git status наведено у супровідному звіті після commit. Push не виконується.
