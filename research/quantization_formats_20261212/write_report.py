"""Render the Ukrainian report from preserved measurements."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
RUN=HERE/'runs/household-fold5-01'
AN=HERE/'analysis-01'


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def main():
    result=read(RUN/'results.json')
    graph=read(RUN/'graph-audit.json')
    classification=read(AN/'classification.json')
    benchmark=read(AN/'benchmark.json')['models']
    qat=read(HERE/'qat-probe-03/results.json')
    micro=read(HERE/'upstream-tflm/manifest.json')
    integrity=read(RUN/'integrity-result.json')
    plan=read(RUN/'plan.json')
    assert integrity['unchanged'] and len({r['src_file'] for r in plan['test']})==40
    display={'Original_FP32':'Original FP32 (TensorFlow)', 'FP32_TFLite':'FP32 TFLite — контроль експорту',
             'Improved_INT8':'Improved INT8', 'FP16':'FP16', 'INT16x8':'INT8 weights / INT16 activations'}
    report=['''# AcousticLab: альтернативні формати квантування YAMNet

Дата: 12 грудня 2026 року. Статус: ізольоване лабораторне дослідження; експериментальні моделі не встановлено в застосунок.

FP16 найкраще зберіг числову поведінку Original FP32 серед перевірених альтернатив. INT8 weights / INT16 activations також суттєво ближчий до FP32 за поточний Improved INT8, має близький до INT8 розмір файлу, але потребує більше пам'яті для активацій і був значно повільнішим на цьому CPU. Для QAT INT8 підтверджено можливість побудови графа, обчислення градієнтів та повністю INT8-експорту в сумісній конфігурації залежностей. Перевагу навченого QAT за якістю не перевірено. Сумісність жодного формату з ESP32 у цьому дослідженні не встановлена.

## Межі та відтворюваність

Уся нова робота міститься в `research/quantization_formats_20261212/`. Не змінювалися робочі моделі, Extended-моделі, вихідний код застосунку, preprocessing, профілі та пороги. Початкова й кінцева перевірки SHA-256 охопили **6573 файли**, відмінностей немає: [підтвердження](runs/household-fold5-01/integrity-result.json). Старі експерименти не перезаписувалися. Скрипти створення запусків відмовляються використовувати вже наявний каталог.

Original FP32: оригінальний checkpoint `models/yamnet-reference.h5`, SHA-256 `13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744`. Ваги mel-input голови звірено з checkpoint поелементно. Поточний baseline: `models/yamnet-live-improved-int8/yamnet-google-verified-int8.tflite`, SHA-256 `96c61c5f144e449728843b89141e318e2749c6b96addf4621704abb9f38c38f4`. Це recipe `activation_bounded`, а не інша INT8-модель із кореня `models`.

Для порівняння розміру та runtime додатково створено FP32 TFLite з тієї самої голови. HDF5 checkpoint не порівнюється з FlatBuffer як еквівалентний deployment-файл. Усі моделі мають вхід `[1,96,64]`, вихід `[1,521]`; preprocessing залишається поза TFLite-графом.

## Підтримка форматів і операторів

Ціль фактичних runtime-перевірок: **TensorFlow Lite 2.15.1, Windows x64, builtin kernels, 2 потоки, без default delegates/XNNPACK**. Для TFLite Micro проведено окремий статичний аудит upstream reference kernels; TFLM не збирався й не запускався. У проєкті не було встановлено версію конкретної ESP32-прошивки, яку можна було б вважати перевіреним цільовим runtime.

| Формат | TFLite: виміряний статус | TFLite Micro: результат статичного аудиту | Переваги | Недоліки / умови |
|---|---|---|---|---|
| Original FP32 | FP32-експорт конвертовано; allocation та inference успішні | Потрібні FLOAT32 kernels наявні в переглянутому upstream; готовність конкретної збірки не доведена | Числовий еталон; немає похибки квантування | Найбільші ваги й активації серед основних integer/FP32 графів |
| Improved INT8 | Поточний файл успішно виконується; усі тензори integer | Для фактичних операторів є INT8 reference kernels; цільова збірка не перевірена | Компактна модель; найменші активації | Помітні відхилення від FP32 на цій лабораторії |
| FP16 | Конвертація, allocation та inference успішні; обчислювальні активації FLOAT32 | **Конкретний експорт має блокер:** FLOAT16 → FLOAT32 `DEQUANTIZE` не підтримується перевіреним kernel | Майже половина розміру FP32; мала числова похибка | Це FP16-зберігання ваг, не повністю FP16-обчислення; RAM CPU може не зменшитися |
| INT8 weights / INT16 activations | Строгий 16×8-експорт успішний; FLOAT fallback відсутній | Типові гілки INT16/INT8/INT64 для потрібних операторів знайдено; allocation/invoke у TFLM не перевірені | Близький до INT8 файл; менша похибка, ніж baseline у цій лабораторії | Подвоєні активації; INT64 biases; залежність швидкості від реалізації kernels |
| QAT INT8 | У smoke-перевірці: wrapping, gradients, експорт, allocation та invoke успішні | Експорт використовує ті самі шість видів операторів; потрібен окремий тест остаточно навченої моделі | Може адаптувати ваги до квантування | Потрібні навчальні дані, fine-tuning і сумісний стек Keras; якість не виміряна |

FP16 у стандартному PTQ зменшує точність зберігання ваг; CPU зазвичай деквантує їх у FP32. Для 16×8 converter у використаному TensorFlow надає експериментальний OpsSet. Поточна документація LiteRT уже позначає PTQ під час конвертації як deprecated і пропонує LiteRT Quantizer; тут свідомо збережено встановлений стек 2.15.1 для відтворення експерименту. Новий LiteRT Quantizer не оцінювався. [Документація Google](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/post_training_quantization).
''']
    revision=micro['revision']
    base=f'https://github.com/tensorflow/tflite-micro/blob/{revision}/tensorflow/lite/micro/kernels'
    report.append(f'''Аудит TFLM прив'язано до commit `{revision}`, завантажені файли та SHA-256 збережено у [manifest](upstream-tflm/manifest.json). Перевірено типові гілки [CONV_2D]({base}/conv.cc), [DEPTHWISE_CONV_2D]({base}/depthwise_conv.cc), [FULLY_CONNECTED]({base}/fully_connected.cc), [MEAN]({base}/reduce_common.cc), [LOGISTIC]({base}/logistic.cc) і [RESHAPE]({base}/reshape.cc). У [DequantizePrepare]({base}/dequantize_common.cc) дозволено входи INT8/INT16/UINT8, а FLOAT16 не дозволено. Це підтверджує блокер саме для отриманого FP16 FlatBuffer, а не універсальну неможливість будь-якої майбутньої FP16-реалізації.

Фактичні integer-графи: `RESHAPE ×1`, `CONV_2D ×14`, `DEPTHWISE_CONV_2D ×13`, `MEAN ×1`, `FULLY_CONNECTED ×1`, `LOGISTIC ×1`. ReLU та BatchNorm згорнуті/злиті конвертером. FP16 додає **56 DEQUANTIZE**. Custom/Flex ops і delegate nodes відсутні. Версії operator codes для INT8/16×8: reshape v1, conv/depthwise v3, mean v2, FC v4, logistic v2. Для FP32 відповідні оператори v1; FP16 DEQUANTIZE v3. Повні сигнатури: [graph-audit.json](runs/household-fold5-01/graph-audit.json).

Наявність гілки типу в upstream не перевіряє resolver, параметри quantization, підтримку конкретної версії operator code, scratch allocation чи оптимізовані ESP kernels у цільовому firmware. Статус ESP32 для всіх рядків: **не перевірено**.

## Виміряні розміри та host latency

Розміри отримано з фактичних FlatBuffer-файлів. MiB = 1 048 576 байтів. Окремий послідовний benchmark виконано після завершення основної лабораторії та QAT-проб: Intel Core i7-10850H, 2.70 GHz, 6 ядер / 12 логічних процесорів; 10 warm-up і 100 вимірювань на модель, один реальний mel-patch. Час включає quantize/dequantize I/O, копіювання тензорів і invoke; не включає preprocessing, завантаження та allocation. [Сирі вимірювання](analysis-01/benchmark.json).

| Deployment-граф | Розмір, байтів | MiB | Медіана, мс/patch | p95, мс/patch |
|---|---:|---:|---:|---:|
''')
    for name in ('FP32_TFLite','Improved_INT8','FP16','INT16x8'):
        g=graph[name];b=benchmark[name]
        report.append(f"| {display[name]} | {g['bytes']:,} | {g['bytes']/1048576:.3f} | {b['median_ms']:.2f} | {b['p95_ms']:.2f} |\n")
    report.append(f'''| QAT INT8 — **ненавчений smoke-артефакт** | {qat['export']['bytes']:,} | {qat['export']['bytes']/1048576:.3f} | Не вимірювалося | Не вимірювалося |

FP16-файл на 49,9% менший за FP32 TFLite, але приблизно у 1,85 раза більший за Improved INT8. 16×8 більший за baseline лише на 135 920 байтів, або 3,36%. На цьому CPU медіана 16×8 приблизно у 5,9 раза вища за baseline; FP16 і FP32 TFLite мають близький час. Це властивість цієї конфігурації kernels і host, не прогноз для ESP32/GPU. Споживання енергії не вимірювалося.

Original FP32 у первинному скрипті виконувався через eager Keras; його час не порівнюється з робочим `tf.function` адаптером застосунку. Для порівняння форматів у таблиці використано контрольний FP32 TFLite. Початкові frontend+inference timings збережено в results.json, але вони мають різні frontend-шляхи та не є оцінкою наскрізного live pipeline.

## Пам'ять і обчислення: статичні оцінки

Наступна таблиця — аналіз структури збереженого графа, **не вимірювання RAM/PSRAM чи tensor arena**. Найбільший nonconstant tensor і сума розмірів таких тензорів не враховують повторне використання буферів, aliasing, alignment, scratch, runtime metadata, firmware і frontend.

| Граф | Constant payload, байтів | Найбільший nonconstant tensor, байтів | Сума nonconstant tensors, байтів |
|---|---:|---:|---:|
''')
    for name in ('FP32_TFLite','Improved_INT8','FP16','INT16x8'):
        g=graph[name]
        report.append(f"| {display[name]} | {g['constant_bytes']:,} | {g['largest_nonconstant_tensor_bytes']:,} | {g['sum_nonconstant_tensor_bytes']:,} |\n")
    report.append('''
Найбільша **активація** INT8 має 98 304 байти, INT16 — 196 608, FP32 — 393 216. У FP16 найбільший nonconstant tensor із таблиці — деквантовані **ваги**, а не активація; найбільша активація залишається FP32, 393 216 байтів. Граф також містить близько 14,9 MB потенційних FP32 результатів деквантування ваг. Це пояснює, чому зменшення файлу FP16 не доводить зменшення CPU RAM.

У всіх чотирьох основних deployment-графах статично нараховано **69 165 056 Conv/Dense MAC на patch**. Це однакова кількість операцій добутку з накопиченням, але різна вартість інструкцій. При умовному рахунку 2 операції на MAC FP32 дає близько 138,3 млн операцій, без pooling, sigmoid, requantization і DSP. INT16×INT8 та INT64 biases можуть вимагати дорожчих інструкцій; прискорення залежить від ISA й kernels. QAT після експорту зазвичай зберігає клас ресурсів INT8, але конкретний навчений файл та його ресурси ще треба перевірити.

TFLM arena, пікова RAM, стек, завантаження CPU, firmware Flash, пропускна здатність PSRAM та ESP32 latency не вимірювалися. Навіть потрапляння файлу в умовний бюджет Flash не доводить працездатність пристрою.

## Лабораторія звичайних побутових звуків

Дані: **40 п'ятисекундних ESC-50 записів**, 20 категорій, по два різні `src_file` у fold 5. Обрано перші відсортовані імена з різними джерелами; результати моделей не використовувалися для відбору. Категорії та mapping зафіксовано перед inference. Додаткове уточнення допустимих dog/cat vocalization labels зафіксовано під час конвертації до отримання результатів; метрики від цього не змінилися. [Уточнення](mapping-amendment-before-results.json), [підсумковий mapping](analysis-01/classification.json).

Версія ESC-50: `33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6`. Завантажені audio перевірені за pinned git blob SHA-1; SHA-256 кожного запису, URL і джерело містяться в [plan.json](runs/household-fold5-01/plan.json). Атрибуція/умови використання: [ESC-50 LICENSE](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE); колекція CC BY-NC 3.0, індивідуальні джерела наведено у LICENSE.

Калібрування нового 16×8: наявні **100 ESC-50 записів fold 2 / 1000 mel-patches**, без міток і без перетину `src_file` з новою лабораторією. FP16 калібрування не потребує. Baseline зберігає своє попереднє AudioSet-калібрування та activation_bounded recipe. Отже, це практичне порівняння кандидатів; воно не ізолює саму розрядність від recipe і калібрувального набору.

Кожен запис проходить наявний resample до 48 kHz; використано вікна **0,975 с**, hop **0,5 с**: 9 вікон на запис, разом **360**. Original FP32 і нові експорти отримують незмінний офіційний Google frontend, baseline — незмінний frontend `src.models.yamnet.patches`. Для оцінки запису усереднено scores дев'яти вікон; це лабораторне агрегування, не зміна live поведінки застосунку. Рейтинг виконується серед усіх 521 класів, не лише 20 обраних.

Поріг **0,085** прочитано з чинних налаштувань і застосовано однаково, без підбору. Загальний поріг 0,3 та решта налаштувань також залишилися незмінними. Колонка «ціль ≥0,085» означає лише наявність очікуваної мітки вище цього порога у середньому векторі запису; це не число усіх показаних класів і не вимірювання false positives.

### Класифікація відносно міток записів

Ground truth тут — вихідна категорія ESC-50 із наперед заданим зіставленням конкретним YAMNet labels. Original FP32 не використовується як правильна відповідь. Top-1/Top-5 — відповідність дозволеним міткам категорії, а не універсальна семантична правильність: наприклад, `Animal` для `dog` не зараховується, `Crying, sobbing` для `crying_baby` також не зараховується. Загальні предки та фон можуть очолювати ranking.

| Модель | Top-1, із 40 | Top-5, із 40 | Ціль ≥0,085, із 40 |
|---|---:|---:|---:|
''')
    for name in ('Original_FP32','FP32_TFLite','Improved_INT8','FP16','INT16x8'):
        c=classification['models'][name]['counts']
        report.append(f"| {display[name]} | {c['top1']} ({c['top1']/40:.1%}) | {c['top5']} ({c['top5']/40:.1%}) | {c['threshold']} ({c['threshold']/40:.1%}) |\n")
    report.append('''| QAT INT8 | Не вимірювалося | Не вимірювалося | Не вимірювалося |

За Top-1 FP16 і 16×8 дали +10 відсоткових пунктів проти baseline. Парний bootstrap за 40 джерелами, 10 000 повторів, seed 20261212: 95% інтервал різниці **[0; +22,5] в.п.**; для Original FP32 проти baseline **[−5; +20] в.п.**. Мала вибірка і граничне включення нуля не дозволяють робити стійкий висновок про загальну перевагу. Вікна не вважаються 360 незалежними записами. [Незалежний перерахунок](analysis-01/classification.json).

По категоріях нижче наведено **кількість Top-1 / кількість Top-5**, кожна з 2 записів. Це не precision/recall. FP32 TFLite збігається з Original FP32.

| Категорія | Original FP32 | Improved INT8 | FP16 | INT16×8 |
|---|---:|---:|---:|---:|
''')
    translations={'dog':'Собака','cat':'Кіт','brushing_teeth':'Чищення зубів','toilet_flush':'Змивання туалету','vacuum_cleaner':'Пилосос',
      'pouring_water':'Наливання води','water_drops':'Краплі води','breathing':'Дихання','coughing':'Кашель','sneezing':'Чхання',
      'laughing':'Сміх','crying_baby':'Плач немовляти','footsteps':'Кроки','door_wood_knock':'Стукіт у двері',
      'door_wood_creaks':'Скрип дверей','keyboard_typing':'Набирання на клавіатурі','clock_alarm':'Будильник','clock_tick':'Цокання годинника',
      'glass_breaking':'Розбиття скла','clapping':'Плескання в долоні'}
    for cat in sorted(classification['mapping']):
        cells=[]
        for name in ('Original_FP32','Improved_INT8','FP16','INT16x8'):
            c=classification['models'][name]['per_class'][cat]
            cells.append(f"{c['top1']} / {c['top5']}")
        report.append('| '+translations[cat]+' | '+' | '.join(cells)+' |\n')
    report.append('''
Найпомітніша різниця цієї малої вибірки — клавіатура: FP32/FP16/16×8 мають Top-1 2/2, Improved INT8 — 0/2; водночас на чищенні зубів baseline має 2/2 проти 1/2 в інших. Наливання води, стукіт та скрип дверей і плескання мають слабку відповідність конкретним міткам навіть у FP32. Квантування не усуває всі помилки базової моделі чи слабкої розмітки. [Повні передбачення й scores](runs/household-fold5-01/predictions.csv).

### Числова близькість до Original FP32

Це окрема діагностика: agreement не дорівнює правильності класифікації. Наведено похибки **середніх векторів 40 записів**; MAE усереднюється по всіх 521 класах, тому може маскувати великі помилки активних класів.

| Граф | Top-1 agreement із FP32 | Середній overlap Top-5 | MAE усіх класів | MAE об'єднання Top-5 | Максимальна абсолютна похибка |
|---|---:|---:|---:|---:|---:|
''')
    for name in ('FP32_TFLite','Improved_INT8','FP16','INT16x8'):
        n=result['models'][name]['numerical_clip']
        report.append(f"| {display[name]} | {n['top1_agreement']:.1%} | {n['top5_mean_overlap']:.1%} | {n['all_classes_mae']:.6g} | {n['top5_union_mae']:.6g} | {n['max_abs_error']:.6g} |\n")
    report.append('''
На рівні **360 вікон** FP16 має 100% Top-1 agreement, MAE 1,077×10⁻⁵ і max error 0,005901; 16×8 — 96,39%, MAE 0,0002826 і max error **0,136953**; baseline — 57,78%, MAE 0,003854 і max error **0,992188**. Отже, clip averaging приховує деякі великі локальні відхилення; max 0,042304 для усереднених 16×8 scores не є межею помилки окремого вікна.

FP32 TFLite контроль: максимальна похибка проти Original FP32 — 3,159×10⁻⁶ на вікнах і 7,153×10⁻⁷ на записах. Офіційний і поточний INT8 frontends різнилися максимум на 0,001249 у mel. У додатковому тесті всі графи отримали **ідентичні офіційні mel-патчі**: для baseline MAE зменшилася лише до 0,003826, Top-1 agreement становив 58,06%, max error залишився 0,992188. Отже, велика розбіжність baseline зберігається і без відмінностей frontend. [Scores і деталізація](runs/household-fold5-01/results.json), [ідентичний вхід](runs/household-fold5-01/controlled-window-scores.npz).

Успадковані діагностичні gates у сирому results.json служать лише числовому порівнянню; це не критерій автоматичного promotion. Будильник дав FP16/16×8 на одну правильну Top-1 відповідність більше, ніж FP32: це наочно показує, чому FP32 не можна вважати ground truth.

## QAT INT8: перевірена технічна можливість

QAT є способом навчання з імітацією квантування, а deployment-результатом може бути звичайний INT8 FlatBuffer. YAMNet mel-head — Functional model із Conv2D, DepthwiseConv2D, BatchNorm, ReLU, pooling, Dense та sigmoid. Ці блоки узгоджуються із задокументованим класом підтримуваних архітектур TF-MOT, але конкретний стек перевірено окремо. [TF-MOT: API compatibility і support matrix](https://www.tensorflow.org/model_optimization/guide/quantization/training).

У чинному `.venv` TF-MOT спочатку був відсутній. Залежності додано тільки до експериментальних `deps/` і `deps-qat075/`, без оновлення `.venv` чи requirements. TF-MOT 0.8.0 спочатку не імпортував Keras без `tf_keras`; після додавання tf-keras 2.15.1 дві спроби wrapping натрапили на несумісність класів `keras` / `tf_keras` під час clone. Це зафіксовані обмеження випробуваної конфігурації, не доказ неможливості QAT загалом. [Початковий збій](runs/household-fold5-01/qat-feasibility.json), [probe 1](qat-probe-01/results.json), [probe 2](qat-probe-02/results.json).

Працездатна ізольована конфігурація: **TensorFlow 2.15.1 + штатний Keras + TF-MOT 0.7.5**, `TF_USE_LEGACY_KERAS=0`. Результат:

- `quantize_model` успішно обгорнув mel-head.
- На одному реальному калібрувальному patch обчислено 56/56 ненульових за наявністю градієнтних тензорів; усі значення скінченні. Це перевірка наявності градієнтів, не твердження, що кожен їх елемент відмінний від нуля.
- **Optimizer steps: 0**; trainable weights залишилися поелементно незмінними. Один `training=True` forward міг оновити службові fake-quant ranges і BN state лише в ізольованій копії.
- Строгий експорт `TFLITE_BUILTINS_INT8`, INT8 input/output, без float tensors, allocation та invoke успішні; вихід скінченний.
- Ненавчений smoke-файл має 4 047 872 байти. Він не оцінювався на лабораторії та не є кандидатом із доведеною якістю.

[QAT результати](qat-probe-03/results.json), [аудит отриманого графа](analysis-01/qat-graph-audit.json).

Практичний наступний дослід QAT потребуватиме окремих train/validation/test джерел, multi-label цілей для побутових класів і контролю forgetting решти AudioSet-класів. Навчання тільки за відповідями FP32 перевіряло б відтворення teacher, а не якість за незалежними мітками. Поточні preprocessing і поріг можна залишити фіксованими; покращення при цьому ще треба виміряти. Остаточний навчений INT8-файл потребуватиме повторного graph/runtime та board audit.

## Обмеження та рішення

Лабораторія охоплює лише 40 джерел і два записи на клас. ESC-50 має clip-level labels без часової розмітки: мітка події не обов'язково активна в кожному вікні. Немає повної розмітки всіх 521 класів, тому не наведено multilabel precision/F1, false-positive rate або заяв про точність на всіх побутових звуках. Не перевірено відсутність перетину ESC-50 з даними початкового Google pretraining. Не проводилися мікрофонні перевірки, аналіз різних кімнат/SNR, GPU benchmarks чи QAT fine-tuning. Вибірка та recipe різних кандидатів не дозволяють приписувати всі зміни лише кількості бітів.

**Для desktop подальший кандидат — FP16:** мала числова похибка, половина FP32-файлу, близька host latency. Його перевага за пам'яттю стосується зберігання; такий експорт має конкретний TFLM-блокер.

**Для подальшого MCU-дослідження — 16×8 та QAT INT8:** перший уже має кращу числову близькість у цій лабораторії, але дорожчі активації та host compute; другий зберігає потенційний ресурсний профіль INT8, проте потребує реального навчання й оцінювання. Перш ніж робити висновок про ESP32, потрібні pinned ESP-IDF/esp-tflite-micro, resolver для фактичного FlatBuffer, `AllocateTensors`/`Invoke`, числова звірка на однакових патчах, вимірювання arena/scratch/stack/PSRAM і latency на конкретній платі.

Поточний Improved INT8 залишається робочим baseline. Автоматичного просування або заміни моделей не виконано.

## Артефакти та повторення

- [План, дані та хеші](runs/household-fold5-01/plan.json).
- [Числові результати](runs/household-fold5-01/results.json), [класифікація](analysis-01/classification.json), [benchmark](analysis-01/benchmark.json).
- [Clip scores](runs/household-fold5-01/clip-scores.npz), [window scores](runs/household-fold5-01/window-scores.npz), [передбачення](runs/household-fold5-01/predictions.csv).
- [FP32 TFLite](runs/household-fold5-01/FP32_TFLite.tflite), [FP16](runs/household-fold5-01/FP16.tflite), [16×8](runs/household-fold5-01/INT16x8.tflite) — лише експериментальні артефакти.
- [Основний скрипт](run_study.py), [незалежний аналіз](analyze.py), [QAT probe](qat_probe.py), [TFLM source audit](audit_micro.py).

Приклад нового запуску з кореня проєкту; ім'я має бути новим:

```powershell
.venv/Scripts/python.exe research/quantization_formats_20261212/run_study.py --run-name household-fold5-02
.venv/Scripts/python.exe research/quantization_formats_20261212/qat_probe.py --run-name qat-probe-04
```

Основний скрипт повторює вихідний predeclared mapping; `analyze.py` застосовує збережене уточнення dog/cat і зараз читає конкретний `household-fold5-01`. Для аналізу іншого запуску потрібен окремий новий analysis-каталог і явне посилання на його RUN. Коментарі та docstrings у новому коді — англійською.
''')
    path=HERE/'REPORT.uk.md'
    path.write_text(''.join(report),encoding='utf-8')
    print(path)


if __name__=='__main__':main()
