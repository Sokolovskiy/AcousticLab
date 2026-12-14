"""Write the Ukrainian report only from completed measured runs."""
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent

def read(path): return json.loads((HERE/path).read_text(encoding='utf-8-sig'))

def main():
    baseline=read('run-02/results.json');controls=read('run-08/results.json');reuse=read('run-09/results.json')
    ptq=read('run-05/results.json');qat=read('run-06/results.json');small=read('run-07/results.json')
    ptq_internal=read('run-10/results.json');qat_internal=read('run-11/results.json')
    formats=read('formats-02/comparison.json')['formats']
    profile='\n'.join(f'| {name} | {value["mean_us"]/1000:.6f} | {value["share_of_kernel_time"]*100:.5f}% | {value["share_of_invoke"]*100:.5f}% |' for name,value in baseline['operator_profile'].items())
    format_rows=[]
    for row in formats:
        result={'extended_int8':ptq,'extended_int16x8':baseline,'extended_qat_int8':qat}.get(row['format'])
        hardware=f'{result["mean_invoke_us"]/1e6:.6f} / {result["mean_kernel_sum_us"]/1e6:.6f}' if result else 'не запускався'
        used=next(x['used'] for x in result['memory'] if x['event']=='allocated') if result else 'не виміряно'
        app=result['build']['app_bytes'] if result else 'не виміряно'
        numerical=str(result['numerical']['max_lsb']) if result else 'не виміряно'
        format_rows.append(f'| {row["format"]} | {row["model_bytes"]} | {row["desktop_max_abs_to_fp32"]:.9f} | {row["desktop_top1_to_fp32"]*100:.2f}% | {hardware} | {used} | {app} | {numerical} |')
    format_table='\n'.join(format_rows)
    reuse_table='\n'.join(f'| {row["repeat"]} | {row["before"]} | {row["after"]} | {next(x["first_divergent_node"] for x in reuse["comparisons"] if x["repeat"]==row["repeat"])} | {next(x["desktop_replay_of_captured_actual_input_bit_exact"] for x in reuse["captured_input_desktop_replay"] if x["repeat"]==row["repeat"])} |' for row in reuse['input_hash_events'])
    memory_rows=[]
    for name,result in [('INT16×8 6 MiB',baseline),('INT16×8 512 KiB',small),('PTQ INT8 PSRAM',ptq),('QAT INT8 PSRAM',qat),('PTQ INT8 SRAM',ptq_internal),('QAT INT8 SRAM',qat_internal),('незалежні controls',controls),('без refill',reuse)]:
        m=next(x for x in result['memory'] if x.get('stage')=='allocated')
        a=next(x for x in result['memory'] if x['event']=='allocated')
        complete=next(x for x in result['memory'] if x.get('stage')=='complete')
        memory_rows.append(f'| {name} | {a["reserved"]} | {a["used"]} | {m["internal_free"]} | {m["psram_free"]} | {complete["internal_min"]} | {complete["psram_min"]} |')
    memory_table='\n'.join(memory_rows)
    placement_rows=[]
    for name,result in [('PTQ INT8 / PSRAM',ptq),('PTQ INT8 / SRAM',ptq_internal),('QAT INT8 / PSRAM',qat),('QAT INT8 / SRAM',qat_internal)]:
        a=next(x for x in result['memory'] if x['event']=='allocated')
        placement_rows.append(f'| {name} | {a["reserved"]} | {a["used"]} | {result["mean_invoke_us"]/1000:.6f} | {result["mean_kernel_sum_us"]/1000:.6f} | {result["numerical"]["max_lsb"]} |')
    placement_table='\n'.join(placement_rows)
    report=f'''# Stage 2 — діагностика INT16×8 на ESP32-S3 N16R8

Дата: 14 грудня 2026 року, Europe/Kyiv. Початковий HEAD
`dfe57fc4c4b1cdbc78ca259a05e9794beca3f5eb`; гілка `main`, робоче дерево чисте.
Усі нові результати збережено в цьому каталозі; Stage 1 не змінено.

## Висновки та відповіді на п’ять запитань

1. **43,54 с пояснюються переважно scalar reference INT16×8 Conv2D.**
   Апаратна частка Conv2D — {baseline['operator_profile']['CONV_2D']['share_of_kernel_time']*100:.3f}% часу kernels;
   depthwise — {baseline['operator_profile']['DEPTHWISE_CONV_2D']['share_of_kernel_time']*100:.3f}%.
   ESP-NN INT8 fast paths не обираються для INT16 входів. Великий резерв
   arena не пояснює цей час: окремий працездатний запуск із 512 KiB також
   має kernel sum {small['mean_kernel_sum_us']/1e6:.6f} с. Мінімальну arena не визначали.
2. **Числова невідповідність Stage 1 спричинена повторним Invoke без
   відновлення вхідного буфера після warm-up.** Memory planner TFLM
   повторно використовує цю ділянку arena після останнього споживача входу.
   На однаковому фактичному вході нова серія має max absolute error
   {baseline['numerical']['max_abs']}, max LSB {baseline['numerical']['max_lsb']}, top-1 agreement
   {baseline['numerical']['top1_agreement']*100:.2f}% із desktop INT16×8. Це дефект
   протоколу попереднього benchmark, а не підтверджений дефект математичного kernel.
3. **Обмеження ресурсів і обмеження реалізації різні.** Внутрішня SRAM,
   частота CPU та доступ до зовнішніх Flash/PSRAM обмежені апаратно.
   Вибір reference kernels, 64-бітні скалярні накопичення, розміщення arena,
   завеликий її резерв та stale-input протокол належать до реалізації.
   Результат не встановлює фундаментальну нижню межу INT16×8 для цього чипа.
4. **ESP-DL — доступний альтернативний runtime на ESP32-S3, але не пряма
   заміна для незмінного TFLite артефакту.** Він потребує `.espdl` та іншої
   процедури експорту/квантування. Підтримка w8a16 не означає bit-exact
   виконання чинних TFLite scales/bias. В межах цього завдання конверсію
   моделей і апаратний benchmark ESP-DL не виконували.
5. **INT8 має найбільш практичний шлях до швидкого виконання через ESP-NN;
   числову якість кожного незмінного артефакту слід оцінювати окремо.**
   QAT не є гарантією якості. INT16×8 у поточному TFLM коректний за умови
   refill, але дуже повільний. ESP-DL w8a16 / INT16 — перспективний напрям
   окремого погодженого експерименту. FP16 цього експорту має FP32
   активації та DEQUANTIZE: апаратний запуск не проводили через умову
   використовувати FP32 виключно на ПК.

## Baseline та незмінні артефакти

Stage 1: Invoke 43,539977 с у середньому (округлено 43,540 с), arena reserved
6291456 bytes, used 388044 bytes, top-1 agreement 33,33%, max absolute error
0,914031982421875. Це історичні результати; їх не виправляли заднім числом.
Їх числове трактування уточнено цим дослідженням.

Використано той самий Extended INT16×8 із 522 виходами:
`research/extended_formats_20261212/runs/extended-04/Extended-INT16x8.tflite`,
4183152 bytes, SHA-256
`07e9925e43217215a64ef629431ad0e87b5ae86a834b4d2251b77b8ffc442c80`.
Карту індексів/MID/назв/порядку не змінювали. Ваги, production-конфігурації,
пороги, desktop-застосунок та завершені дослідження незмінні.
Мікрофон і аудіофронтенд на платі відсутні. Final Holdout нового корпусу
не використовувався. Наявний desktop frontend повторно застосовано тільки
для шести давніх ESC-50 прикладів Stage 1: стукіт, клавіатура, пилосос,
наливання води, кашель, краплі води. ESC-50: CC BY-NC 3.0;
джерела, attribution та WAV SHA збережено в Stage 1 manifest.

Платформа та toolchain відповідають Stage 1: ESP32-S3 N16R8, COM42 CH343,
240 MHz, Flash DIO 80 MHz, octal PSRAM 80 MHz; ESP-IDF 6.1,
Xtensa GCC 15.2.0, esp-tflite-micro 1.4.4, esp-nn 1.6.0.
Desktop Python 3.11.9 / TensorFlow 2.15.1 / NumPy 1.26.4.
Точні locks, sdkconfig, джерела, manifests та SHA збережено окремо.

## Числова локалізація та повторюваність

`run-02`: 6 побутових та 3 синтетичні входи (zero, ramp, seeded random),
по два Invoke, кожного разу свіжі вхідні байти; без warm-up.
{baseline['node_observations']} апаратних спостережень вузлів: всі FNV-1a контрольні суми
проміжних виходів збігаються з desktop BUILTIN_REF, обидва повтори
відтворюються. FNV-1a є діагностичною 32-бітною контрольною сумою,
не криптографічним доказом побайтової тотожності всіх проміжних масивів.
Усі 18 повних 522-вимірних кінцевих виходів порівняно побайтово;
результат — bit-exact. Модель та inputs перевірено SHA-256 безпосередньо
в ELF; esptool підтвердив запис Flash.

`run-08`: незалежні стандартні оператори Conv2D, DepthwiseConv2D, Mean,
FullyConnected та Logistic, вилучені у **діагностичний похідний граф**
із вихідних вузлів 4, 5, 31, 32, 33. Оригінальний файл моделі не змінено.
Входи кожного оператора незалежні: desktop intermediates стукоту,
синтетичні нулі, seeded random; по два повтори. Ваги, bias, scales,
zero points та operator options збережено. Таким чином помилка попереднього
оператора не може маскувати результат наступного. Збіг контрольних сум
усіх операторів: {all(x['first_divergent_node'] is None for x in controls['comparisons'])};
повторюваність: {controls['intermediate_hashes_repeatable']}.
Повні snapshots Conv2D ({len(controls['full_tensor_snapshots'])} тензорів) порівняно побайтово:
{all(x['bit_exact'] for x in controls['full_tensor_snapshots'])}.
Це перевіряє зафіксовані параметри й входи, а не всі можливі випадки API.
Початковий `controls-01` / `run-03` залишав зв’язки між вибраними операторами;
його збережено як діагностичну серію, але не використано як незалежний контроль.
У `controls-02` створено окремі activation input tensors для всіх п’яти
операторів; автоматично перевірено відсутність перетину inputs із outputs.

`run-09`: A/B-контроль на незмінній повній INT16×8 моделі. Той самий стукіт
копіюється лише перед першим Invoke; далі повторно використовується arena.
Виконано чотири Invoke, як warm-up + три timed calls у Stage 1;
у цьому контролі всі чотири виклики записані. Попередній короткий A/B
`run-04` із трьома Invoke також збережено окремо.
Перед/після Invoke зчитано hash входу; повністю збережено output RESHAPE
вузла 3, який містить фактичні байти входу перед першою Conv2D.

| Повтор | Input FNV before | Input FNV after | Перший divergent node | PC replay фактичного входу bit-exact |
| --- | ---: | ---: | ---: | --- |
{reuse_table}

Оператор SHAPE читає форму, тому може збігатися навіть за змінених даних.
Розбіжність починається з RESHAPE, ще до першого обчислювального шару.
Коли збережені фактичні байти входу передати desktop TFLite,
результат відтворює плату: {all(x['desktop_replay_of_captured_actual_input_bit_exact'] for x in reuse['captured_input_desktop_replay'])}.
Додатковий побайтовий зв’язок із збереженим Stage 1 output стукоту:
повтори з точним збігом: `{[x['repeat'] for x in reuse['matches_stage1_door_output_by_repeat'] if x['bit_exact_to_stage1']]}`.
Це зіставлення стосується одного історичного прикладу; повну стару серію
6 × (warm-up + 3) не запускали повторно й не підміняли нею нові вимірювання.

Це причинний контроль: refill відновлює відповідність; його відсутність
переносить у наступний Invoke вже інші дані. У Stage 1 memcpy був перед
warm-up, а timed Invoke отримували повторно використаний буфер.
Desktop preserve-all-tensors / інший allocator не гарантує такого самого
повторного використання, тому повторюваність desktop без нового set_tensor
не виправдовує аналогічний протокол на Micro. Джерело planner:
`micro_allocation_info.cc`, MarkAllocationLifetimes, рядки 247–293:
input створюється на початку invocation, last_used визначають його споживачі.
Snapshots/SHA та source audit дозволяють перевірити цей висновок.
Пороги й постобробка не застосовувалися для компенсації.

## Апаратний профіль INT16×8

Час кожного вузла виміряно esp_timer безпосередньо навколо оригінальної
функції kernel Invoke. Hash, копіювання snapshot та serial-друк виконуються
після цього таймера. Зовнішній Invoke timer включає діагностичний обхід
тензорів; друк, refill та затримки між викликами до нього не входять.
Перший і другий повтори включені, warm-up немає. Це 18 вимірювань одного
boot, не характеристика довготривалої стабільності.

| Оператор | Середній сумарний час на inference, ms | Частка kernel sum | Частка instrumented Invoke |
| --- | ---: | ---: | ---: |
{profile}

Instrumented Invoke: {baseline['mean_invoke_us']/1e6:.6f} с;
сума часових інтервалів kernels: {baseline['mean_kernel_sum_us']/1e6:.6f} с;
різниця: {baseline['mean_instrumentation_overhead_us']/1000:.6f} ms.
Різниця є фактично виміряними накладними витратами цього стенда,
включно з обчисленням hashes і службовим runtime між kernels.
Вона не видається за production latency або чисту вартість одного таймера.

Conv/Depthwise/FC для INT16×8 + INT64 bias обирають reference integer
реалізації; INT16 Logistic — reference; Mean — common quantized helper.
Для INT8 відповідні esp_nn fast paths доступні. Підтвердження dispatch,
рядки та SHA — `source-review/manifest.json`; бібліотеки в збірках незмінні.
Для великих 1×1 Conv2D reference loop повторює скалярні операції та
64-бітне накопичення. Це source-level пояснення структури витрат;
окремі cycles/MAC, cache misses, bandwidth та вартість INT64 instructions
апаратними performance counters не вимірювалися.

## Пам’ять і Flash

| Серія | Arena reserved | Arena used | SRAM heap free allocated | PSRAM free allocated | SRAM minimum free від boot | PSRAM minimum free від boot |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{memory_table}

Усі значення — bytes. Arena у PSRAM; розміщення перевірено
esp_ptr_external_ram. Модель та входи відображені з Flash. Статичні секції
SRAM/IRAM враховано окремо в `run-*/size.json`, вони не є heap.
Minimum-free у цьому стенді охоплює час від boot, тому його не слід
безпосередньо прирівнювати до локального монітора Stage 1.
Controls/no-refill додатково резервують 196608 bytes PSRAM для snapshots;
їхню пам’ять не можна приписувати незміненому classifier.

`run-07`: повна модель успішно працює з резервом 524288 bytes, used
{next(x['used'] for x in small['memory'] if x['event']=='allocated')} bytes;
повні виходи bit-exact: {small['numerical']['all_outputs_bit_exact_to_correct_input_desktop']}.
Вивільнений щодо 6 MiB резерв — 5767168 bytes (арифметична різниця).
Це працездатний приклад, не доведений мінімум. Весь used arena перевищує
largest contiguous internal heap block 286720 bytes, зафіксований у baseline;
просто перенести ту саму суцільну arena у SRAM у цьому стані не можна.
Розділення persistent/activation/scratch та cache tiling можуть змінити
ситуацію, але таких реалізацій і вимірювань тут немає.

## Порівняння незмінних форматів

Числова відстань до FP32 обчислена **лише на ПК** на шести тих самих float
patches; вона не є точністю розмітки. Device/PC — порівняння кожного формату
з відповідним desktop integer runtime. Для INT8 на платі по 12 Invoke
(6 звуків × 2 повтори). Усі моделі зберігають 522 виходи.

| Формат | Model Flash bytes | PC max abs до FP32 | PC top-1 до FP32 | Device PSRAM Invoke / kernel sum, s | Device arena used | Test app BIN bytes | Device/PC REF max LSB |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
{format_table}

Model bytes — фактичний розмір незмінного `.tflite`, а не загальна Flash
прошивки. App BIN включає код стенда і відповідні inputs; кількість inputs
різна, тому його різницю не слід тлумачити як чисту різницю runtime.
FP32/FP16 device Flash/SRAM/PSRAM не вимірювалися. Desktop timings у JSON
одержано з діагностичним preserve-all-tensors і навантаженням інших процесів;
вони не використовуються як прогноз апаратної швидкості.
Для PTQ та QAT повні виходи Micro збігаються з desktop **BUILTIN_REF**:
max LSB 0, top-1 agreement 100% у кожній серії. Окрема перевірка
`run-05/desktop-path-comparison.json` і `run-06/desktop-path-comparison.json`
показує відмінність від desktop optimized builtin до 1 LSB (PTQ) та 4 LSB
(QAT) на кінцевому виході, при top-1 agreement 100%. Перший відмінний вузол
на desktop — FullyConnected: до 1 LSB до Logistic. Після нелінійності
змінюється масштаб різниці. Це підтверджена відмінність двох desktop paths,
а не підтверджений дефект ESP-NN; конкретну арифметичну причину цієї
відмінності (наприклад, порядок rounding) окремим scalar-тестом не доведено.
Ніякої допустимої production-похибки чи нових порогів не встановлювали.
Розбіжності з FP32 не усуваються збігом PC/device. На малому smoke-наборі
не можна робити висновок про загальну якість усіх 522 категорій.
QAT — уже наявний навчений артефакт з власними вагами: його відстань до
Extended FP32 не слід приписувати виключно округленню під час квантування.
У Stage 2 жодного навчання або зміни цих ваг не виконано.

### INT8 у внутрішній SRAM

Окремі `run-10` / `run-11` виконують ті самі незмінні моделі й ті самі
вхідні байти, але arena виділено через MALLOC_CAP_INTERNAL, 262144 bytes.
На платі підтверджено, що arena не належить external RAM. Ваги та input
payload залишаються у Flash. По 12 Invoke для кожного формату.

| Формат / arena placement | Reserved bytes | Used bytes | Invoke, ms | Kernel sum, ms | Device/PC REF max LSB |
| --- | ---: | ---: | ---: | ---: | ---: |
{placement_table}

Це порівняння двох виміряних конфігурацій; одночасно змінено placement
і резерв arena (6 MiB → 256 KiB), тому різницю не названо чистим ефектом
одного параметра. Показано, що ці INT8 артефакти фактично вміщуються у
внутрішній SRAM поточного стенда. Inference з готового patch не включає
frontend, buffering, scheduling та повний live-застосунок. Апаратний
latency smoke benchmark не підтверджує якість усіх класів або повну
придатність до безперервної загальної класифікації.

Покриття операторів у фактично виконаних моделях: PTQ INT8 — 31 вузол,
6 типів (RESHAPE, CONV_2D, DEPTHWISE_CONV_2D, MEAN, FULLY_CONNECTED,
LOGISTIC); INT16×8 та QAT INT8 — 34 вузли, ті самі типи плюс SHAPE,
STRIDED_SLICE, PACK. Усі виконані без заміни виходів. FP16 має 56 додаткових
DEQUANTIZE вузлів у desktop графі; сумісність цього FP16 експорту з Micro
на платі не підтверджувалася.

## Альтернативні runtime та межі сумісності

Перевірено офіційні джерела 14.12.2026; immutable upstream commits і
знімки документації — `source-review/upstream-revisions.json` та manifest.

- **TFLite Micro / esp-tflite-micro:** підтримка потрібних integer operators
  підтверджена збіркою й виконанням цієї моделі. Micro має окремий allocator,
  статичний resolver і kernels; desktop TFLite — іншу реалізацію runtime.
  Назва «reference» сама по собі не замінює контроль однакових фактичних
  входів. ESP-NN є набором kernels, інтегрованим у цей порт, а не окремим
  loader/runtime. [Офіційний порт](https://github.com/espressif/esp-tflite-micro),
  [ESP-NN](https://github.com/espressif/esp-nn).
- **ESP-DL:** офіційна підтримка ESP32-S3 та w8a8, w16a16, w8a16.
  w8a16 підтримується з v3.3.11 для Conv/Gemm/MatMul зі статичними вагами;
  depthwise та інші оператори використовують INT16 fallback. Інтерфейс
  operators орієнтований на ONNX; `.espdl` та правила квантування відмінні.
  Це сумісність із чипом, а не доведена сумісність чинного TFLite артефакту.
  Семантичні відповідники основних вузлів — Conv/grouped Conv, ReduceMean,
  Gemm та Sigmoid; структурні SHAPE/STRIDED_SLICE/PACK потребують окремого
  lowering або constant folding, якого тут не перевіряли. ESP32-S3 ESP-DL
  використовує per-tensor квантування та round-half-up; це відрізняється
  від чинних per-channel scales TFLite згорток. Пам’ять і швидкість такої
  конверсії не виміряно.
  [Правила експорту](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html),
  [оператори](https://github.com/espressif/esp-dl/blob/e7eba2388d892a71d99c2c9baf3d8e5dbac0cf1a/operator_support_state.md).
- **CMSIS-NN:** має INT16 kernels для Arm Cortex-M, не Xtensa ESP32-S3;
  не є готовою прискореною альтернативою на цій платі.
  [Офіційний опис](https://github.com/ARM-software/CMSIS-NN).
- **Upstream TFLM:** сумісна база для портів, але не знайдено підстав
  приписувати іншому checkout автоматичне INT16 PIE-прискорення цієї моделі.
  Окрему заміну залежностей не проводили.
  [Upstream](https://github.com/tensorflow/tflite-micro).

## Підтверджене, гіпотези та невиміряне

Підтверджено: dominant reference Conv2D, зміна input buffer під час Invoke,
відновлення PC/device відповідності після refill, незалежні operator
controls, повтори, працездатна 512 KiB arena, hardware результати INT8.
Не підтверджено дефект конкретного integer математичного kernel у цих тестах.

**Гіпотези для наступної окремої роботи:** PIE INT16 kernels, cache tiling,
інший placement ваг/активацій і поділ arena можуть прискорити INT16;
ESP-DL може дати кращий компроміс. Величина прискорення, реальна latency
ESP-DL, повна сумісність усіх 522 виходів після конверсії та numerical
еквівалентність не виміряні. Не наведено теоретичних чисел замість вимірювань.
Не досліджено довготривалу стабільність, енергію, температуру чи аудіотракт.
Збереження window 0,975 с / hop 0,5 с / 16 kHz / 96×64 / patch hop 48
не доводить real-time: поточний INT16 runtime залишається непридатним за latency.

## Відтворення, перевірки та артефакти

Кроки — [README.uk.md](README.uk.md). 146 tests репозиторію PASS,
8 Stage 2 + 7 Stage 1 + 6 попередніх collector tests PASS; build,
ELF SHA та physical flash/capture для завершених серій перевірені.
Git scope/diff/cached diff та whitespace — `validation.json`.
Усі дані вимірювань — `run-*/results.json`; per-node часи збережено повністю.
Критичні великі артефакти виключено зі звичайного Git; шляхи, розміри,
SHA-256, призначення, відновлення й статус backup — `evidence-manifest.json`.
Незалежна зовнішня резервна копія не підтверджена.
Перед Stage 2 прочитано Flash до `pre-stage2-flash.bin`, SHA-256
`007193f88e732f3fa6b749920af6a7ea3f6113d4aecd9f57679e709165723023`.
Після дослідження на платі залишено діагностичну прошивку `run-07`
(незмінна INT16×8 модель, 512 KiB arena, refill кожного Invoke).
Push не виконувався.
'''
    (HERE/'REPORT.uk.md').write_text(report,encoding='utf-8',newline='\n')

if __name__=='__main__': main()
