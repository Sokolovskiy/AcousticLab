"""Generate the Ukrainian report from measured artifacts and test results."""
import csv
import json
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.models.manager import sha256

OUT = ROOT / "reports/yamnet_extended"
LAB = ROOT / "research/yamnet_extended"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def percent(value):
    return f"{100*value:.4f}%"


def main():
    metadata = read(LAB / "models/model_metadata.json")
    preparation = read(LAB / "datasets/preparation.json")
    original = read(OUT / "original_results.json")
    drone = read(OUT / "drone_results.json")
    training = read(OUT / "training.json")
    reproduction = read(OUT / "reproduction/results.json")
    tests = ET.parse(OUT / "pytest.xml").getroot().find("testsuite").attrib
    with (OUT / "original_per_class.csv").open(encoding="utf-8", newline="") as handle:
        per_class = list(csv.DictReader(handle))
    grouped = {name: {int(row["index"]): row for row in per_class if row["model"] == name}
        for name in original["models"]}
    regressions = []
    counts = {}
    for candidate, baseline in (("fp32", "original_fp32"), ("int8", "original_fp32"), ("int8", "improved_int8")):
        pair = candidate + "_vs_" + baseline
        counts[pair] = dict(precision=0, recall=0, f1=0)
        for index, row in grouped[candidate].items():
            previous = grouped[baseline][index]
            changes = {metric: float(row[metric])-float(previous[metric]) for metric in ("precision", "recall", "f1")}
            for metric, delta in changes.items():
                counts[pair][metric] += delta < -1e-12
            if any(delta < -1e-12 for delta in changes.values()):
                regressions.append(dict(candidate=candidate, baseline=baseline, index=index,
                    mid=row["mid"], name=row["name"], support=int(row["support"]), delta=changes,
                    candidate_metrics={m: float(row[m]) for m in changes},
                    baseline_metrics={m: float(previous[m]) for m in changes}))
    (OUT / "regressions_all_comparisons.json").write_text(json.dumps(regressions, indent=2, ensure_ascii=False), encoding="utf-8")
    metrics_rows = []
    for key, title in (("original_fp32", "Original FP32, повторний інференс"), ("improved_int8", "Improved INT8, заморожені оцінки"),
                       ("fp32", "Extended FP32"), ("int8", "Extended INT8")):
        row = original["models"][key]
        metrics_rows.append(f"| {title} | {row['threshold']} | {percent(row['micro']['precision'])} | {percent(row['micro']['recall'])} | {percent(row['micro']['f1'])} | {percent(row['macro']['f1'])} |")
    drone_rows = []
    export_rows = []
    for precision, entry in metadata["exports"].items():
        row = drone[precision]
        drone_rows.append(f"| {precision.upper()} | {row['threshold']} | {percent(row['validation']['f1'])} | {percent(row['test']['precision'])} | {percent(row['test']['recall'])} | {percent(row['test']['f1'])} | {percent(row['test']['ap'])} |")
        timing = entry["pc_patch_inference_ms"]
        export_rows.append(f"| {precision.upper()} | {entry['bytes']:,} | {entry['bytes']/1e6:.6f} | {entry['float_tensors']} | {timing['mean']:.3f} / {timing['p95']:.3f} |")
    regression_rows = [f"| {pair} | {c['precision']} | {c['recall']} | {c['f1']} |" for pair, c in counts.items()]
    worst = sorted((r for r in regressions if r["candidate"] == "int8" and r["baseline"] == "improved_int8"), key=lambda r: r["delta"]["f1"])[:10]
    worst_rows = [f"| {r['index']} | {r['name']} | {percent(r['baseline_metrics']['f1'])} | {percent(r['candidate_metrics']['f1'])} | {100*r['delta']['f1']:+.3f} |" for r in worst]
    source_hashes = {str(path.relative_to(ROOT)): sha256(path) for path in [
        LAB / "scripts/run_experiment.py", LAB / "scripts/verify_reproduction.py", LAB / "configs/experiment.json",
        ROOT / "src/models/yamnet_extended.py", ROOT / "src/research.py", ROOT / "scripts/yamnet_equalization.py",
        ROOT / "scripts/prepare_yamnet.py"]}
    (OUT / "reproduction_sources.json").write_text(json.dumps(source_hashes, indent=2), encoding="utf-8")
    f = original["models"]["fp32"]
    q = original["models"]["int8"]
    improved = original["models"]["improved_int8"]
    report = f"""# REPORT — розширення YAMNet класом Drone

Дата: 11 грудня 2026 року. Реалізовано й виконано пілотний офлайн-експеримент із **однією моделлю, одним backbone і 522 sigmoid-виходами**. Обидва TFLite-експорти створено. **Extended FP32 зберігає початкові категорії; Extended INT8 має регресії й не замінює чинний Improved INT8. Якість Drone недостатня для твердження про готовий детектор.** Незалежність Drone-тесту за первинними сесіями не підтверджена.

## Фактично реалізовано

- Аудит наявної архітектури, даних, квантування й попередніх звітів: [AUDIT.md](AUDIT.md).
- Відтворювана підготовка реальних WAV із перевіркою цілісності, діапазону PCM, SHA256, декодованих дублікатів, split та статистик.
- Заморожений transfer learning із YAMNet FP32, навчена лише нова колонка Drone; карта з індексом 521 і власним ID `custom:drone`.
- FP32 та integer-only INT8 TFLite; метадані, хеші, форми, scale/zero point, оператори й вимірювання на ПК.
- Повний повторний інференс на наявному тесті старих класів; усі per-class метрики та регресії збережено.
- Вибір моделей у наявному Model Manager, одна динамічна панель, офлайн-порівняння, підтримка часткової розмітки `known_mids`.
- Повторне навчання в окремій директорії та повний автоматичний набір тестів.

## Архітектура та незмінність ваг

Audio → наявний mono16k Log-Mel → один MobileNetV1 backbone → embedding1024 → Dense522 → independent sigmoid. Перші 521 колонка та bias копіюються точно; нова колонка додає **1025 параметрів**. Загалом Keras count_params: **{metadata['parameters']:,}**, включно зі станами BatchNorm; це не вимірювання Flash або tensor arena. Новий Dense обчислює всі класи одним вихідним тензором. Після навчання окремий sklearn-класифікатор для інференсу не завантажується.

Backbone FP32 та старий classifier не тренувалися. Максимальна різниця Keras old/extended на нових реальних патчах: {drone['keras_original_outputs_max_abs_error']:.9g}. Для INT8 алгебраїчно згорнуто BN й вирівняно канали; масиви ваг цього графа змінюються, але помилка FP32-функції до PTQ на 12 train-перевірках становить не більше {metadata['equalization_max_abs_error']:.9g}. Точна FP32-рівність не переноситься на INT8.

Метод спирається на [TensorFlow transfer learning із YAMNet](https://www.tensorflow.org/tutorials/audio/transfer_learning_audio) та [офіційну документацію](https://www.tensorflow.org/hub/tutorials/yamnet). На відміну від звичайного перенавчання нового набору класів тут збережено старий sigmoid-classifier й додано одну колонку.

## Джерела й дані

Використано [Svanström Drone-detection-dataset](https://github.com/DroneDetectionThesis/Drone-detection-dataset), immutable commit `442d0c6750708cc221636f7a1fd31cbd8cb0aeb8`, [CC0-1.0](https://github.com/DroneDetectionThesis/Drone-detection-dataset/blob/442d0c6750708cc221636f7a1fd31cbd8cb0aeb8/LICENSE). Завантажено 90 реальних WAV; **BACKGROUND_019 — точний дублікат BACKGROUND_010**, вилучений до навчання. Залишилося **{preparation['records']} записів / {preparation['seconds']:.3f} с**: 30 Drone, 30 Helicopter, 29 Background. Оригінали 44.1 kHz; фактичні channels і duration кожного файла зафіксовані в manifest. Оброблені копії — mono16k FLOAT WAV; вони зберігаються окремо.

| Split | Drone | Helicopter | Background | Разом |
|---|---:|---:|---:|---:|
| train | 18 | 18 | 18 | 54 |
| validation | 6 | 6 | 6 | 18 |
| test | 6 | 6 | 5 | 17 |

Реєстр: [datasets_manifest.csv](../../research/yamnet_extended/datasets/datasets_manifest.csv). Усі 12 запитаних полів заповнено, checksum — SHA256 оригіналу; URL містить зафіксований commit і шлях WAV. [Причини виключення](../../research/yamnet_extended/datasets/exclusions.json), [статистика](../../research/yamnet_extended/datasets/preparation.json), [огляд інших джерел та ліцензій](../../research/yamnet_extended/datasets/SOURCES.md). Великі сирі набори в Git не додаються.

Розділення детерміноване за вихідним файлом; патчі одного файла не перетинають split. Точні й декодовані дублікати вилучені. ID довших первинних сесій невідомі, тому неможливо довести session-disjointness; це суттєве відкрите обмеження, а не підтверджена незалежна оцінка. Неточні дублікати/суміжні відрізки також потребують окремого аудиту. Відсутні 521 мітки не використовуються як негативи. Новий класифікатор спирається лише на заявлені source-категорії Drone/Background/Helicopter; можливі помилки й неповнота такої розмітки не виключені.

## Навчання та результати Drone

Seed {training['seed']}; {training['train_patches']} train-патчів. L2 logistic regression, balanced class weights, lbfgs, max_iter2000, tol1e-8. C обрано серед 0.01/0.1/1 на validation; при рівності — найменше C. Обрано C={training['selected_C']}. Поріг обирається за validation clip-F1 із сітки 0.001–0.999; при рівності — найбільший. Оцінка файла — mean patch sigmoid. Патчі мають слабку розмітку всього кліпа.

| Модель | Drone-поріг | Val F1 | Test Precision | Test Recall | Test F1 | Test AP |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(drone_rows)}

У тесті лише шість Drone-позитивів: **2 TP, 4 FN, 0 FP** для обох моделей. Висока precision на такій малій вибірці не підтверджує низьку частоту хибних спрацьовувань у реальному використанні. Великий розрив validation/test показує слабку узагальнюваність/нестабільний вибір порога на малій вибірці. Test не використовувався для підбору C або порогів; після результату пороги не змінювалися. 0.085 на Drone не переносився. Деталі кожного файла: [drone_results.json](drone_results.json), масиви — `drone_scores.npz`.

## Збереження початкових категорій

Перевірено **{original['recordings']} відео / {original['windows']} вікон**, 0.975 с / hop0.5 / 48 kHz. Повторно прочитано ті самі аудіофайли з перевіркою їхніх SHA256 і часових інтервалів. Кількісні метрики нижче стосуються **{original['annotated_classes']} розмічених категорій**, числова близькість — усіх 521 старих виходів. Drone тут не оцінювався й не вважався відсутнім.

| Модель | Старий поріг | Precision micro | Recall micro | F1 micro | F1 macro |
|---|---:|---:|---:|---:|---:|
{chr(10).join(metrics_rows)}

Попередньо опубліковані значення: FP32 44.04%, Improved INT8 40.84%. Повторний FP32 forward використовує спільний numpy frontend і поточний CPU runtime; максимальна відмінність від попереднього кешу {original['reference_vs_cached_max_abs_error']:.9g}. Тут наведені фактичні перераховані числа, а обидва FP32 порівнюються на однакових mel-патчах. Improved INT8 використовує незмінні scores попереднього повного тесту.

Extended FP32: micro/macro/per-class Precision/Recall/F1 збігаються з повторним Original FP32; Top1 збіг **{percent(f['top1_agreement'])}**; MAE **{f['original_outputs_mae']:.9g}**, max error **{f['original_outputs_max_abs_error']:.9g}**. Це числова еквівалентність у перевіреному допуску, не побітова рівність TFLite й TensorFlow.

Extended INT8: micro-F1 нижчий за Improved на **{100*(improved['micro']['f1']-q['micro']['f1']):.4f} в.п.**, за FP32 на **{100*(f['micro']['f1']-q['micro']['f1']):.4f} в.п.**; MAE до Original FP32 **{q['original_outputs_mae']:.9g}**, max error **{q['original_outputs_max_abs_error']:.9g}**, Top1 збіг **{percent(q['top1_agreement'])}**. Малий середній MAE не приховує дуже великих окремих помилок.

Пороги початкових категорій 0.049/0.085 успадковані з попереднього frozen протоколу для перевірки при незмінному порозі; вони не оптимізовані на цьому тесті й не оголошені оптимальними для нового INT8. Усі результати й пороги нової моделі зафіксовані до читання цього тесту в [frozen.json](frozen.json).

## Регресії за категоріями

| Порівняння | Precision погіршився | Recall погіршився | F1 погіршився |
|---|---:|---:|---:|
{chr(10).join(regression_rows)}

Найбільші F1-погіршення нового INT8 відносно Improved INT8:

| Індекс | Категорія | Improved F1 | Extended F1 | Δ, в.п. |
|---|---|---:|---:|---:|
{chr(10).join(worst_rows)}

Повний список усіх погіршень Precision/Recall/F1, включно з випадками покращення іншої метрики: [regressions_all_comparisons.json](regressions_all_comparisons.json). Метрики кожної з 103 категорій і всіх чотирьох порівнюваних моделей: [original_per_class.csv](original_per_class.csv). [Підсумки](original_results.json), усі 521-вектори — `original_scores.npz`. Погіршення не усувалися підбором за test.

## Експорт, квантування й ПК

| Експорт | Розмір, байтів | MB | Float-тензори | Mean / P95, мс на patch |
|---|---:|---:|---:|---:|
{chr(10).join(export_rows)}

PC timing: 2 TFLite threads, builtin CPU kernels без default delegates, три прогріви +30 вимірювань, один реальний patch, без frontend/GUI. Це не повний end-to-end benchmark і не прогноз ESP32. Original Improved INT8: 4 044 176 байтів, новий INT8 більший на 1024 байти. Вхід `[1,96,64]`, вихід `[1,522]`; dtype FP32 або INT8 відповідно. Оператори обох експортів: CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, LOGISTIC, MEAN, RESHAPE. Імена операторів не доводять підтримку конкретною збіркою TFLM.

INT8: calibration1080 реальних train-патчів, observer200 train-патчів; validation/test для PTQ не використовувалися. Logit scale1/16 і range[-8,7.9375] повторно використовують наявний bounded-logit рецепт. Вхід scale={metadata['exports']['int8']['input_quantization'][0]:.10g}, zero={metadata['exports']['int8']['input_quantization'][1]}; вихід scale1/256, zero−128. Bias/службові тензори INT32; neural activations/weights INT8; float frontend знаходиться поза графом.

На 89 нових записах FP32/INT8 all-output MAE={drone['fp32_int8_all_outputs']['mae']:.9g}, max={drone['fp32_int8_all_outputs']['max_abs_error']:.9g}. Окремий перший технічний INT8-експорт зупинився на старій перевірці розмірності521; функцію параметризовано й конвертацію успішно повторено. Це не зміна параметрів за результатами test; лог першої спроби збережений у `attempt-1.log`.

Артефакти: [FP32 TFLite](../../research/yamnet_extended/models/yamnet_extended_fp32.tflite), [INT8 TFLite](../../research/yamnet_extended/models/yamnet_extended_int8.tflite), [карта522](../../research/yamnet_extended/models/yamnet_extended_class_map.csv), [model_metadata.json](../../research/yamnet_extended/models/model_metadata.json). Метадані містять повні SHA256, quantization, dtype, shapes, versions і вимірювання. ESP32-S3 N16R8 фізично не тестувався: немає вимірювань RAM, tensor arena, latency, живлення чи підтвердження TFLM/ESP-NN.

## Інтеграція та автоматичні перевірки

Чинний Improved INT8 збережено default; контрольні H5/TFLite/PT hashes до й після збігаються: [control_integrity.json](control_integrity.json). Model Manager пропонує Original FP32, Improved INT8, EfficientAT MN04 FP32 і два Extended; панелі/Classes/Input Mels/Benchmark/Evaluation повторно використовуються. Захоплення для Extended заблоковане. `Compare offline models…` працює через існуючу Evaluation на однакових файлах; кількість класів береться з карти.

Реально виконано порівняння **всіх п'яти моделей** на чотирьох однакових фрагментах старого тесту з явно відомими 103 мітками. [Результати](offline_comparison/results.json), [походження PCM](offline_comparison/provenance.json). Це integration smoke, не окрема оцінка загальної якості EfficientAT. `known_mids` маскує неперевірені класи; Drone не перетворюється на негатив через відсутність мітки. Legacy annotations без `known_mids` оголошують розмітку повною; це явно зазначено в UI і документації.

Повторне навчання: **kernel/bias побітово однакові = {reproduction['kernel_and_bias_bitwise_equal']}**, вибрані C/поріг та training configuration також збігаються: [reproduction/results.json](reproduction/results.json). Це перевірка відтворення навчання; дві окремі TFLite-конвертації на побітову рівність не порівнювалися.

Повний pytest: **{tests['tests']} тестів, failures={tests['failures']}, errors={tests['errors']}, skipped={tests['skipped']}**, {float(tests['time']):.2f} с. [Протокол](pytest.txt), [JUnit](pytest.xml). Усі попередні тести включені. Перевірені actual bundle loading, tensor count/dtype, старі IDs, checksum tampering, preprocessing, детермінований split, train/test disjointness, повторне навчання, числова еквівалентність старих FP32 виходів, offline partial-label semantics та Qt selection. Попередження залежностей збережені в протоколі; pip check: No broken requirements found.

## Відтворення й обмеження

Python {metadata['python']}, TensorFlow {metadata['tensorflow']}, Windows x64 CPU; повний [freeze залежностей](dependencies.txt). Конфігурація: [experiment.json](../../research/yamnet_extended/configs/experiment.json), хеші фінальних файлів для відтворення: [reproduction_sources.json](reproduction_sources.json). Вихідна папка не є Git checkout; експеримент ізольовано директорією. Вимоги: наявні контрольні ваги й локальний frozen AudioSet Strong test.

```powershell
.\\.venv\\Scripts\\python.exe research/yamnet_extended/scripts/run_experiment.py
.\\.venv\\Scripts\\python.exe research/yamnet_extended/scripts/verify_reproduction.py
.\\.venv\\Scripts\\python.exe research/yamnet_extended/scripts/compare_offline.py
.\\.venv\\Scripts\\python.exe -m pytest -q --junitxml=reports/yamnet_extended/pytest.xml
.\\.venv\\Scripts\\python.exe research/yamnet_extended/scripts/summarize.py
```

Не завершені незалежна session-disjoint оцінка Drone, аудит близьких дублікатів, широка акустична різноманітність і фізичні вимірювання ESP32. Часткова розмітка старого тесту обмежує висновки 103 класами. Новий INT8-калібрувальний набір вузький, що може спричиняти регресії старих класів. Модель не замінена й до застосування поза офлайн-лабораторією не рекомендована.

Наступні дослідження: отримати дані з первинними session IDs та однозначними ліцензіями, розділити за сесіями/апаратами/умовами; розширити явні негативи й перевірити співіснування подій; повторно навчити та обирати пороги лише за новою валідацією, зберігши новий незалежний test; для INT8 забезпечити різноманітну train-калібровку й порівняти регресії за класами; лише після прийнятної якості виміряти повний inference pipeline на ESP32-S3 N16R8.
"""
    (OUT / "REPORT.md").write_text(report, encoding="utf-8")
    print("Generated REPORT.md from actual measurements", flush=True)


if __name__ == "__main__":
    main()
