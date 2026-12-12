"""Render an evidence-bound Ukrainian comparison report without changing prior runs."""
import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAMES = ['Extended_FP32', 'Extended_PTQ_INT8', 'Extended_FP16', 'Extended_INT16x8', 'Extended_QAT_INT8']
TITLES = dict(Extended_FP32='Extended FP32', Extended_PTQ_INT8='Extended PTQ INT8',
              Extended_FP16='Extended FP16', Extended_INT16x8='Extended INT16×8', Extended_QAT_INT8='Extended QAT-trained INT8')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--output', default='REPORT.uk.md')
    args = parser.parse_args()
    assert args.run_name not in ('.', '..') and Path(args.run_name).name == args.run_name
    assert Path(args.output).name == args.output
    target = HERE / args.output
    assert not target.exists()
    run = HERE / 'runs' / args.run_name
    link = 'runs/' + args.run_name
    verify = read(run / 'verification.json')
    assert verify['passed']
    for relative, value in verify['evidence_sha256'].items():
        assert digest(run / relative) == value, relative
    plan = read(run / 'plan.json')
    audits = read(run / 'graph-audit.json')
    evaluation = read(run / 'evaluation.json')
    benchmark = read(run / 'benchmark.json')['models']
    training = read(run / 'training-result.json')
    history = read(run / 'training-history.json')
    integrity = read(run / 'integrity-result.json')
    recon = read(run / 'reconstruction.json')
    micro = read(run / 'micro-audit.json')
    host = json.loads((HERE / 'host.json').read_text(encoding='utf-8-sig'))
    paths = read(run / 'model-paths.json')
    manifest_path = run / 'artifact_manifest.json'
    assert not manifest_path.exists()
    manifest = dict(status='EXPERIMENTAL_OFFLINE_ONLY', automatic_registration=False,
        hardware_validated=False, classes=522, drone_index=521,
        class_map='yamnet_extended_class_map.csv', class_map_sha256=digest(run / 'yamnet_extended_class_map.csv'),
        frontend='src.models.yamnet.patches', window_seconds=.975, hop_seconds=.5,
        thresholds_policy='No thresholds modified or newly tuned; original .781/.768 Drone diagnostics only',
        exports={name: dict(path=paths[name], sha256=audits[name]['sha256'], bytes=audits[name]['bytes'],
            input=audits[name]['io']['input'], output=audits[name]['io']['output'],
            training_performed=name == 'Extended_QAT_INT8',
            selected_optimizer_steps=training['selected_optimizer_steps'] if name == 'Extended_QAT_INT8' else 0)
            for name in NAMES[2:]},
        untrained_control='Extended-QAT-untrained-control.tflite; diagnostic only, not a trained candidate')
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = []
    def add(text=''):
        lines.append(text)
    def table(headers, rows):
        add('| ' + ' | '.join(headers) + ' |')
        add('|' + '|'.join('---' for _ in headers) + '|')
        for row in rows:
            add('| ' + ' | '.join(str(v) for v in row) + ' |')
        add()
    add('# YAMNet Extended: FP16, INT16×8 та навчений QAT INT8')
    add()
    add(f'Дата: 12 грудня 2026. Завершений запуск: `{args.run_name}`. Усі нові артефакти **експериментальні**, не зареєстровані й автоматично не підключаються. Апаратна сумісність з ESP32-S3 N16R8 **не перевірена**.')
    add()
    add('## Результат і незмінний контракт')
    add()
    add('Створено три окремі TFLite-файли: FP16, INT16×8 та **реально навчений** QAT INT8. Усі мають один mel-вхід `[1,96,64]` та один вихід `[1,522]`, independent sigmoid. Карта класів поелементно зберігає назви, MID, індекси й порядок початкових 521 категорій; останній клас — `521,custom:drone,Drone`. Карта скопійована побайтово. Drone походить із наявної навченої колонки, не є заглушкою.')
    add()
    add(f'FP32 Keras-граф відновлено з оригінальних Google ваг та `drone_column.npz`, без повторного навчання Drone. До QAT його звірено з фактичним Extended FP32 на {recon["patches"]} train-патчах: max error **{recon["max_abs"]:.8g}**. Додаткова перевірка на всіх оцінених вікнах вимагає max error <1e-4. Початкові 521 Dense-колонки та Drone-колонку перевірено на точну рівність до експорту.')
    add()
    add('Усі моделі отримують **ідентичні** mel-патчі через чинний `src.models.yamnet.patches`; frontend не замінено офіційним TF-варіантом із попереднього досліду. Збережено resample, magnitude log-mel, 96×64, внутрішній patch hop 48 frames, зовнішнє вікно 0,975 с і hop 0,5 с. Усереднення scores вікон використовується лише для покліпової оцінки. Пороги не підбирались і не змінювались; snapshot налаштувань міститься в plan.json.')
    add()
    add(f'Захищений знімок охопив **{integrity["files"]} файлів**: наявні моделі, source/vendor, звіти, попередні Extended/Drone та quantization/QAT досліди, залежності попередніх дослідів і налаштування застосунку. Після запуску: `unchanged={integrity["unchanged"]}`, змінених шляхів: {len(integrity["changed_paths"])}. Незалежний verifier повторно перевірив {verify["protected_rechecked"]} релевантних файлів. Перезапису наявних моделей немає.')
    add()
    add('## Походження та повторне використання попередніх досліджень')
    add()
    add('Використано recipe конвертації FP16/16×8 та graph audit із [досліду форматів 521-класного YAMNet](../quantization_formats_20261212/REPORT.uk.md), робочий стек TF-MOT 0.7.5 і виправлене явне виключення BatchNorm з оптимізатора з [побутового QAT-пілота](../qat_household_20261212/REPORT.uk.md). Ваги його 521-класної QAT-моделі не переносились. Дані й розділення успадковано явно, а frontend залишено Extended.')
    add()
    add(f'Стек: TensorFlow **{plan["environment"]["tensorflow"]}**, TF-MOT **{plan["environment"]["tfmot"]}**, Python 3.11, Windows x64, builtin CPU kernels, **2 потоки**, default delegates/XNNPACK вимкнено, oneDNN вимкнено. Детерміновані TF-операції та seed 20261212. [Базові залежності](dependencies.txt), [повний план]({link}/plan.json). Нові залежності в робоче середовище не встановлювалися.')
    add()
    if (run / 'recovery-lineage.json').exists():
        add('Навчання завершилося в `extended-03`, але запис Drone-метаданих після успішного експорту натрапив на `SymbolicTensor` у TF-MOT. Виправлено читання optimizer-tracked variable; у новий `extended-04` побайтово скопійовано експорти та checkpoint, перевірено всі trainable arrays і незмінність BN, і лише тоді вперше обчислено test/guard. Adam не продовжувався, повторний вибір за test не виконувався. [recovery-lineage.json]('+link+'/recovery-lineage.json) містить хеші вихідних і скопійованих артефактів; оригінальний навчальний скрипт і traceback збережені. Основний скрипт уже містить виправлення для повного відтворення.')
        add()
    add('## Розмір і швидкість на ПК')
    add()
    add('Фактичні байти FlatBuffer; MiB = 1 048 576 байтів. Послідовний benchmark після навчання й оцінки: 10 warm-up та 100 вимірювань на один збережений реальний patch. Час включає quantize/dequantize I/O, set/invoke/get; виключає frontend, завантаження й allocation. Це вимірювання конкретного ПК, без висновків про MCU.')
    add()
    table(['Модель', 'Байти', 'MiB', 'Медіана, мс', 'p95, мс'], [
        [TITLES[n], audits[n]['bytes'], f"{audits[n]['bytes']/1048576:.3f}",
         f"{benchmark[n]['median_ms']:.3f}", f"{benchmark[n]['p95_ms']:.3f}"] for n in NAMES])
    add(f'FP16 зменшує файл на {100*(1-audits["Extended_FP16"]["bytes"]/audits["Extended_FP32"]["bytes"]):.2f}% проти FP32. Зменшення файла не гарантує прискорення чи зменшення RAM. [Сирі timings]({link}/benchmark.json), [точний benchmark-input]({link}/benchmark-input.npy). Host: **{host["Name"].strip()}**, {host["NumberOfCores"]} ядер / {host["NumberOfLogicalProcessors"]} логічних процесорів, Windows x64. [Опис ПК](host.json).')
    add()
    add(f'У цьому вимірюванні медіана INT16×8 у **{benchmark["Extended_INT16x8"]["median_ms"]/benchmark["Extended_PTQ_INT8"]["median_ms"]:.2f} раза** вища за PTQ INT8. FP16 близький за часом до FP32. Незначні відмінності між двома INT8-графами не встановлюють стабільної переваги: це один host run із помітною варіативністю p95, без оцінки енергії чи MCU kernels.')
    add()
    add('## Типи тензорів, оператори та версії')
    add()
    table(['Модель', 'Вхід → вихід', 'Усі типи тензорів', 'Оператори (кількість)'], [
        [TITLES[n], audits[n]['io']['input']['dtype']+' → '+audits[n]['io']['output']['dtype'],
         ', '.join(f'{k}×{v}' for k,v in audits[n]['tensor_type_counts'].items()),
         ', '.join(f'{k}×{v}' for k,v in audits[n]['operator_counts'].items())] for n in NAMES])
    for n in NAMES:
        versions = sorted({(r['name'], r['version']) for r in audits[n]['operator_signatures']})
        add(f'- **{TITLES[n]}**: ' + ', '.join(f'{op} v{version}' for op,version in versions) + '.')
    add()
    add('FP16 означає зберігання ваг у FLOAT16 з деквантуванням у FLOAT32; активації й CPU compute залишаються FLOAT32. INT16×8 — INT8 weights, INT16 activations та INT64 biases. Обидва INT8-види мають integer-only графи. У нових integer-експортах FLOAT fallback відхиляється автоматично. Усі фактичні I/O scales/zero-points, форми, SHA256 та типові operator signatures наведено в [graph-audit.json]('+link+'/graph-audit.json). Конвертація, AllocateTensors і Invoke на ПК перевірені для всіх файлів.')
    add()
    add('## Статичні вимоги до пам’яті')
    add()
    table(['Модель', 'Constant payload, B', 'Найбільший nonconstant, B', 'Сума nonconstant, B', 'Conv/Dense MAC/patch'], [
        [TITLES[n], audits[n]['constant_bytes'], audits[n]['largest_nonconstant_tensor_bytes'],
         audits[n]['sum_nonconstant_tensor_bytes'], audits[n]['conv_dense_macs_per_patch']] for n in NAMES])
    add('Це облік логічних тензорів FlatBuffer, **не вимірювання пікової RAM, tensor arena чи PSRAM**. Сума не враховує lifetime reuse, aliasing/alignment, scratch, runtime metadata, стек, frontend та firmware. У FP16 до nonconstant входять результати деквантування ваг: найбільший із них не є активацією. На CPU FP16 не обов’язково економить RAM. INT16 активації приблизно удвічі більші за INT8; INT64 biases також збільшують файл. Flash-файл та runtime arena — різні бюджети.')
    add()
    add('## Дані, навчання та межі оцінки')
    add()
    table(['Частина', 'Кліпи', 'Джерела', 'Вікна оцінки / train-патчі'], [
        [s, len(rows), len({r['src_file'] for r in rows}), evaluation[s]['windows'] if s in evaluation else
         ('540 train-патчів' if s == 'train' else '—')] for s, rows in plan['groups'].items()])
    add('ESC-50: train folds 1+2 для наявних 20 побутових категорій, validation fold 3, test fold 4; mapping зафіксовано раніше. Окремий FSD50K forgetting guard: до 60 джерел із різними uploader та додатковим покриттям непобутових MID, лише після вибору checkpoint. Plan зберігає шляхи, byte/decoded-PCM SHA256, source IDs, ліцензії та дозволені YAMNet labels. Відомі перетини між цими частинами за source/file/PCM відсутні. Поблизькі акустичні дублі чи спільні первинні сесії не виключені.')
    add()
    add('Це повторне використання вже досліджених локальних наборів, **не новий сліпий зовнішній тест**. Невідомий перетин із початковим AudioSet pretraining. ESC-50 має слабкі positive clip labels; незазначені класи не позначаються негативними. FSD50K annotations також можуть бути неповними. Тому Top-1/Top-5 — hit rate дозволених міток серед усіх 522 виходів, а не повна multilabel accuracy/precision/F1. Повної оцінки якості всіх 522 класів немає.')
    add()
    add('ESC-50: колекція CC BY-NC 3.0, [ліцензія та атрибуції pinned revision](https://github.com/karolpiczak/ESC-50/blob/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6/LICENSE). FSD50K — per-clip Freesound licenses у плані. Drone diagnostics — існуючі CC0-1.0 записи попереднього Extended-досліду. Нові аудіокопії не створено, аудіо не публікувалось.')
    add()
    add('## Якість загальної аудіокласифікації')
    add()
    for split in ('validation', 'test', 'forgetting_guard'):
        result = evaluation[split]
        add(f'### {split}: {result["clips"]} кліпів, {result["windows"]} вікон, {len(result["known_label_indices"])} розмічених індексів')
        add()
        table(['Модель', 'Top-1', 'Top-5', 'Top-1, %', 'Top-5, %'], [
            [TITLES.get(n,n), result['models'][n]['top1'], result['models'][n]['top5'],
             f"{100*result['models'][n]['top1_rate']:.2f}", f"{100*result['models'][n]['top5_rate']:.2f}"]
            for n in NAMES + ['QAT_untrained_control']])
    add('Ненавчений QAT-контроль отримує лише train-only range warmup, **0 optimizer steps**. Це діагностичний baseline, не готова модель. Покласові результати для всіх наборів збережені в evaluation.json.')
    add()
    add('### Вплив Drone на рейтинг загальних звуків')
    add()
    table(['Набір', 'Модель', 'Top-1 серед 522', 'Top-1 лише серед 521', 'Drone є Top-1'], [
        [s, TITLES[n], evaluation[s]['models'][n]['top1'],
         verify['ranking_diagnostics'][s][n]['top1_among_original_521'],
         verify['ranking_diagnostics'][s][n]['drone_is_top1']]
        for s in ('test', 'forgetting_guard') for n in NAMES])
    add('Рейтинг лише серед 521 — додаткова діагностика з тих самих scores, не зміна deployment-контракту. Основні метрики залишають усі 522 виходи. Drone може конкурувати з початковими класами навіть у FP32; тому результати 521-класного попереднього досліду не можна прямо прирівнювати до цього Extended-порівняння. Кількість Drone Top-1 на частково розмічених загальних кліпах не названа false-positive rate: відсутність Drone не була окремо перевірена.')
    add()
    add('Парна різниця Top-1 навченого QAT, процентні пункти. Bootstrap за source ID: 10 000 повторів, seed 20261212; вікна одного запису не вважаються незалежними спостереженнями.')
    add()
    table(['Набір', 'Порівняння з', 'Різниця, в.п.', '95% CI, в.п.'], [
        [s, TITLES.get(ref,ref), f"{100*d['delta']:+.2f}", f"[{100*d['ci95'][0]:+.2f}; {100*d['ci95'][1]:+.2f}]"]
        for s in ('test','forgetting_guard') for ref,d in evaluation[s]['models']['Extended_QAT_INT8']['paired_top1_delta'].items()])
    add('Навіть позитивний результат цього малого пілота не доводить покращення всіх AudioSet-категорій або відсутності forgetting. Відмінності recipe/даних між наявним Extended PTQ INT8 і новими кандидатами не дозволяють приписати весь ефект лише розрядності чи QAT.')
    add()
    qtest = evaluation['test']['models']['Extended_QAT_INT8']
    qguard = evaluation['forgetting_guard']['models']['Extended_QAT_INT8']
    add(f'Фактичний навчений QAT має Top-1 **{qtest["top1"]}/{evaluation["test"]["clips"]}** на побутовому test та **{qguard["top1"]}/{evaluation["forgetting_guard"]["clips"]}** на guard. Різниця з FP32: відповідно {100*qtest["paired_top1_delta"]["Extended_FP32"]["delta"]:+.2f} та {100*qguard["paired_top1_delta"]["Extended_FP32"]["delta"]:+.2f} в.п. Оцінювати ці числа слід разом із наведеними CI та покласовими регресіями, а не як підтвердження загального покращення.')
    add()
    add('## Числова відповідність Extended FP32')
    add()
    add('Порівняння на **всіх вікнах**, без приховування відхилень через clip averaging. MAE усереднюється по класах; Top-5 union MAE допомагає побачити похибки активних виходів. FP32 — числовий еталон, не ground truth.')
    add()
    for split in ('test', 'forgetting_guard', 'drone_diagnostic'):
        add(f'### {split}')
        add()
        table(['Модель', 'MAE 522', 'MAE 521', 'Max error 522', 'Top-1 agreement, %', 'Top-5 union MAE', 'Drone MAE / max'], [
            [TITLES[n], f"{evaluation[split]['models'][n]['numerical_window']['all_522']['all_classes_mae']:.7g}",
             f"{evaluation[split]['models'][n]['numerical_window']['original_521']['all_classes_mae']:.7g}",
             f"{evaluation[split]['models'][n]['numerical_window']['all_522']['max_abs_error']:.7g}",
             f"{100*evaluation[split]['models'][n]['numerical_window']['all_522']['top1_agreement']:.2f}",
             f"{evaluation[split]['models'][n]['numerical_window']['all_522']['top5_union_mae']:.7g}",
             f"{evaluation[split]['models'][n]['numerical_window']['drone']['mae']:.7g} / {evaluation[split]['models'][n]['numerical_window']['drone']['max_abs']:.7g}"] for n in NAMES])
    add('Clip-level відповідність, RMSE, p95 error, Top-5 overlap та reconstructed Keras/fake-quant controls збережені в [evaluation.json]('+link+'/evaluation.json). Сирі матриці всіх 522 scores для кожного кліпа та вікна — у NPZ поруч; вони дозволяють незалежний перерахунок.')
    add()
    add('## QAT: реальні зміни ваг')
    add()
    add(f'Проведено **{training["total_optimizer_steps"]} Adam optimizer steps** за 3 епохи. Вибрано епоху **{training["selected_epoch"]}**, що відповідає {training["selected_optimizer_steps"]} крокам, виключно за найменшим validation objective серед епох 1–3 (при рівності — раніша). Epoch 0 служить контролем і не претендує на статус trained. Test, forgetting guard і Drone diagnostic не використовуються для вибору.')
    add()
    add('Loss = `10 × BCE(Extended FP32 soft targets, QAT outputs)` по всіх **522** виходах + `0.1 × positive-bag NLL` лише для відомих початкових побутових міток. Batch — один вихідний кліп з усіма його вікнами. Adam learning rate `1e-5`, clipnorm `1`. Відсутні окрема Drone-ціль, Drone-аудіо в train, негативні мітки для невідомих класів чи новий поріг. Soft targets регуляризують збереження teacher, але не замінюють незалежну розмітку.')
    add()
    table(['Епоха', 'Optimizer steps', 'Train objective', 'Validation objective'], [
        [r['epoch'], r['optimizer_steps'], f"{r['train_objective']:.8f}" if 'train_objective' in r else '—',
         f"{r['validation_objective']:.8f}"] for r in history])
    changed = [r for r in training['weight_changes'] if r['changed_elements']]
    add(f'У вибраному checkpoint змінено **{len(changed)}/{training["trainable_tensors"]} trainable tensors**, {sum(r["changed_elements"] for r in changed):,} елементів. **Усі {training["bn_tensors"]} BN-тензорів збережені точно**: статистики та affine parameters заморожені й виключені з optimizer variable list. Fake-quant ranges є додатковим службовим станом, не доказом навчання самі по собі.')
    add()
    add(f'General QAT змінює shared backbone та голову, тому може змінювати Drone навіть без цільового навчання. У самій Drone-колонці max зміна kernel = **{training["drone_kernel_max_delta"]:.8g}**, зміна bias = **{training["drone_bias_delta"]:.8g}** через рівноправну distillation-ціль. Це задокументована зміна ваг, не незмінність FP32-масивів після QAT.')
    add()
    table(['Тензор', 'Змінених / усіх елементів', 'Max |Δ|', 'L2 Δ'], [
        [r['name'], f"{r['changed_elements']} / {r['elements']}", f"{r['max_abs_delta']:.8g}", f"{r['l2_delta']:.8g}"] for r in training['weight_changes']])
    add('До/після масиви збережені в `initial-trainable-weights.npz` і `selected-trainable-weights.npz`; SHA256 кожного тензора й checkpoint міститься в training-result.json. Всі три epoch checkpoints збережено. Це weight checkpoints, не повний Adam resume. Скрипт відтворює повний запуск із seed; точна побітова відповідність між версіями/платформами не гарантується. Навчений TFLite export є strict integer-only та окремо перевірений на реальному invoke.')
    add()
    add('## Збереження Drone: лише діагностика')
    add()
    diag = evaluation['drone_diagnostic']
    add(f'Після вибору QAT checkpoint використано {diag["clips"]} наявних original Extended test-кліпів ({diag["windows"]} вікон): Drone, Background, Helicopter. Ці дані вже використовувалися попереднім дослідом; відсутня доведена незалежність за parent sessions. Вони не дають незалежної сертифікації Drone і не використовувались для поточного навчання чи selection.')
    add()
    add('Показано confusion counts для **обох наявних** Drone-порогів 0,781 (FP32) та 0,768 (PTQ INT8), без нового налаштування і без призначення порога новим моделям у застосунку.')
    add()
    table(['Модель', 'Поріг', 'TP', 'FP', 'FN', 'TN'], [
        [TITLES[n], threshold, c['tp'], c['fp'], c['fn'], c['tn']] for n in NAMES
        for threshold,c in diag['models'][n]['drone_fixed_thresholds'].items()])
    add('Позитивний clip-level результат не виключає погіршення окремих вікон чи live-умов. Для цього поруч наведено Drone MAE/max на вікнах. Інші 521 класи не мають достовірної розмітки на цих Drone-кліпах і не використовуються як negatives.')
    add()
    add('На незмінних порогах у цьому window-aggregated діагностичному протоколі є пропуски Drone вже у FP32. Збереження збігів/порога не означає високу чутливість. Числова відповідність FP16/16×8 не є новою незалежною валідацією Drone; навчений QAT також не усуває це обмеження. Окреме цільове перенавчання Drone відповідно до вимоги не виконувалось.')
    add()
    add('## TensorFlow Lite Micro та ESP32-S3 N16R8')
    add()
    add('Повторно використано pinned статичний аудит upstream TFLM commit `dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1`; [manifest і хеші джерел](../quantization_formats_20261212/upstream-tflm/manifest.json). Це аналіз source/type branches, не запуск TFLM чи ESP-NN. Версії операторів цього експерименту наведено вище; підтримку цих версій resolver конкретної firmware не перевірено.')
    add()
    add('Через unspecified batch у Keras нові графи також мають SHAPE, STRIDED_SLICE та PACK для роботи з формою; вони явно включені у operator inventory. Host allocation та всі обчислення виконано з batch 1, без runtime resize. Додатково переглянуто pinned джерела цих операторів: SHAPE читає dimensions і повертає INT32, PACK і STRIDED_SLICE мають потрібні INT32-гілки. Це не перевіряє динамічні форми на MCU. [Окремий аудит і локальні джерела]('+link+'/micro-audit.json).')
    add()
    table(['Формат', 'Відомий стан / обмеження'], [
        ['FP32', 'Потрібні FLOAT32 reference kernels; великий файл і активації. Цільова збірка не перевірена.'],
        ['PTQ INT8 / QAT-trained INT8', 'Фактичні типи й оператори мають INT8 гілки reference kernels. Остаточні resolver, quantization parameters, arena/scratch і optimized kernels треба перевірити.'],
        ['FP16', 'Конкретний експорт містить FLOAT16 → FLOAT32 DEQUANTIZE v3. Переглянутий DequantizePrepare приймає лише INT8/INT16/UINT8: конкретний блокер для цього графа.'],
        ['INT16×8', 'У потрібних reference kernels знайдено INT16 activations / INT8 filters / INT64 biases. Наявність гілок не доводить підтримки конкретної ESP-NN збірки чи продуктивності.']])
    add('Підтвердження FP16-блокера: [pinned DequantizePrepare](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/tensorflow/lite/micro/kernels/dequantize_common.cc). Висновок стосується саме цього source snapshot і FlatBuffer, а не будь-якої можливої FP16-реалізації. Метод QAT: [офіційний TF-MOT guide](https://www.tensorflow.org/model_optimization/guide/quantization/training).')
    add()
    add('**ESP32-S3 N16R8: не перевірено для кожної моделі.** Не виміряні arena/scratch, peak RAM, stack, Flash firmware, PSRAM bandwidth, frontend на платі, latency або енергія. Потрібні pinned ESP-IDF/esp-tflite-micro/ESP-NN, resolver під точний граф, апаратні AllocateTensors/Invoke, звірка на збережених mel-патчах і фактичні вимірювання пам’яті/часу. Вміщення файла у Flash саме по собі не є підтвердженням сумісності.')
    add()
    add('## Перевірка та відтворення')
    add()
    add(f'Незалежний verifier перевірив {verify["score_checks"]} комбінацій scores/model/split: shapes 522, finite/range, window→clip averaging, Top-1/Top-5, MAE, Drone confusion, вибір checkpoint і зміни ваг; повторно виконав усі 6 deployment-графів на збереженому вході з точною відповідністю scores. [verification.json]({link}/verification.json) зв’язує докази SHA256-хешами. [artifact_manifest.json]({link}/artifact_manifest.json) описує три нові моделі та незмінний контракт.')
    add()
    add('```powershell')
    add('cd C:\\Projects\\AcousticLab')
    add('.venv/Scripts/python.exe research/extended_formats_20261212/run_experiment.py --run-name extended-05')
    add('.venv/Scripts/python.exe research/extended_formats_20261212/audit_tflm.py --run-name extended-05')
    add('.venv/Scripts/python.exe research/extended_formats_20261212/verify_experiment.py --run-name extended-05')
    add('.venv/Scripts/python.exe research/extended_formats_20261212/write_report.py --run-name extended-05 --output REPORT-extended-05.uk.md')
    add('```')
    add()
    add('Назва запуску та назва звіту мають бути новими. [README](README.md) містить передумови й ліцензії; [run_experiment.py](run_experiment.py), [audit_tflm.py](audit_tflm.py), [verify_experiment.py](verify_experiment.py), [write_report.py](write_report.py) — повний workflow. `extended-01` зупинено до QAT через знайдене під час review обмеження старої метрики на 521 вихід; `extended-02` завершився помилкою успадкованого graph audit на scalar shape. У `extended-03` числова метрика явно підтримує 521/522, а локальний graph audit коректно рахує scalars. Попередні traceback і діагностичні артефакти збережені. Незавершені файли не подані як готові моделі.')
    add()
    add('### Нові експериментальні артефакти')
    add()
    for n in NAMES[2:]:
        add(f'- [{TITLES[n]}]({link}/{Path(paths[n]).name}) — SHA256 `{audits[n]["sha256"]}`.')
    add(f'- [Карта 522 класів]({link}/yamnet_extended_class_map.csv), [training-result]({link}/training-result.json), [graph-audit]({link}/graph-audit.json), [evaluation]({link}/evaluation.json).')
    add()
    add('FP16 дає компактніше зберігання зі збереженням FLOAT32 compute; 16×8 має більші активації та потребує власного runtime/board дослідження; QAT тут є навченою пілотною моделлю з прозорими змінами ваг, але мала/часткова оцінка не встановлює загальну перевагу. Жоден кандидат не просувався автоматично в робочий застосунок.')
    target.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(target)


if __name__ == '__main__':
    main()
