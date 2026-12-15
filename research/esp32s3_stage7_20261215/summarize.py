"""Summarize actual predictions without changing labels or decision thresholds."""
import json
from pathlib import Path

import numpy as np
from metrics import evaluate, comparison

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def load():
    manifest = read(HERE / 'data-manifest.json')
    records = manifest['records']
    mapping = read(HERE / 'class-mapping.json')['exact']
    patch_models = {'fp32': np.load(HERE / 'prepared/fp32.npy')}
    for name in ['w8a16', 'w16a16']:
        meta = read(HERE / f'{name}-inference.json')
        patch_models[name] = np.load(HERE / f'prepared/{name}.npy').astype(np.float64) * meta['output_scale']
    count = sum(len(r['patch_indices']) for r in records)
    assert all(value.shape == (count, 521) for value in patch_models.values())
    assert sorted(i for r in records for i in r['patch_indices']) == list(range(count))
    models = {name: np.stack([value[r['patch_indices']].mean(axis=0, dtype=np.float64) for r in records])
              for name, value in patch_models.items()}
    states = np.asarray([r['states'] for r in records])
    groups = [r['group'] for r in records]
    return records, mapping, patch_models, models, states, groups


def report(result, records, mapping):
    points, intervals = result['points'], result['ci95']

    def cell(name, key):
        value, ci = points[name][key], intervals[name][key]
        return f'{value:.6f} [{ci["low"]:.6f}; {ci["high"]:.6f}]'

    audit = read(HERE / 'overlap-audit.json')
    creator = read(HERE / 'creator-audit.json')
    graph = read(HERE / 'graph-eager-check.json')
    lines = ['# Stage 7 — незалежне оцінювання якості стандартної YAMNet', '',
        'Дата: 15 грудня 2026, Europe/Kyiv. Початковий HEAD і фінальний коміт Stage 6: '
        '`d3e2df590fb466e7c88f5003398ac7536e515da5`. Початкове робоче дерево чисте.', '',
        '## Результат та область висновків', '',
        f'Фактично оцінено **{len(records)} кліпів, {len(set(r["source_id"] for r in records))} вихідних відео, '
        f'{len(set(r["group"] for r in records))} авторських груп, {result["patches"]} аудіовікон**. '
        'Це нове scoped оцінювання за людською розміткою DESED public eval, а не повтор '
        'Stage 6. Перевірені позитиви й негативи є для **6 із 521** виходу. '
        'Загальну якість усіх 521 категорії та репрезентативність усіх природних звуків '
        '**не встановлено**. Значення нижче отримані виконанням моделей; scores '
        'квантованих форматів — desktop reference, не нові фізичні вимірювання.', '',
        '## Дані та незалежність', '',
        f'Pinned DESED archive 4560759 перевірений за опублікованим MD5 і локальним SHA-256. '
        f'Із {audit["candidate_clips"]} анотованих кандидатів відхилено {len(audit["rejected"])} '
        'записів; причини наведено поіменно в `overlap-audit.json`. '
        'Прийняті лише записи з явною пофайловою CC-BY ліцензією та uploader ID. '
        'Після фіксації цих правил використано всі прийняті кліпи, без відбору за передбаченнями.', '',
        'Ліцензійний відсів може змінювати розподіл класів та авторів. Вибірка '
        'є перевіреним доступним піднабором релізу, а не випадковою вибіркою '
        'всіх повсякденних звуків; bootstrap не компенсує цей selection bias.', '',
        f'Перевірено {audit["historical_inventories"]} попередніх inventories: video IDs, '
        'SHA-256 аудіофайлів і опубліковані PCM hashes там, де вони є. '
        'Окремий `pcm-audit.json` використовує точну історичну конвенцію '
        'rate/shape header + little-endian float32 PCM; збігів немає. '
        f'Додатковий аудит {creator["historical_creator_tokens"]} історичних creator tokens '
        'не виявив перетинів авторів. За наявних ідентифікаторів прийнята вибірка '
        'не перетинається з відомими calibration та evaluation джерелами. '
        'Inventories виключали консервативно, навіть коли їх наявність не доводить inference. '
        'Final Holdout manifests, аудіо та передбачення не відкривали.', '',
        'Відсутність збігів не доводить абсолютної незалежності: немає повного реєстру '
        'всіх давніх джерел, надійного пошуку перевикладень, усіх sessions або '
        'creator identities. DESED походить з YouTube/AudioSet; незалежність від '
        'pretraining публічної YAMNet не встановлена. Авторський bootstrap зменшує '
        'псевдореплікацію, але не усуває цих доменних залежностей.', '',
        'Аудит ESC-50, FSD50K, UrbanSound8K, AudioSet Strong та DESED, ліцензії й '
        'першоджерела наведено в [SOURCES.uk.md](SOURCES.uk.md). '
        'Нова вибірка охоплює побутові прилади, мову, собак і котів; погода, '
        'природна вода, птахи та широка людська активність не представлені '
        'повною quality-розміткою.', '',
        '## Незмінні моделі та метод', '',
        'FP32: canonical public YAMNet, точні ваги `yamnet-reference.h5` із Stage 4, '
        'строге завантаження, усі 521 виходи/назви/MID/порядок. '
        'W8A16 і W16A16: frozen ONNX initializers та audit quantization configs Stage 4; '
        'restore й FP64 diagnostic dispatch Stage 6, включно з passive ReLU та sigmoid LUT. '
        'Перед inference перевірено manifests Stage 4/5/6 і hashes реалізації ESP-PPQ. '
        'Підтвердження reference на восьми фізичних patches Stage 6 не є доказом '
        'апаратної тотожності на всіх нових входах.', '',
        'Window 0,975 с; application hop 0,5 с; mono mean, resample_poly 16 kHz; '
        'canonical mel 96×64, internal patch hop 48 mel frames. Використано всі повні '
        'application windows; хвіст коротший за window не створює додаткового patch. '
        'Анотації перевірено за реальною тривалістю WAV: у релізі є й 11-секундний '
        'запис, а не лише номінальні 10-секундні. Clip score — середнє всіх window scores. '
        'Поріг незмінний: score ≥ 0,5. Навчання, recalibration, підбору порогів або '
        'зміни ваг/архітектур немає. Extended і production не змінювалися.', '',
        f'Для швидкого виконання той самий Keras frontend/model викликано через tf.function. '
        f'Контроль першого реального window проти eager: mel max abs {graph["mel_max_abs"]:.9g}, '
        f'score max abs {graph["score_max_abs"]:.9g}; допуск 1e-5. '
        'Це звичайна FP32 числова варіативність виконання, не зміна моделі.', '',
        'Основні метрики — clip-level. Precision/Recall/F1 є micro по відомих '
        'парах clip/class; mAP — macro AP лише шести зафіксованих класів. '
        'AP інтегрує step precision-recall з об’єднанням ties. Top-1 та Top-5 '
        'обчислено по всіх 521 виходах після clip averaging; Top-5 — середній '
        'розмір перетину множин, поділений на 5; ties стабільні за індексом. '
        'MAE/RMSE — по всіх clip×521 scores. Це agreement із FP32, а не accuracy.', '',
        'У дужках наведено percentile 95% CI: 2000 paired bootstrap повторів, '
        'seed 20261215, resampling авторських груп із поверненням; усі відео, '
        'кліпи й вікна автора лишаються разом. Point estimates зважують кліпи, '
        'а не авторів порівну. CI враховують sampling variation цієї вибірки, '
        'але не помилки розмітки чи невідомі міжавторські зв’язки.', '',
        '## Якість за відомими мітками: значення [95% CI]', '',
        '| Формат | Precision | Recall | F1 | mAP (6 класів) | TP / FP / FN |',
        '| --- | ---: | ---: | ---: | ---: | --- |']
    for name in points:
        r = points[name]
        lines.append(f'| {name.upper()} | {cell(name,"precision")} | {cell(name,"recall")} | {cell(name,"f1")} | {cell(name,"map")} | {r["tp"]} / {r["fp"]} / {r["fn"]} |')
    lines += ['', '## Числова відповідність FP32: значення [95% CI]', '',
        '| Формат | Top-1 | Top-5 overlap | MAE | RMSE |', '| --- | ---: | ---: | ---: | ---: |']
    for name in points:
        lines.append(f'| {name.upper()} | {cell(name,"top1")} | {cell(name,"top5")} | {cell(name,"mae")} | {cell(name,"rmse")} |')
    lines += ['', 'Додаткові patch-level point estimates по всіх 521 виходах наведено '
        'в `summary.json/patch_comparison`; вікна не видаються за незалежні джерела. '
        'Ці показники не підмінюють основні clip-level метрики.', '',
        '## Підтримка та результати окремих класів', '',
        '| Клас (index) | P / N кліпів | P / N авторів | FP32 F1 / AP | W8A16 F1 / AP | W16A16 F1 / AP |',
        '| --- | --- | --- | ---: | ---: | ---: |']
    for label, index in mapping.items():
        support = result['support'][str(index)]
        cells = []
        for name in points:
            row = points[name]['per_class'][str(index)]
            cells.append(f'{row["f1"]:.6f} / {row["ap"]:.6f}')
        lines.append(f'| {label} ({index}) | {support["positive"]} / {support["negative"]} | {support["positive_groups"]} / {support["negative_groups"]} | ' + ' | '.join(cells) + ' |')
    lines += ['', 'P/N авторів не є неперетинними множинами: один автор може '
        'мати позитивні й негативні кліпи того самого класу.', '',
        'Micro-метрики залежать від нерівномірного support класів: '
        'Speech має найбільше позитивних кліпів. mAP дає кожному з шести '
        'класів однакову вагу, проте не робить вибірку репрезентативною '
        'для всіх реальних умов.', '', '## Парні різниці: estimate [95% CI]', '',
        '| Порівняння | Δ Precision | Δ Recall | Δ F1 | Δ mAP |', '| --- | ---: | ---: | ---: | ---: |']
    for label, row in result['paired_differences'].items():
        cells = [f'{row[k]["estimate"]:+.6f} [{row[k]["low"]:+.6f}; {row[k]["high"]:+.6f}]' for k in ['precision','recall','f1','map']]
        lines.append('| ' + label.upper() + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', 'Усі різниці обчислено на тих самих bootstrap draws, а не за '
        'перекриттям окремих CI. Позитивна Δ означає вище значення метрики. '
        'Не задано non-inferiority margin; близькі estimates або CI, що охоплює '
        'нуль, не доводять еквівалентності. Множинні порівняння exploratory, без '
        'корекції multiplicity. Число визначених bootstrap replicates кожної '
        'метрики збережено в `summary.json/ci95`.', '',
        '## Вплив неповної розмітки', '',
        f'Відомих пар clip/class: {result["known_entries"]}; Unknown: {result["unknown_entries"]}. '
        'Для кожного прийнятого кліпу відомий стан лише шести exact targets. '
        'Unknown повністю виключено з TP/FP/FN/AP. Відсутність target у '
        'вичерпному DESED-протоколі дає Negative лише відповідному exact target; '
        'жодних негативів для ширших/складених категорій не додано.', '',
        '| Формат | Передбачень ≥0,5 на Unknown / усіх |', '| --- | ---: |']
    for name, row in points.items():
        lines.append(f'| {name.upper()} | {row["unknown_predictions"]} / {row["total_predictions"]} |')
    lines += ['', 'Ці передбачення не є ні підтвердженими FP, ні TP. Отже, наведена '
        'precision описує тільки шість classes, а не загальну надійність усіх '
        'сповіщень YAMNet. Повний 521-class mAP не визначається. Неповна '
        'перевірка супутніх звуків, неоднозначність онтології й людські пропуски '
        'можуть зміщувати quality-метрики. Clip averaging додатково розмиває '
        'короткі події: низький recall при порозі 0,5 не можна приписувати лише '
        'квантуванню. Незалежного повторного слухового аудиту AcousticLab немає; '
        'використано людські анотації видавця.', '',
        '## Висновок щодо форматів', '']
    for name in ['w8a16', 'w16a16']:
        row = result['paired_differences'][name + '-fp32']
        lines.append(f'{name.upper()}: ΔF1 до FP32 {row["f1"]["estimate"]:+.6f} '
            f'[{row["f1"]["low"]:+.6f}; {row["f1"]["high"]:+.6f}], '
            f'ΔmAP {row["map"]["estimate"]:+.6f} '
            f'[{row["map"]["low"]:+.6f}; {row["map"]["high"]:+.6f}]. '
            f'Числова відповідність: Top-1 {points[name]["top1"]:.6f}, '
            f'RMSE {points[name]["rmse"]:.6f}.')
        findings = []
        for key, label in [('f1', 'F1'), ('map', 'mAP')]:
            interval = row[key]
            if interval['high'] < 0:
                findings.append(f'Для {label} весь парний 95% CI нижче нуля: на цій області є свідчення зниження відносно FP32.')
            elif interval['low'] > 0:
                findings.append(f'Для {label} весь парний 95% CI вище нуля: на цій області є свідчення збільшення відносно FP32; це не доводить загальної переваги.')
            else:
                findings.append(f'Для {label} парний 95% CI охоплює нуль: ці дані не відокремлюють різницю від sampling variation; еквівалентність не доведена.')
        lines.append(' '.join(findings))
        lines.append('')
    closer = min(['w8a16', 'w16a16'], key=lambda name: points[name]['rmse'])
    lines += [f'{closer.upper()} має менший clip-level RMSE відносно FP32 на цій '
        'вибірці. Практичний вибір потребує одночасного врахування наведених '
        'парних quality differences, ресурсних обмежень Stage 4 та ширшої '
        'незалежної розмітки. Цей експеримент не підтверджує загальну перевагу '
        'квантованої моделі, еквівалентність FP32, придатність ESP32-S3 N16R8 '
        'чи перенесення результатів на Extended 522.', '',
        '## Відтворюваність і перевірки', '',
        'Код, manifests, ground truth, компактні метрики, logs, attribution і '
        'locks збережено окремо від Stage 1–6. `checks.json` містить фактичні '
        'exit codes тестів; `evidence-manifest.json` і `excluded-artifacts.json` '
        'фіксують розміри/SHA-256, призначення та відновлення. Незалежної '
        'резервної копії великих артефактів немає. Детальні команди — '
        '[README.uk.md](README.uk.md). Нове обладнання, прошивання, push і '
        'доступ до Final Holdout не виконувалися.']
    with (HERE / 'REPORT.uk.md').open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines) + '\n')


def main():
    assert not (HERE / 'summary.json').exists(), 'Use a new result directory'
    assert read(HERE / 'creator-audit.json')['overlapping_clips'] == []
    assert read(HERE / 'pcm-audit.json')['historical_matches'] == []
    records, mapping, patches, models, states, groups = load()
    result = evaluate(models, states, list(mapping.values()), groups)
    result.update(patches=len(patches['fp32']), known_entries=int(np.sum(states >= 0)),
        unknown_entries=int(np.sum(states < 0)),
        patch_comparison={name: comparison(patches['fp32'], values) for name, values in patches.items()})
    result['support'] = {str(index): dict(positive=int(np.sum(states[:, index] == 1)),
        negative=int(np.sum(states[:, index] == 0)),
        positive_groups=len({groups[i] for i in np.flatnonzero(states[:, index] == 1)}),
        negative_groups=len({groups[i] for i in np.flatnonzero(states[:, index] == 0)})) for index in mapping.values()}
    for name, values in models.items():
        np.save(HERE / f'prepared/{name}-clip.npy', values)
    write(HERE / 'summary.json', result)
    report(result, records, mapping)


if __name__ == '__main__':
    main()
