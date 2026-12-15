"""Write Ukrainian report and immutable manifests after successful validation."""
from evaluate import HERE, ROOT, BASE, STAGE5, INITIAL, SCHEMES, read, sha, write, verify_archives
import subprocess
import json


def normalize_logs():
    """Retain raw bytes and create whitespace-clean review copies of text logs."""
    provenance = {}
    for path in sorted(HERE.glob('*.txt')):
        raw = path.with_suffix(path.suffix + '.raw')
        if not raw.exists():
            with raw.open('xb') as stream:
                stream.write(path.read_bytes())
        text = raw.read_text(encoding='utf-8-sig')
        clean = '\n'.join(line.rstrip() for line in text.splitlines()).rstrip() + '\n'
        with path.open('w', encoding='utf-8', newline='\n') as stream:
            stream.write(clean)
        provenance[path.name] = dict(raw_sha256=sha(raw), normalized_sha256=sha(path),
                                    rule='UTF-8; CRLF to LF; remove trailing whitespace and blank lines at EOF; raw retained')
    write(HERE / 'normalization-provenance.json', provenance)


def seal():
    """Seal current task metadata; call only before its commit."""
    paths = sorted((HERE / 'prepared').glob('*.npy')) + sorted(HERE.glob('*.raw'))
    excluded = [dict(path=p.relative_to(ROOT).as_posix(), bytes=p.stat().st_size, sha256=sha(p),
                     purpose='Corrected integer outputs or exact original Stage 6 text capture bytes',
                     recovery='Run evaluate.py and validation commands with pinned Stage 4/5 artifacts and environment; raw logs include run-specific timing',
                     backup='Local only; independent backup not established') for p in paths]
    # These two derived manifests are finalized together for the pending commit.
    with (HERE / 'excluded-artifacts.json').open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(excluded, indent=2) + '\n')
    compact = [p for p in sorted(HERE.iterdir()) if p.is_file() and p.name != 'evidence-manifest.json' and p.suffix != '.raw']
    with (HERE / 'evidence-manifest.json').open('w', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps({p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in compact}, indent=2) + '\n')


def main():
    assert not (HERE / 'REPORT.uk.md').exists(), 'Use a new result directory'
    normalize_logs()
    verify_archives()
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip() == INITIAL
    assert not subprocess.check_output(['git', 'diff', INITIAL, '--', str(BASE), str(STAGE5)], text=True).strip()
    for filename, marker in [('repository-tests.txt', '146 passed'), ('stage4-tests.txt', 'Ran 7 tests'),
                             ('stage5-tests.txt', 'Ran 8 tests'), ('stage6-tests.txt', 'Ran 6 tests')]:
        log = (HERE / filename).read_text(encoding='utf-8-sig')
        assert marker in log and ('passed' in log or '\nOK' in log), filename
    s = read(HERE / 'summary.json')
    lines = ['# Stage 6 — уточнене оцінювання стандартної YAMNet ESP-DL', '',
        'Дата: 15 грудня 2026, Europe/Kyiv. Початковий HEAD і фінальний коміт Stage 5: '
        f'`{INITIAL}`. Початкове робоче дерево чисте.', '',
        '## Результат', '',
        'FP64 reference точно відтворив фізичні виходи всіх трьох незмінних форматів '
        'на восьми реальних evaluation patches Stage 4. Перевірено всі 521 виходи, '
        'без tolerance. Залишкових розбіжностей немає (`residuals.json`: порожній список). '
        'Це повторний аналіз архівних вимірювань: три boots Stage 4 та один boot Stage 5 '
        'по 8 × 5 викликів на формат, разом 480 векторів / 250 080 значень. '
        'Нових фізичних вимірювань Stage 6 не виконували; повтори не є незалежними акустичними прикладами.', '',
        'Для 144 patches найближчим до оригінальної FP32 YAMNet лишається W16A16, '
        'далі W8A16. Уточнення reference не усуває сильну числову деградацію W8A8. '
        'Ці висновки стосуються стандартних 521-класних моделей і цього набору; '
        'їх не можна переносити на Extended 522 або на загальну точність класифікатора.', '',
        '## Незмінні дані та контракт', '',
        'Повторно перевірено SHA-256 і розміри всіх файлів у evidence/excluded manifests '
        'Stage 4 і Stage 5. Перевикористано frozen ONNX initializers, `audit-*.json`, '
        'готові квантовані `inputs.npy`, старі `outputs.npy`, FP32 `fp32.npy`, '
        'карту 521 класу й evaluation-розмітку Stage 4. Усі 144 patches '
        'належать 48 evaluation clips; жодних нових даних або калібрування. '
        'Вісім індексів: ' + ', '.join(map(str, s['formats']['w8a8']['evaluation_indices'])) + '.', '',
        'Граф відновлює саме `restore()` Stage 5. Як у фінальному `precision.py` Stage 5, '
        'для кожного оператора, включно з passive Conv→ReLU, локально обрано '
        '`ESPDL_S3_H_PRE_INT16` diagnostic dispatch. Це вибір desktop precision; '
        'serialized моделі та їхній target не змінювали. Вхід деквантується точно '
        'через power-of-two scale; FP64 зберігається до quantization boundary. '
        'Незмінні quantization configs задають bits, ranges, scales, offsets, '
        'HALF_UP `floor(x + 0.5)`, clipping і sigmoid nearest-neighbor LUT. '
        'Installed executor, linear quantizer, LUT і ESP-DL sources звірено з SHA Stage 5; '
        'глобально встановлені бібліотеки не змінювали.', '',
        'Відповідність integer MAC/requantization і LUT спирається на scalar witnesses '
        'та 720 точних tensor hashes Stage 5, його повторно виконані регресійні тести '
        'і тепер точний збіг восьми реальних patches. Тест Stage 6 додатково перевіряє '
        'FP64 на всіх виходах операторів одного реального patch кожного формату '
        'та незмінність конфігурацій квантування. Це не формальний доказ для всіх можливих входів. '
        'Повні 144 patches виконано на desktop; апаратна перевірка обмежена вісьмома.', '',
        'Stage 1–5, ваги, архітектури, quantization parameters, поріг 0,5, preprocessing '
        'і Extended-моделі не змінені. Final Holdout не використовувався. '
        'Мікрофон і LoRa не підключали, навчання, прошивання та push не виконували.', '',
        '## Порівняння з оригінальною FP32 YAMNet на 144 patches', '',
        'MAE/RMSE/max обчислено по 144 × 521 scores; Top-1 — частка однакових '
        'перших індексів; Top-5 overlap — середнє |перетин множин|/5. '
        'За однакових scores порядок стабільний за індексом класу. FP32 відносно себе: '
        'MAE/RMSE/max = 0, Top-1/Top-5 = 100%. Старі результати Stage 4 точно відтворено.', '',
        '| Формат | Reference | MAE | RMSE | Max abs | Top-1 agreement | Top-5 overlap |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for scheme in SCHEMES:
        for key, label in [('previous', 'попередній FP32'), ('corrected', 'уточнений FP64')]:
            m = s['formats'][scheme][key]['comparison']
            lines.append(f"| {scheme.upper()} | {label} | {m['mae']:.9f} | {m['rmse']:.9f} | {m['maximum_absolute_error']:.9f} | {100*m['top1_agreement']:.4f}% | {100*m['top5_set_agreement']:.4f}% |")
    lines += ['', '## Вплив попередньої симуляції', '',
        '| Формат | Змінені patches / 144 | Змінені scores / 75 024 | MAE корекції | RMSE корекції | Max корекції | Max LSB |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for scheme in SCHEMES:
        r = s['formats'][scheme]
        d, m = r['previous_vs_corrected'], r['reference_correction']
        lines.append(f"| {scheme.upper()} | {d['mismatching_patches']} | {d['mismatching_elements']} | {m['mae']:.9f} | {m['rmse']:.9f} | {m['maximum_absolute_error']:.9f} | {d['maximum_lsb']} |")
    lines += ['', 'W8A8 не змінився. Для W8A16 та W16A16 змінився Top-1 одного patch '
        'кожного формату; в обох випадках він тепер збігається з FP32 (+0,6944 процентного пункту). '
        'Top-5 overlap виріс на 0,1389 та 0,2778 процентного пункту відповідно. '
        'Загальні RMSE зменшилися мало; W16A16 MAE навіть трохи виріс. '
        'Окремі scores змінилися суттєво (до 0,149719 і 0,231079), '
        'тому мала середня корекція не виправдовує FP32 як побітовий reference. '
        'Max abs відносно оригінальної YAMNet для всіх форматів лишився незмінним.', '',
        '## Апаратна перевірка восьми patches', '',
        '| Формат | Старий reference: max LSB | Уточнений: max LSB | Відмінних значень після корекції (4 boots) |',
        '| --- | ---: | ---: | ---: |']
    for scheme in SCHEMES:
        runs = s['formats'][scheme]['hardware']
        lines.append(f"| {scheme.upper()} | {max(r['previous']['maximum_lsb'] for r in runs)} | {max(r['corrected']['maximum_lsb'] for r in runs)} | {sum(r['corrected']['mismatching_elements'] for r in runs)} / 83 360 |")
    lines += ['', 'Для порівняння фізичних outputs з оригінальною FP32 на цих восьми patches '
        '(показано один boot; решта ідентичні):', '',
        '| Формат | MAE | RMSE | Max abs | Top-1 agreement | Top-5 overlap |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for scheme in SCHEMES:
        m = s['formats'][scheme]['hardware'][0]['fp32_comparison']
        lines.append(f"| {scheme.upper()} | {m['mae']:.9f} | {m['rmse']:.9f} | {m['maximum_absolute_error']:.9f} | {100*m['top1_agreement']:.4f}% | {100*m['top5_set_agreement']:.4f}% |")
    lines += ['', 'SHA-256 captures, повнота викликів, model/input identities й усі comparisons '
        'наведені в `summary.json`. Виходи порівнювали як цілі значення; '
        'допуски й класифікаційні пороги не застосовували до перевірки тотожності. '
        'Не-UTF8 boot bytes читаються окремо від строго UTF8 `BENCH` JSON; '
        'оригінальні журнали не переписані.', '',
        '## Метрики наявної розмітки', '',
        '48 clips, 43 з позитивними мітками, 106 відомих clip/class entries '
        '(69 Positive, 37 Negative), решта 24 902 — Unknown. Scores усереднюються '
        'по patches clip до ранжування та порога 0,5. Unknown виключено, '
        'відсутність мітки не трактується як негатив. Hit@k рахується лише для 43 clips '
        'з позитивними мітками. Наведені значення форматів однакові до і після корекції.', '',
        '| Модель | Positive hit@1 | Positive hit@5 | TP / FP / FN | Masked precision | Masked recall | Masked F1 |',
        '| --- | ---: | ---: | --- | ---: | ---: | ---: |']
    rows = [('FP32', s['fp32_classification'])] + [(k.upper(), s['formats'][k]['corrected']['classification']) for k in SCHEMES]
    for name, c in rows:
        lines.append(f"| {name} | {100*c['positive_label_hit_at_1']:.4f}% | {100*c['positive_label_hit_at_5']:.4f}% | {c['masked_tp']} / {c['masked_fp']} / {c['masked_fn']} | {c['masked_precision']:.6f} | {c['masked_recall']:.6f} | {c['masked_f1']:.6f} |")
    lines += ['', 'Нуль FP і precision=1 пояснюються дуже неповними негативними мітками; '
        'це не оцінка загальної точності. Вищий masked F1 W16A16 відносно FP32 '
        'не доводить перевагу моделі: це 106 відомих entries без повної '
        'розмітки всіх звуків і без event alignment. Загальну accuracy/mAP за цими '
        'мітками не встановлюємо.', '',
        '## Перспективність форматів', '',
        '- **W8A8:** на цьому наборі низька схожість із FP32 (Top-1 22,22%, '
        'Top-5 overlap 17,36%, max error 1). Корекція reference результатів не поліпшила. '
        'Наявний frozen формат не дає підстав вважати його якісною заміною FP32 '
        'для загальної класифікації.',
        '- **W8A16:** проміжна числова якість (Top-1 83,33%, RMSE 0,009662), '
        'але великі окремі похибки до 0,532768. Можливий кандидат для подальшої '
        'оцінки за повнішою розміткою, без підтвердженої загальної точності.',
        '- **W16A16:** найкраща числова відповідність серед цих frozen форматів '
        '(Top-1 90,28%, RMSE 0,004533, max 0,127414). Найперспективніший із трьох '
        'за збереженням поведінки FP32 на цьому наборі, але числова деградація лишається.', '',
        'Stage 6 оцінює якість та reference. Час, пам’ять і обмеження Stage 4 '
        'не переоцінювалися; підтвердження deployment-придатності ESP32-S3 N16R8 '
        'з цих результатів не випливає.', '',
        '## Перевірки та артефакти', '',
        'Пройшли 146 repository tests, 7 Stage 4, 8 Stage 5 і 6 Stage 6 tests. '
        'Нові тести перевіряють всі фізичні виходи, відтворення старих та нових '
        'метрик, FP64 passive boundaries, незмінні quantization configs, '
        'відмову на пошкодженому BENCH та виявлення навіть 1 LSB. '
        '66 наявних warnings repository suite збережено в журналі. '
        'Результати й логи тестів, код, provenance та manifests зберігаються у Git.', '',
        '`excluded-artifacts.json` інвентаризує три dense output arrays та сирі байти журналів; '
        'для кожного є шлях, розмір, SHA-256, призначення й відновлення. '
        'Незалежна резервна копія не підтверджена. Input/model dependencies '
        'успадковано через перевірені Stage 4/5 manifests; '
        '`input-manifests.json` фіксує їхні hashes та hashes використаного коду. '
        'Версії Python/NumPy/Torch/ONNX/ESP-PPQ — `provenance.json`, '
        'повний environment lock — `esp-ppq-pip-lock.txt`. '
        'Текстові review-копії журналів нормалізовані до LF без кінцевих пробілів; '
        'початкові байти збережено як виключені `.raw` із SHA-256 '
        'у `normalization-provenance.json`.']
    with (HERE / 'REPORT.uk.md').open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines) + '\n')
    inputs = [directory / name for directory in [BASE, STAGE5] for name in ['evidence-manifest.json', 'excluded-artifacts.json']]
    inputs += [BASE / 'analyze.py', STAGE5 / 'prepare.py', STAGE5 / 'precision.py', STAGE5 / 'common.py', STAGE5 / 'source-review.json']
    write(HERE / 'input-manifests.json', {p.relative_to(ROOT).as_posix(): dict(bytes=p.stat().st_size, sha256=sha(p)) for p in inputs})
    seal()


if __name__ == '__main__':
    main()
