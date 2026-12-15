"""Evaluate fixed gains with paired uploader bootstrap and create static figures."""
import csv

import numpy as np

from experiment import HERE, ROOT, STAGE7, GAINS, read, write, load_module

metrics = load_module('stage7_metrics', STAGE7 / 'metrics.py')
FORMATS = ['fp32', 'w8a16', 'w16a16']
QUALITY = ['precision', 'recall', 'f1', 'map']
STABILITY = ['top1', 'top5', 'rmse']


def aggregate_audio(rows):
    count = sum(r['samples'] for r in rows)
    rails = sum(r['rail_samples'] for r in rows)
    return dict(samples=count, peak=max(r['peak'] for r in rows),
                rms=float(np.sqrt(sum(r['rms'] ** 2 * r['samples'] for r in rows) / count)),
                rail_samples=rails, clipping_fraction=rails / count)


def clip_scores(patches, records):
    return np.stack([patches[r].mean(axis=0, dtype=np.float64) for r in records])


def interval(values):
    defined = [v for v in values if v is not None]
    return dict(low=float(np.quantile(defined, .025)) if defined else None,
                high=float(np.quantile(defined, .975)) if defined else None, valid=len(defined))


def bootstrap(models, baselines, states, targets, groups, repeats=2000):
    """Use the same uploader draws for every gain/format within a cohort."""
    unique = sorted(set(groups))
    blocks = [np.flatnonzero(np.asarray(groups) == group) for group in unique]
    rng = np.random.default_rng(20261215)
    values = {key: {metric: [] for metric in QUALITY + STABILITY} for key in models}
    terms = {}
    for key, scores in models.items():
        reference = baselines[key[1]]
        a = np.argsort(-reference, axis=1, kind='stable')[:, :5]
        b = np.argsort(-scores, axis=1, kind='stable')[:, :5]
        terms[key] = dict(top1=(a[:, 0] == b[:, 0]),
                          top5=np.array([len(set(x) & set(y)) / 5 for x, y in zip(a, b)]),
                          mse=np.square(scores - reference).mean(1))
    for _ in range(repeats):
        indices = np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])
        for key, scores in models.items():
            # Classification uses exactly the Stage 7 function, including Unknown masking.
            quality = metrics.classification(scores[indices], states[indices], targets)
            for metric in QUALITY:
                values[key][metric].append(quality[metric])
            for metric in ['top1', 'top5']:
                values[key][metric].append(float(terms[key][metric][indices].mean()))
            values[key]['rmse'].append(float(np.sqrt(terms[key]['mse'][indices].mean())))
    return {key: {metric: interval(samples) for metric, samples in row.items()} for key, row in values.items()}


def main():
    inputs = read(HERE / 'inputs.json')
    records = read(STAGE7 / 'data-manifest.json')['records']
    mapping = read(STAGE7 / 'class-mapping.json')['exact']
    states = np.asarray([r['states'] for r in records])
    eligible = np.array([r['boost_eligible'] for r in inputs['records']])
    models, patch_arrays = {}, {}
    for key in GAINS:
        selected = np.flatnonzero(eligible) if key == 'g200' else np.arange(len(records))
        patch_indices = [inputs['records'][i]['levels'][key]['patch_indices'] for i in selected]
        for model in FORMATS:
            if key == 'g100':
                patches = np.load(STAGE7 / f'prepared/{model}.npy', mmap_mode='r')
                scale = 1. if model == 'fp32' else read(STAGE7 / f'{model}-inference.json')['output_scale']
            else:
                patches = np.load(HERE / f'prepared/{key}-{model}.npy', mmap_mode='r')
                scale = 1. if model == 'fp32' else read(HERE / f'{key}-{model}.json')['output_scale']
            assert patches.shape[1] == 521
            patch_arrays[key, model] = patches
            scores = clip_scores(patches, patch_indices) * scale
            models[key, model] = dict(indices=selected, scores=scores)
    summary = dict(threshold=.5, class_count=521, cohorts={},
                   bootstrap=dict(repeats=2000, seed=20261215, unit='YouTube uploader',
                       method='paired percentile cluster bootstrap within each cohort; all clips of sampled uploader retained'),
                   agreement_reference='Unchanged PCM of the same format; all 521 clip-averaged outputs',
                   initial_head=read(HERE / 'run-context.json')['initial_head'])
    rows, class_rows, audio_rows = [], [], []
    for cohort, selected in [('full', np.arange(len(records))), ('boost_headroom', np.flatnonzero(eligible))]:
        baseline = {model: models['g100', model]['scores'][selected] for model in FORMATS}
        cohort_models = {}
        for key in GAINS:
            if cohort == 'full' and key == 'g200':
                continue
            for model in FORMATS:
                scores = models[key, model]['scores']
                cohort_models[key, model] = scores if key == 'g200' else scores[selected]
        groups = [records[i]['group'] for i in selected]
        ci = bootstrap(cohort_models, baseline, states[selected], list(mapping.values()), groups)
        result = dict(clips=len(selected), uploaders=len(set(groups)),
                      source_indices=selected.tolist(), levels={})
        for key in GAINS:
            if (key, 'fp32') not in cohort_models:
                continue
            audio = aggregate_audio([inputs['records'][i]['levels'][key] for i in selected])
            result['levels'][key] = dict(gain=GAINS[key], gain_db=float(20 * np.log10(GAINS[key])), audio=audio, models={})
            for model in FORMATS:
                scores = cohort_models[key, model]
                point = dict(**metrics.classification(scores, states[selected], list(mapping.values())),
                             **metrics.comparison(baseline[model], scores))
                per_class = point['per_class']
                for label, index in mapping.items():
                    positive = states[selected, index] == 1
                    if np.any(positive):
                        comparison = metrics.comparison(baseline[model][positive], scores[positive])
                        class_audio = aggregate_audio([inputs['records'][i]['levels'][key] for i in selected[positive]])
                    else:
                        comparison, class_audio = {}, {}
                    per_class[str(index)].update(positive_clip_stability=comparison, positive_clip_audio=class_audio)
                    per_class[str(index)]['target_probability_rmse'] = float(np.sqrt(np.mean(
                        (scores[:, index] - baseline[model][:, index]) ** 2)))
                    item = per_class[str(index)]
                    class_rows.append(dict(cohort=cohort, gain=GAINS[key], model=model, category=label, index=index,
                        **{k: v for k, v in item.items() if not isinstance(v, dict)},
                        **comparison, **class_audio))
                result['levels'][key]['models'][model] = dict(point=point, ci95=ci[key, model])
                rows.append(dict(cohort=cohort, gain=GAINS[key], model=model,
                    **{metric: point[metric] for metric in QUALITY + STABILITY}, **audio))
            for i in selected:
                audio_rows.append(dict(cohort=cohort, gain=GAINS[key], record_index=int(i), filename=records[i]['filename'],
                    **{k: v for k, v in inputs['records'][i]['levels'][key].items() if k != 'patch_indices'}))
        summary['cohorts'][cohort] = result
        print('Summarized', cohort, flush=True)
    write(HERE / 'metrics.json', summary)
    for name, data in [('metrics.csv', rows), ('per-category.csv', class_rows), ('audio.csv', audio_rows)]:
        fields = list(dict.fromkeys(k for row in data for k in row))
        with (HERE / name).open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator='\n')
            writer.writeheader()
            writer.writerows(data)
    plots(summary, inputs, records, mapping)
    report(summary, inputs, mapping)


def plots(summary, inputs, records, mapping, log_mel_only=False):
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['svg.hashsalt'] = 'acousticlab-stage10'
    import matplotlib.pyplot as plt
    curves = [('f1', 'Micro F1'), ('map', 'mAP (six classes)'), ('top1', 'Top-1 agreement with own unchanged input')]
    for metric, title in ([] if log_mel_only else curves):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for axis, (cohort, result) in zip(axes, summary['cohorts'].items()):
            levels = list(result['levels'].values())
            for model, style, marker in zip(FORMATS, ['-', '--', ':'], ['o', 's', '^']):
                x = [level['gain_db'] for level in levels]
                y = [level['models'][model]['point'][metric] for level in levels]
                lo = [level['models'][model]['ci95'][metric]['low'] for level in levels]
                hi = [level['models'][model]['ci95'][metric]['high'] for level in levels]
                axis.plot(x, y, marker=marker, linestyle=style, label=model.upper())
                axis.fill_between(x, lo, hi, alpha=.1)
            axis.set_title(f'{cohort}: {result["clips"]} clips')
            axis.set_xlabel('PCM gain (dB relative to original)')
            axis.set_ylabel(title)
            axis.grid(alpha=.3)
            axis.legend()
        fig.tight_layout()
        for extension in ['png', 'svg']:
            metadata = {'Date': None} if extension == 'svg' else {}
            fig.savefig(HERE / f'{metric}.{extension}', dpi=160, metadata=metadata)
        plt.close(fig)
    # A fixed source and fixed application window per class across every gain.
    original = np.load(STAGE7 / 'prepared/mel.npy', mmap_mode='r')
    altered = {key: np.load(HERE / f'prepared/{key}-mel.npy', mmap_mode='r') for key in GAINS if key != 'g100'}
    fig = plt.figure(figsize=(14, 15))
    grid = fig.add_gridspec(6, 5, width_ratios=[1, 1, 1, 1, .05], hspace=.8, wspace=.5)
    axes = np.array([[fig.add_subplot(grid[row, column]) for column in range(4)] for row in range(6)])
    example_metadata = []
    for row, (label, index) in enumerate(mapping.items()):
        number = next(i for i, r in enumerate(records) if inputs['records'][i]['boost_eligible'] and r['states'][index] == 1)
        record = records[number]
        event = next(e for e in record['events'] if e['event_label'] == label)
        center = (float(event['onset']) + float(event['offset'])) / 2
        offset = int(np.argmin(np.abs(np.asarray(record['starts_samples']) / 16000 + .4875 - center)))
        patches = []
        for key in GAINS:
            patch_index = inputs['records'][number]['levels'][key]['patch_indices'][offset]
            patches.append(original[patch_index, 0] if key == 'g100' else altered[key][patch_index, 0])
        vmin, vmax = min(float(p.min()) for p in patches), max(float(p.max()) for p in patches)
        for column, (key, patch) in enumerate(zip(GAINS, patches)):
            axis = axes[row, column]
            picture = axis.imshow(patch.T, origin='lower', aspect='auto', vmin=vmin, vmax=vmax,
                                  extent=[0, .975, 0, 64], cmap='magma')
            axis.set_title(f'{label.replace("_", " ")}\ngain x{GAINS[key]:g}', fontsize=10)
            axis.set_xlabel('Time (s)')
            axis.set_ylabel('Mel bin')
        fig.colorbar(picture, cax=fig.add_subplot(grid[row, 4]), label='Natural-log mel')
        example_metadata.append(dict(category=label, record_index=number, filename=record['filename'],
                                     start_sample=record['starts_samples'][offset], window_offset=offset))
    fig.subplots_adjust(left=.06, right=.94, top=.96, bottom=.04)
    fig.savefig(HERE / 'log-mel.png', dpi=140)
    plt.close(fig)
    example_path = HERE / 'spectrogram-examples.json'
    if example_path.exists():
        assert read(example_path) == example_metadata
    else:
        write(example_path, example_metadata)


def report(summary, inputs, mapping):
    findings = []
    for model in FORMATS:
        full = summary['cohorts']['full']['levels']
        boost = summary['cohorts']['boost_headroom']['levels']
        base = full['g100']['models'][model]['point']
        quiet = full['g010']['models'][model]['point']
        loud_base = boost['g100']['models'][model]['point']
        loud = boost['g200']['models'][model]['point']
        findings.append(f'{model.upper()}: на повній вибірці ×0,1 змінює F1 '
            f'{base["f1"]:.6f} → {quiet["f1"]:.6f}, mAP {base["map"]:.6f} → {quiet["map"]:.6f}; '
            f'Top-1 agreement {quiet["top1"]:.2%}. На headroom-піднаборі ×2 змінює '
            f'F1 {loud_base["f1"]:.6f} → {loud["f1"]:.6f}, '
            f'mAP {loud_base["map"]:.6f} → {loud["map"]:.6f}; Top-1 agreement {loud["top1"]:.2%}.')
    lines = ['# Stage 10 — чутливість стандартної YAMNet до амплітуди PCM', '',
        f'Початковий HEAD: `{summary["initial_head"]}`. Початкове робоче дерево чисте.', '',
        '## Основні спостереження', '', *[line + '\n' for line in findings],
        'Ці числа описують виміряні точки, а не оптимальний gain. '
        'Зміни розпізнаного Top-1 можуть бути значними навіть за близького aggregate F1/mAP; '
        'ці дві групи метрик відповідають на різні запитання.', '',
        '## Методика', '',
        'Локальний експеримент на ПК: public YAMNet 521 FP32 та незмінні ESP-DL W8A16/W16A16. '
        'Квантовані виходи отримані верифікованим FP64 integer reference Stage 6, з незмінними '
        'quantization configs, passive ReLU та sigmoid LUT. Нових апаратних вимірювань немає. '
        'Моделі, Extended 522 та ESP32 не змінювалися; Final Holdout не використовувався.', '',
        'Збережено всі 580 кліпів Stage 7, їхні мітки, авторські групи та повні вікна: '
        'mono mean, resample_poly 16 kHz, window 15600 samples (0,975 с), hop 8000 (0,5 с), '
        'mel 96×64, internal patch hop 48 mel frames. Повторного розбиття або відбору за scores немає. '
        'PCM множиться у float32 після незмінного ресемплінгу, перед frontend; частота, '
        'тривалість і starts не змінюються. Немає AGC, limiter, denoising чи нормалізації.', '',
        'Фіксовані gains: ×0,1 (−20 dB), ×0,5 (−6,0206 dB), ×1 (0 dB), ×2 (+6,0206 dB). '
        'Повна вибірка використана для ослаблення й baseline. Для чистого ×2, за погодженням '
        'користувача, окремо використано всі кліпи з peak <0,5 після ресемплінгу. '
        'У цьому піднаборі всі чотири рівні порівнюються з його власним baseline. '
        'Порівнювати абсолютні метрики різних піднаборів як ефект gain некоректно.', '',
        'На кожному рівні ×0,1 та ×0,5 оцінено по 10 920 вікон для кожного формату; '
        'на ×2 — по 4 532 вікна. Отже, кожен формат виконав 26 372 нові вікна '
        'зі зміненим PCM; baseline описано окремо нижче.', '',
        'У 85 оригінальних кліпах після canonical ресемплінгу є |PCM| ≥1 (зокрема overshoot). '
        'Їх не обрізано й не нормалізовано. `clipping_fraction` визначено як частку |PCM| ≥1: '
        'це цифровий rail/exceedance indicator, а не доказ історичного analog clipping або '
        'flat-top спотворення. Операція saturating clip у цьому експерименті ніде не застосовується. '
        'Після ×2 у дозволеному піднаборі ця частка строго нульова. Peak — максимум '
        'повного кліпу; aggregate RMS і rail fraction зважено за кількістю унікальних PCM samples, '
        'без повторного рахування перекривних вікон. Per-file значення є в `audio.csv`.', '',
        f'Baseline повторно обчислений на всіх 10920 вікнах: max |Δmel| '
        f'{inputs["baseline_max_mel_error"]:.9g}, max |ΔFP32 score| '
        f'{inputs["baseline_max_score_error"]:.9g}, допуск 1e-5. '
        'Для фінальних baseline метрик усіх форматів використано точні архівні передбачення Stage 7.', '',
        'Clip scores — арифметичне середнє window scores. Поріг незмінний: ≥0,5. '
        'Precision/Recall/F1 — micro по відомих clip/class парах шести категорій; '
        'mAP — macro AP цих шести класів з об’єднанням ties, інші 515 міток Unknown. '
        'Top-1, Top-5 та RMSE порівнюють кожен формат з його власним незміненим сигналом '
        'по всіх 521 виходах. Top-5 — середня частка перетину множин із 5 індексів; '
        'ties стабільні за індексом. Agreement не є точністю класифікації.', '',
        '95% CI: paired percentile bootstrap за uploader, 2000 повторів, seed 20261215; '
        'усі кліпи автора лишаються разом. Однакові draws для всіх gains/форматів у межах '
        'піднабору. Undefined precision/mAP не підмінюються нулями; valid repeats збережено в JSON. '
        'CI описують цю вибірку, а не доводять загальну причинність чи статистичну значущість різниць.', '']
    for cohort, result in summary['cohorts'].items():
        lines += [f'## {cohort}: {result["clips"]} кліпів, {result["uploaders"]} авторів', '',
            '| Gain | Формат | Precision | Recall | F1 | mAP | Top-1 | Top-5 | RMSE |',
            '| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for level in result['levels'].values():
            for model, data in level['models'].items():
                point = data['point']
                cells = ['—' if point[k] is None else f'{point[k]:.6f}' for k in QUALITY + STABILITY]
                lines.append(f'| {level["gain"]:g} | {model.upper()} | ' + ' | '.join(cells) + ' |')
        lines += ['', '| Gain | Peak | RMS | Частка |PCM| ≥1 |', '| ---: | ---: | ---: | ---: |']
        # Escape the vertical bars in the table heading to keep valid Markdown.
        lines[-2] = '| Gain | Peak | RMS | Частка abs(PCM) ≥1 |'
        for level in result['levels'].values():
            a = level['audio']
            lines.append(f'| {level["gain"]:g} | {a["peak"]:.7f} | {a["rms"]:.7f} | {a["clipping_fraction"]:.9f} |')
        lines += ['', '### Окремі категорії: F1 / AP', '',
                  '| Gain | Категорія | P / N | FP32 | W8A16 | W16A16 |', '| ---: | --- | --- | ---: | ---: | ---: |']
        for level in result['levels'].values():
            for label, index in mapping.items():
                items = [level['models'][model]['point']['per_class'][str(index)] for model in FORMATS]
                cells = [f'{r["f1"]:.6f} / {r["ap"]:.6f}' if r['f1'] is not None and r['ap'] is not None else 'undefined' for r in items]
                lines.append(f'| {level["gain"]:g} | {label} | {items[0]["positive"]} / {items[0]["negative"]} | ' + ' | '.join(cells) + ' |')
        lines.append('')
    lines += ['## Графіки та дані', '',
        '![F1](f1.png)', '', '![mAP](map.png)', '', '![Top-1](top1.png)', '',
        'Затінення — 95% CI. Лінії з’єднують лише виміряні точки; вони не є '
        'прогнозом між ними або підставою вибирати оптимальний gain.', '',
        '![Log-mel](log-mel.png)', '',
        'Для кожного класу показано той самий кліп і те саме вікно за всіх gains, '
        'зі спільною шкалою кольору в рядку. Правило: перший за manifest eligible позитивний '
        'кліп, вікно з центром найближче до середини першої події цього класу. '
        'Ідентифікатори збережено у `spectrogram-examples.json`; приклади не є додатковими тестами якості.', '',
        'Canonical frontend обчислює log(mel magnitude +0,001). Для додатного PCM gain '
        'лінійна mel magnitude масштабується разом із сигналом, але через фіксований offset '
        'зміна log-mel не є однаковим зсувом біля noise floor. Це пояснює зміну входу '
        'мережі, але не встановлює причину кожної зміни класу. Усі patches для inference '
        'фактично обчислені frontend із PCM; аналітична формула використовується лише в тесті.', '',
        '`metrics.json` містить point estimates, CI, support, per-class Precision/Recall/F1/AP, '
        'stability та аудіорівні. `per-category.csv` містить усі категорії окремо. '
        'У per-category stability та audio використано лише позитивні кліпи даної категорії; '
        'classification Precision/Recall/F1/AP використовують усі відомі позитиви й негативи. '
        'Кліпи з кількома мітками можуть входити до кількох таких descriptive груп. '
        '`target_probability_rmse` додатково порівнює лише вихід відповідного класу '
        'на всіх його відомих позитивних і негативних кліпах. '
        'AP одного класу — відповідний одноелементний mAP. `metrics.csv` — компактна загальна таблиця.', '',
        '## Межі висновків', '',
        'Це числове масштабування наявного сигналу й наявного фонового шуму разом. '
        'Воно не моделює фізичну відстань, SNR іншого середовища, SPL, мікрофон, '
        'реверберацію або реальний AGC. Висновки не переносяться автоматично на Extended 522 '
        'чи роботу ESP32-S3. Reference верифіковано Stage 6 на архівних апаратних входах, '
        'але апаратна тотожність на всіх нових inputs не перевірялася.', '',
        'Stage 7 — ліцензійно та історично відфільтрований DESED public eval; це не випадкова '
        'вибірка всіх побутових звуків. Перетин з YAMNet pretraining, перевикладення й '
        'усі авторські залежності не виключені. Розмітка scoped до шести класів; '
        'середнє по кліпу розмиває короткі події. Boost-піднабір додатково обумовлений '
        'початковим peak; висновок про ×2 стосується лише цього запасу до rail. '
        'Чотири gains не визначають універсальний діапазон інваріантності. '
        'Параметри й пороги не оптимізувалися під класи.', '',
        'Фактичні результати перевірок наведено у [VALIDATION.uk.md](VALIDATION.uk.md). '
        'Відтворення, hashes та статус локальних масивів описані в README. '
        'Попередні результати й атрибуція/ліцензії Stage 7 збережені без змін.', '']
    with (HERE / 'REPORT.uk.md').open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines))


if __name__ == '__main__':
    main()
