"""Persist paired metrics, shared-scale plots and a Ukrainian technical report."""
import csv

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from experiment import HERE, ROOT, FILES, FORMATS, RATE, WINDOW, read, write, rank, comparison


def load_scores(filename, scheme):
    scores = np.load(HERE / f'prepared/{filename[:-4]}-{scheme}.npy').astype(np.float64)
    if scheme != 'fp32':
        scores *= read(HERE / f'{scheme}.json')['output_scale']
    assert scores.shape == (19, 521) and np.isfinite(scores).all()
    assert (scores >= 0).all() and (scores <= 1).all()
    return scores


def main():
    inputs = read(HERE / 'inputs.json')
    with (ROOT / 'models/yamnet_class_map.csv').open(encoding='utf-8-sig', newline='') as stream:
        classes = list(csv.DictReader(stream))
    assert len(classes) == 521 and all(int(row['index']) == i for i, row in enumerate(classes))
    speech = next(i for i, row in enumerate(classes) if row['display_name'] == 'Speech')
    assert classes[speech]['mid'] == '/m/09x0r'
    write(HERE / 'class-map.json', classes)
    scores = {(scheme, filename): load_scores(filename, scheme) for scheme in FORMATS for filename in FILES}

    def top5(values):
        return [dict(index=int(index), mid=classes[index]['mid'], name=classes[index]['display_name'],
                     score=float(values[index])) for index in rank(values)]

    rows, windows, cross = [], [], []
    for scheme in FORMATS:
        baseline = scores[scheme, FILES[0]]
        for filename, audio in zip(FILES, inputs['records']):
            values = scores[scheme, filename]
            rows.append(dict(format=scheme, filename=filename, speech_mean=float(values[:, speech].mean()),
                             speech_min=float(values[:, speech].min()), speech_max=float(values[:, speech].max()),
                             **comparison(baseline, values), peak=audio['peak'], rms=audio['rms'],
                             clip_top5=top5(values.mean(axis=0))))
            cross.append(dict(format=scheme, filename=filename,
                              **comparison(scores['fp32', filename], values)))
            for index, start in enumerate(inputs['starts_samples']):
                windows.append(dict(format=scheme, filename=filename, window=index, start_sample=start,
                                    start_seconds=start / RATE, end_seconds=(start + WINDOW) / RATE,
                                    speech_score=float(values[index, speech]), top5=top5(values[index]),
                                    **comparison(baseline[index:index+1], values[index:index+1])))
    write(HERE / 'metrics.json', dict(paired_with='original.wav in the same model format',
          top5_definition='Mean per-window intersection size / 5; stable index tie break',
          rmse_definition='sqrt(mean squared difference over 19 paired windows and all 521 outputs)',
          clip_top5_definition='Top-5 of arithmetic mean scores over the 19 windows',
          records=rows, same_audio_vs_fp32=cross))
    write(HERE / 'per-window.json', windows)
    columns = [key for key in rows[0] if key != 'clip_top5']
    with (HERE / 'metrics.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        writer.writerows({key: row[key] for key in columns} for row in rows)
    centers = (np.array(inputs['starts_samples']) + WINDOW / 2) / RATE
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, sharey=True, layout='constrained')
    for ax, scheme in zip(axes, FORMATS):
        for filename in FILES:
            ax.plot(centers, scores[scheme, filename][:, speech], marker='.', label=filename)
        ax.set(title=scheme.upper(), ylabel='Speech score', ylim=(0, 1))
        ax.grid(alpha=.25)
    axes[0].legend(ncol=2)
    axes[-1].set_xlabel('Window center (s); window 0.975 s, hop 0.5 s')
    fig.savefig(HERE / 'speech-time.png', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(3, 4, figsize=(18, 10), layout='constrained')
    for i, scheme in enumerate(FORMATS):
        for j, filename in enumerate(FILES):
            values = scores[scheme, filename].mean(axis=0)
            selected = rank(values)[::-1]
            ax = axes[i, j]
            bars = ax.barh(range(5), values[selected], color=f'C{j}')
            ax.set_yticks(range(5), [classes[k]['display_name'] for k in selected], fontsize=8)
            ax.set(xlim=(0, 1), title=f'{scheme.upper()} / {filename}', xlabel='Mean score')
            ax.bar_label(bars, fmt='%.3f', fontsize=8)
    fig.savefig(HERE / 'top5.png', dpi=150)
    plt.close(fig)
    spectrograms = np.load(HERE / 'prepared/spectrograms.npy')
    low, high = float(spectrograms.min()), float(spectrograms.max())
    fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True, layout='constrained')
    for ax, filename, mel in zip(axes, FILES, spectrograms):
        image = ax.imshow(mel.T, origin='lower', aspect='auto', vmin=low, vmax=high,
                          extent=(0, (mel.shape[0] - 1) * .01 + .025, 0, 64), cmap='magma')
        ax.set(title=filename, ylabel='Mel band')
    axes[-1].set_xlabel('Time (s)')
    fig.colorbar(image, ax=axes, label='ln(mel magnitude + 0.001)')
    fig.savefig(HERE / 'log-mel.png', dpi=150)
    plt.close(fig)
    write(HERE / 'plot-config.json', dict(log_mel_vmin=low, log_mel_vmax=high,
          log_mel_shape=list(spectrograms.shape), scale='One global scale for all four files',
          speech_times='Window centers', top5_xlim=[0, 1]))
    lines = ['# Stage 10.1 — вплив gain та limiter на YAMNet', '',
             'Досліджено чотири похідні **одного** 10-секундного фізичного запису людської мови '
             'INMP441 зі Stage 9.1. Це парний описовий експеримент; 19 вікон перекриваються '
             'і не є незалежними прикладами. Precision, Recall, F1 та mAP не обчислюються.', '',
             '## Методика', '',
             'Стандартна публічна YAMNet, 521 вихід: FP32 та незмінні W8A16/W16A16. '
             'Використано той самий vendor frontend, ваги, frozen quantization configs та '
             'FP64 diagnostic reference, що й Stage 10. Це виміряні результати виконання на CPU; '
             'нових апаратних вимірювань ESP32 немає. Моделі, Extended 522, прошивку й попередні '
             'дослідження не змінено. Final Holdout не використано.', '',
             'SHA-256 кожного WAV звірено з manifest Stage 9.1; mono WAV PCM_24, 16 кГц, '
             '160 000 відліків у кожному. Float32 decoding використовує стандартну шкалу PCM '
             'відносно full scale, без нормалізації за peak/RMS. Додаткових gain, denoising, '
             'resampling або limiter немає. Джерельний limiter уже закладено у WAV Stage 9.1.', '',
             'Вікна: 15 600 відліків (0,975 с), початки 0…9 с із кроком 8000 відліків (0,5 с). '
             'Останні 400 відліків (25 мс) не класифікуються; padding немає. Mel patch 96×64, '
             'internal patch hop 48 mel frames. Peak/RMS обчислено за всім WAV у лінійних одиницях '
             'full scale; log-mel для ілюстрації обчислено на всьому WAV.', '',
             'Speech — індекс 0, MID `/m/09x0r`. Середнє/min/max — по 19 вікнах. '
             'Top-5 запису — ранжування середніх scores усіх 521 класів. Top-1 agreement — '
             'частка однакових переможців парних вікон; Top-5 agreement — середнє |A∩B|/5. '
             'RMSE — по всіх 19×521 outputs. Baseline — original.wav того самого формату. '
             'Нічиї розв’язуються за меншим індексом класу. Додаткові exact-set agreement та '
             'порівняння того самого WAV з FP32 збережено в JSON.', '',
             '## Результати', '',
             '| Формат | WAV | Speech mean | min | max | Top-1 | Top-5 | RMSE | Peak | RMS |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in rows:
        lines.append('| {format} | {filename} | {speech_mean:.6f} | {speech_min:.6f} | {speech_max:.6f} | '
                     '{top1_agreement:.2%} | {top5_agreement:.2%} | {rmse:.6f} | {peak:.6f} | {rms:.6f} |'.format(**row))
    lines += ['', '### Top-5 за середніми scores', '']
    for row in rows:
        labels = '; '.join(f"{item['name']} ({item['score']:.6f})" for item in row['clip_top5'])
        lines.append(f"- **{row['format']} / {row['filename']}**: {labels}.")
    lines += ['', '## Графіки', '', '![Speech у часі](speech-time.png)', '',
              '![Порівняння Top-5](top5.png)', '', '![Log-mel зі спільною шкалою](log-mel.png)', '',
              '## Інтерпретація та межі', '',
              'У всіх 12 комбінаціях Speech є Top-1 за середніми scores. Для FP32 середній '
              'Speech score: 0,413 → 0,725 (fixed ×8), 0,805 (limiter ×16), 0,813 (limiter ×64). '
              'Для W8A16: 0,464 → 0,755 / 0,835 / 0,817; для W16A16: '
              '0,400 → 0,726 / 0,800 / 0,811. Отже, перехід limiter ×16 → ×64 '
              'не дає монотонного зростання середнього score у всіх форматах. '
              'Top-1 agreement похідних становить 57,89–73,68%, Top-5 agreement — '
              '54,74–61,05%. Зростання Speech score супроводжується зміною інших класів: '
              'Silence є в Top-5 baseline усіх форматів і виходить із Top-5 усіх похідних. '
              'Clipping аудіо за |PCM|≥1 та clipping INT16 mel input не виявлено.', '',
              'Підсилення та динамічний limiter змінюють рівень сигналу й log-mel представлення, '
              'тому їхній вплив оцінюється за фактичними scores та парними розбіжностями. '
              'Позначення ×16/×64 є налаштуванням limiter у Stage 9.1, а не постійним фактичним '
              'підсиленням кожного відліку. Peak обох limiter-файлів ≈0,125; їхній RMS близький '
              'до fixed ×8. Самого номінального gain недостатньо для пояснення результатів.', '',
              'Зміна Speech score не є доказом зміни якості класифікації або ймовірності '
              'правильної розмітки. Agreement вимірює стабільність, а не точність. '
              'Цей один запис не визначає найкращий gain/limiter для інших голосів, шумів, '
              'відстаней чи Extended 522. Висновків про загальну якість і hardware performance немає.', '',
              '## Відтворюваність', '',
              'Команди — у README.uk.md; точні версії — у двох pip-lock файлах, SHA-256, '
              'розміри та умови відновлення — у manifest.json. Усі 521 outputs кожного '
              'вікна збережено локально в prepared/. Незалежна зовнішня резервна копія '
              'WAV, моделей та масивів не підтверджена. Нових завантажень не виконано.', '']
    with (HERE / 'REPORT.uk.md').open('x', encoding='utf-8', newline='\n') as stream:
        stream.write('\n'.join(lines))
    print('Saved 12 metric rows, 228 per-window rows and three plots')


if __name__ == '__main__':
    main()
