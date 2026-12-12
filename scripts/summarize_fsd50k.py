"""Write the human-readable report from the complete frozen evaluation outputs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/fsd50k'


def main():
    plan = json.loads((OUT/'evaluation-plan.json').read_text(encoding='utf-8'))
    result = json.loads((OUT/'results.json').read_text(encoding='utf-8'))
    models = list(result['results'])
    primary = {n:result['results'][n]['0.3'] for n in models}
    winner = max(models, key=lambda n:primary[n]['mAP'])
    loser = min(models, key=lambda n:primary[n]['mAP'])
    delta = 100*(primary[winner]['mAP']-primary[loser]['mAP'])
    def percent(x): return f'{100*x:.2f}%'
    lines = [
        '# YAMNet FP32 vs EfficientAT MN04 — FSD50K eval', '',
        f"**{winner} має вищий mAP на цьому наборі:** перевага {delta:.2f} відсоткового пункта.", '',
        f"Повний офіційний eval: **{result['files']:,} записів, {result['hours']:.2f} год**, "
        f"**{result['shared_classes']} спільних класів** із 200 класів FSD50K. "
        f"У середньому {result['mean_labels_per_clip']:.2f} позитивних мітки на запис після проєкції. "
        f"Записів без жодної спільної позитивної мітки: {result['no_shared_positive_clips']}; вони теж враховані.", '',
        '## Основні результати', '',
        'Precision/Recall/F1: однаковий заздалегідь фіксований поріг **score ≥ 0.3**. '
        'mAP не залежить від цього порога. Всі значення у відсотках.', '',
        '| Модель | Precision micro | Recall micro | F1 micro | mAP |',
        '|---|---:|---:|---:|---:|',
    ]
    for n, r in primary.items():
        lines.append(f"| {n} | {percent(r['micro']['precision'])} | {percent(r['micro']['recall'])} | {percent(r['micro']['f1'])} | {percent(r['mAP'])} |")
    lines += ['', '| Модель | Precision macro | Recall macro | F1 macro | micro AP |',
              '|---|---:|---:|---:|---:|']
    for n, r in primary.items():
        lines.append(f"| {n} | {percent(r['macro']['precision'])} | {percent(r['macro']['recall'])} | {percent(r['macro']['f1'])} | {percent(r['micro_AP'])} |")
    lines += ['', 'Micro підсумовує TP/FP/FN по всіх парах «запис–клас». Macro усереднює '
              'метрику класів з однаковою вагою. F1 macro — середнє F1 класів, а не гармонійне '
              'середнє вже усереднених Precision/Recall. mAP — середнє покласового Average Precision '
              '(sklearn, ступінчастий інтеграл кривої precision–recall, не трапецієподібна PR-AUC).', '',
              '## Чутливість до порога', '',
              'Пороги 0.1, 0.2, 0.3, 0.5 задані до запуску. Поріг не підбирався за найкращим F1 на eval.', '',
              '| Модель | Поріг | Precision micro | Recall micro | F1 micro |',
              '|---|---:|---:|---:|---:|']
    for n in models:
        for t in ('0.1', '0.2', '0.3', '0.5'):
            r = result['results'][n][t]['micro']
            lines.append(f"| {n} | {t} | {percent(r['precision'])} | {percent(r['recall'])} | {percent(r['f1'])} |")
    lines += ['', '## Як проведено перевірку', '',
              '- Використано всі 10 231 WAV офіційного eval; відбору за результатами моделей не було.',
              '- MD5 обох частин оригінального архіву звірено з офіційним Zenodo record. '
              'При декодуванні кожного WAV перевіряється ZIP CRC. Декодується той самий PCM для обох моделей.',
              '- Початковий звук 44.1 kHz mono; без нормалізації гучності або аугментацій. '
              'Штатні адаптери застосунку перетворюють його до 16 kHz для YAMNet і 32 kHz для EfficientAT.',
              '- Оцінюється весь кліп. YAMNet: середнє sigmoid-оцінок усіх офіційних перекривних фреймів, '
              'з офіційним доповненням кінця. EfficientAT: один forward на спектрограмі повної довжини, sigmoid.',
              '- Класи зіставлено виключно за AudioSet MID. Використано перетин словника FSD50K і словників '
              'обох моделей; інші виходи моделей не вважаються хибнопозитивними. '
              'Офіційні мітки з успадкованими батьківськими класами збережено без змін.',
              f"- AP має позитивну підтримку для {primary[models[0]]['supported_classes']} класів. "
              'Клас без позитивних прикладів мав би AP=null і виключався б із mAP, однаково для обох моделей.',
              '- Ваги не донавчалися, не калібрувалися й не змінювалися; SHA-256 перевірено до та після інференсу.', '',
              '## Виключені класи FSD50K', '',
              '| MID | Клас | Відсутній у |', '|---|---|---|']
    for c in plan['excluded']:
        lines.append(f"| {c['mid']} | {c['name']} | {', '.join(c['missing_from'])} |")
    lines += ['', '## Межі висновку', '',
              'Це порівняння готових AudioSet-моделей на FSD50K без донавчання. '
              'За описом авторів, eval має повну multi-label розмітку в межах свого словника '
              '(можливі людські помилки). Результат не є офіційним 200-класовим FSD50K benchmark, '
              'оскільки тут оцінюється спільний підсловник. Він також не вимірює часову затримку або '
              'якість коротких live-вікон застосунку: мітки набору стосуються цілих кліпів.', '',
              'Фіксований однаковий поріг не означає однакової калібровки двох моделей. '
              'Для загального ранжування використано mAP; для вибору робочого порога потрібен окремий '
              'валідаційний набір. Перевага на цьому наборі не гарантує переваги для кожного класу '
              'чи конкретного мікрофона. Перевірку можливих перевикладених копій між усіма даними '
              'попереднього навчання та FSD50K не проведено.', '',
              '## Відтворення та артефакти', '',
              '```powershell', '.\\.venv\\Scripts\\python.exe scripts/fsd50k_data.py',
              '.\\.venv\\Scripts\\python.exe scripts/evaluate_fsd50k.py',
              '.\\.venv\\Scripts\\python.exe scripts/audit_fsd50k.py',
              '.\\.venv\\Scripts\\python.exe scripts/summarize_fsd50k.py', '```', '',
              '- [План, порядок кліпів, MID та хеші](../reports/fsd50k/evaluation-plan.json)',
              '- [Метрики для всіх порогів](../reports/fsd50k/results.json)',
              '- [Метрики кожного класу](../reports/fsd50k/per-class.csv)',
              '- [Незалежна перевірка метрик](../reports/fsd50k/audit.json): повторна побудова '
              'розмітки з CSV, підрахунок TP/FP/FN і AP зі сортування оцінок без sklearn.',
              '- Сирі оцінки всіх 521/527 виходів: `reports/fsd50k/scores-0.npy`, `scores-1.npy`.',
              '- Розмітка у спільному порядку класів: `reports/fsd50k/truth.npy`; '
              'нативні порядки виходів: `native-labels.json`; тривалості: `durations.npy`.', '',
              'Джерело: [FSD50K, офіційний реліз Zenodo 4060432](https://zenodo.org/records/4060432). '
              'Аудіо та оригінальні метадані з індивідуальними ліцензіями збережені локально; '
              'у звіт аудіофайли не включено.', '']
    target = ROOT/'docs/fsd50k-model-comparison.md'
    target.write_text('\n'.join(lines), encoding='utf-8')
    print(target)
    print('\n'.join(lines[:16]))


if __name__ == '__main__':
    main()
