"""Build the validation-threshold report from frozen selections and audited test metrics."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/fsd50k-thresholds'


def main():
    frozen=json.loads((OUT/'frozen-thresholds.json').read_text())
    result=json.loads((OUT/'test-results.json').read_text())
    completion=json.loads((OUT/'validation-inference.json').read_text())
    assert all(r['independently_verified'] for r in result['models'].values())
    pct=lambda x:f'{100*x:.2f}%'
    lines=['# Підбір порогів YAMNet FP32 та EfficientAT MN04', '',
           '**Пороги підібрано виключно на офіційному FSD50K val; тестовий eval використано після фіксації порогів.**', '',
           f"Валідація: 4 170 записів, {completion['hours']:.2f} год. Тест: ті самі 10 231 записів, "
           '27.85 год, 188 спільних класів. Ваги, препроцесинг і спосіб об’єднання оцінок не змінювалися.', '',
           '## Вибрані пороги', '',
           '| Модель | Поріг | F1 micro на val при 0.3 | F1 micro на val при вибраному порозі |',
           '|---|---:|---:|---:|']
    for n,r in frozen['models'].items():
        lines.append(f"| {n} | {r['threshold']:.3f} | {pct(r['baseline_validation']['f1'])} | {pct(r['validation']['f1'])} |")
    lines += ['', 'Вибір: один глобальний поріг для кожної моделі, максимум micro-F1 на всіх парах '
              '«валідаційний кліп–спільний клас». Сітка 0.000–1.000 з кроком 0.001, '
              'правило детекції `score >= threshold`. При однаковому максимальному F1 береться '
              'найвищий поріг. Ці правила записані до запуску підбору; оптимізації на eval не було.', '',
              '## Перевірка на незміненому eval', '',
              '| Модель | Поріг | Precision micro | Recall micro | F1 micro | Зміна F1 проти 0.3 |',
              '|---|---:|---:|---:|---:|---:|']
    for n,r in result['models'].items():
        b=r['baseline']['micro'];s=r['selected']['micro']
        lines.append(f"| {n} | 0.300 | {pct(b['precision'])} | {pct(b['recall'])} | {pct(b['f1'])} | — |")
        lines.append(f"| {n} | **{r['threshold']:.3f}** | {pct(s['precision'])} | {pct(s['recall'])} | **{pct(s['f1'])}** | {100*r['f1_micro_delta']:+.2f} в.п. |")
    lines += ['', '| Модель, вибраний поріг | Precision macro | Recall macro | F1 macro | Зміна F1 macro |',
              '|---|---:|---:|---:|---:|']
    for n,r in result['models'].items():
        s=r['selected']['macro']
        lines.append(f"| {n}, {r['threshold']:.3f} | {pct(s['precision'])} | {pct(s['recall'])} | {pct(s['f1'])} | {100*r['f1_macro_delta']:+.2f} в.п. |")
    lines += ['', 'Micro рахує всі TP/FP/FN разом; macro усереднює метрику кожного класу з однаковою вагою. '
              'Оптимізувався саме micro-F1. Зниження порога змінює баланс Precision/Recall, а не ваги моделі '
              'чи її sigmoid-оцінки.', '']
    for n,r in result['models'].items():
        lines.append(f"- {n}: mAP **{pct(r['selected']['mAP'])}**, без змін від попереднього тесту.")
    winner=max(result['models'],key=lambda n:result['models'][n]['selected']['micro']['f1'])
    lines += ['', f'Найвищий тестовий micro-F1 після незалежного підбору порогів має **{winner}**. '
              'mAP не залежить від порога, тому покращення F1 не є покращенням ранжування оцінок.', '',
              '## Дані, ізоляція та перевірки', '',
              '- Взято всі рядки `dev.csv`, у яких `split=val`; train не використано. '
              'Валідаційний набір не має спільних ID або авторів записів із eval (перевірено за метаданими).',
              '- Розмітку звірено з офіційним ZIP ground truth, контрольну суму якого перевірено за Zenodo. '
              'WAV отримано з незмінної ревізії дзеркала Hugging Face; розмір і CRC32 кожного WAV '
              'збігаються з відповідним записом центрального каталогу офіційного dev-архіву. '
              'Збережено SHA-256 усіх використаних WAV. Повні dev-архіви не завантажувалися, '
              'їхні MD5 цілком не перевірялися.',
              '- Штатні адаптери: той самий оригінальний PCM, YAMNet — середнє офіційних фреймів повного кліпу; '
              'EfficientAT — forward повного кліпу. Спільні класи зіставлено за MID, як у попередньому тесті.',
              '- Вибір порогів і тестова перевірка виконуються окремими скриптами. '
              'Скрипт вибору не читає тестових оцінок. Пороги та хеші валідаційних даних '
              'збережено до завантаження тестових оцінок скриптом перевірки.',
              '- Використано незмінені збережені нативні оцінки попереднього eval; '
              'повторно відновлено розмітку з офіційного CSV, підтверджено збіг baseline при 0.3, '
              'повторно перевірено AP. Precision/Recall/F1 незалежно звірено з прямим підрахунком TP/FP/FN.',
              '- SHA-256 ваг, коду адаптерів і тестових score-файлів перевірено; '
              'підбір не змінює ваги чи попередні результати.', '',
              '## Межі застосування', '',
              'За описом авторів FSD50K, частина val має неповну розмітку. '
              'Присутній, але не позначений звук при підборі може рахуватися як false positive; '
              'тому знайдені пороги не гарантовано оптимальні на повністю розміченому eval. '
              'Тестовий eval автори позначають як exhaustively labeled у межах його словника.', '',
              'Пороги оцінено для повних кліпів і цих 188 класів. Вони не валідовані для коротких '
              'live-вікон застосунку, іншого набору класів або іншого акустичного середовища. '
              'Нижчий поріг означає більше детекцій, включно з хибними. '
              'Покращення оцінюється на тому самому, вже відомому з попереднього порівняння eval; '
              'новим закритим тестом він не є, але його результати не використовувалися в цьому алгоритмі вибору порогів.', '',
              '## Відтворення', '', '```powershell',
              '.\\.venv\\Scripts\\python.exe scripts/prepare_fsd50k_val.py',
              '.\\.venv\\Scripts\\python.exe scripts/infer_fsd50k_val.py',
              '.\\.venv\\Scripts\\python.exe scripts/select_fsd50k_thresholds.py',
              '.\\.venv\\Scripts\\python.exe scripts/evaluate_fsd50k_thresholds.py',
              '.\\.venv\\Scripts\\python.exe scripts/audit_fsd50k_thresholds.py',
              '.\\.venv\\Scripts\\python.exe scripts/summarize_fsd50k_thresholds.py', '```', '',
              '- [Зафіксовані пороги й валідаційні метрики](../reports/fsd50k-thresholds/frozen-thresholds.json)',
              '- [План валідації](../reports/fsd50k-thresholds/validation-plan.json)',
              '- [Крива F1 на всіх валідаційних порогах](../reports/fsd50k-thresholds/validation-threshold-curve.csv)',
              '- [Повні тестові метрики](../reports/fsd50k-thresholds/test-results.json)',
              '- [Покласові тестові метрики](../reports/fsd50k-thresholds/test-per-class.csv)',
              '- [Незалежна перевірка вибору порогів повним перебором сітки](../reports/fsd50k-thresholds/threshold-audit.json)',
              '- [Маніфест походження аудіо](../reports/fsd50k-thresholds/validation-data.json)',
              '- [Маніфест інференсу та хеші](../reports/fsd50k-thresholds/validation-inference.json)', '',
              'Джерела: [офіційний FSD50K](https://zenodo.org/records/4060432), '
              '[стаття FSD50K, розділи III-H і IV](https://signalprocessingsociety.org/sites/default/files/uploads/publications_resources/docs/FSD50KFonseca.pdf), '
              '[дзеркало, зафіксована ревізія](https://huggingface.co/datasets/Fhrozen/FSD50k/tree/ccf1acaff12f3f4a4c10052dddafbb6d22152c9b).', '']
    target=ROOT/'docs/fsd50k-threshold-tuning.md'
    target.write_text('\n'.join(lines),encoding='utf-8')
    print(target)
    print('\n'.join(lines[:30]))


if __name__=='__main__':main()
