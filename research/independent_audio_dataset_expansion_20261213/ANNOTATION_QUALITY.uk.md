# Якість анотацій

Кількісні дані: `annotation-quality.json`, `class-coverage.json`.
Ручна перевірка AcousticLab: 0/1156. Статус усіх записів pending.
Первинні анотації, канонічний mapping і порожній human-reviewed store розділено.
2321 сирих подій → 1363 mapped;
958 залишено без припущень про canonical labels.
Часові інтервали виміряної тривалості валідні, але не перевірені слуханням.

- Children shouting: 3 Positive, 9 Negative; split support — `annotation-quality.json`.
- Walk, footsteps: 42 Positive, 7 Negative; split support — `annotation-quality.json`.
- Wind: 24 Positive, 9 Negative; split support — `annotation-quality.json`.
- Car: 7 Positive, 1 Negative; split support — `annotation-quality.json`.
- Car passing by: 10 Positive, 2 Negative; split support — `annotation-quality.json`.
- Dishes, pots, and pans: 8 Positive, 7 Negative; split support — `annotation-quality.json`.
- Cutlery, silverware: 8 Positive, 7 Negative; split support — `annotation-quality.json`.
- Water tap, faucet: 6 Positive, 9 Negative; split support — `annotation-quality.json`.

Ці класи придатні лише для умовних метрик на TUT у його цільовому словнику;
незалежного support за всіма частинами немає. Для решти класів не вистачає
достовірних негативів. Unknown маскується, а не перетворюється на Negative.
Детальний протокол, семантичні обмеження та прогалини — `REPORT.uk.md`.
