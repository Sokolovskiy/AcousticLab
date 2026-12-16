# Перевірка підсумку Stage 11

Основний результат — [єдиний технічний звіт](REPORT.uk.md). Початковий HEAD:
`4af141d168d33164852e39ea6e03f919c814c4bd`. Нових експериментів немає.

З кореня AcousticLab, Python 3.11+; тільки standard library:

```powershell
.venv/Scripts/python.exe research/esp32s3_stage11_20261216/audit.py
git diff --check
git diff --exit-code 4af141d168d33164852e39ea6e03f919c814c4bd -- . ':(exclude)research/esp32s3_stage11_20261216'
```

Без --output аудит тільки читає дані й друкує підсумок. Для збереження
нового результату додати `--output <NEW_JSON_PATH>`; перезапис заборонено.
Оригінальний результат Stage 11 — integrity.json. Перевіряються manifests
усіх Stage 1–10.1 та окремого мовлення, bytes/SHA-256 включених артефактів,
локальні посилання звіту й незмінність старих tracked файлів.
Потрібні точні локальні виключені артефакти; їх відсутність є помилкою,
а не приводом повторно запускати експеримент. Final Holdout не читається.

Stage 11 manifest має відносні до цього каталогу paths та bytes/SHA-256
всіх нових файлів, крім себе. Його перевірка (без імпорту experiment code):

```powershell
@'
import hashlib, json
from pathlib import Path
base = Path('research/esp32s3_stage11_20261216')
manifest = json.loads((base / 'manifest.json').read_text(encoding='utf-8'))
for name, expected in manifest['files'].items():
    path = base / name
    with path.open('rb') as stream:
        actual = dict(bytes=path.stat().st_size, sha256=hashlib.file_digest(stream, 'sha256').hexdigest())
    assert actual == expected, name
print('Stage 11 manifest: PASS')
'@ | .venv/Scripts/python.exe -
```

Audit не підтверджує наукову повноту старих manifests або зовнішню резервну
копію. Підсумок не містить нових моделей, firmware, audio або dense arrays.
Історичні експериментальні тести навмисно не повторюються згідно з поточним
обмеженням; їхні зафіксовані результати наведені з посиланнями у звіті.
