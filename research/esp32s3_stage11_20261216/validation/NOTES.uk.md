# Журнал перевірки документації

Перший запуск нового audit.py зупинився через неправильне розташування
manifest Stage 9.1: фактичний шлях `results/manifest.json`, а не
`manifest.json` у корені етапу. Це помилка нового аудитора Stage 11.
Виправлено тільки шлях у новому audit.py. Порожній незавершений output
першої спроби збережено як incomplete-audit.json; він не є результатом аудиту.
Жодних попередніх артефактів не змінено.

Фінальний запуск:

```powershell
.venv/Scripts/python.exe research/esp32s3_stage11_20261216/audit.py --output research/esp32s3_stage11_20261216/integrity.json
```

Exit code 0: 3072 unique files, 4611999179 bytes, failures=[], passed=true,
previous_tracked_unchanged=true. Деталі 21 manifests і 22 локальних посилань
збережені в integrity.json. Це тільки read-only хешування, без inference,
декодування аудіо, фізичних вимірювань, доступу до плати або Final Holdout.

Після завершення тексту повторно виконуються read-only audit, Python syntax
parse, перевірка власного manifest і Git whitespace/scope/staging checks.
Історичні suites не повторюються: вони запускали б досліди, що прямо
заборонено поточним завданням. Результати попередніх suites не називаються
новими тестами Stage 11.
