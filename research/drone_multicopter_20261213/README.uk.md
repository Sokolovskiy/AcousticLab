# Drone: електричні мультикоптери

Фактичний результат — [REPORT.uk.md](REPORT.uk.md). Це **пілот, кандидат не прийнятий**.
На validation recall вікон зріс з 2,82% до 9,32% за незбільшеної кількості хибних подій;
якість залишається низькою. Незалежного test з обома мітками немає, FPV і частина
складних негативів потребують перевірки. Робочі моделі не замінено.

## Пакет доказів

- `manifest.json`, `data-audit.json`, `acquisition-selection.json`: склад, походження, групи й прогалини.
- `protocol.json`: метрики, правила подій, обмеження добору порога та bootstrap.
- `runs/pilot-01/`: baseline, три FP32-кандидати, validation-метрики й PR-криві, frozen selection.
- `runs/pilot-01/source-snapshot/`: точні навчальні версії Python-файлів як `*.py.txt`; SHA-256 звіряються з `input-lock.json`.
- `preservation-verification.json`: 1561 початковий захищений файл без змін.
- `excluded-artifacts.json`: локальні великі артефакти, SHA-256 і відновлення; незалежна резервна копія не підтверджена.
- `SHA256.json`: контрольні суми компактного пакета; великі артефакти інвентаризовано окремо.

## Відтворення навчання

Потрібні наявне Python 3.11 середовище з версіями з `initial-state.json`, контрольний
checkpoint і baseline bundle, а також усі аудіофайли з manifest за точними шляхами та SHA-256.
Git не містить ваг і аудіо. Джерельні URL, archive members, revisions і ліцензії збережені
в manifest, source metadata та review queue; доступність URL не замінює резервну копію.

Із кореня репозиторію:

```powershell
.venv/Scripts/python.exe -X utf8 research/drone_multicopter_20261213/verify_reserved.py
.venv/Scripts/python.exe -X utf8 research/drone_multicopter_20261213/run.py --run-name another-run
.venv/Scripts/python.exe -m pytest tests research/drone_multicopter_20261213/test_drone_multicopter.py -q
```

Нове ім’я run обов’язкове. `sources.py` і `prepare.py` виконували первинний acquisition;
не запускайте їх поверх завершеного пакета. Новий склад корпусу потребує окремого експерименту.
Вибір порога й моделі вже використав validation; повтор того самого recipe не створює незалежного тесту.
FP16/PTQ INT8/INT16×8/QAT INT8 відкладено до проходження умов якості FP32 і незалежного оцінювання.

## Ручна перевірка

`negative-review-queue.json` містить 9 записів із дозволених Development/Validation.
Потрібно прослухати повністю та явно позначити інтервали Drone: присутній / відсутній / невідомо.
Поточні мітки `null`, `verified=false`; вони не використані для навчання або метрик.
Категорія іншого звуку сама собою не доводить відсутності мультикоптера.

`fpv-review-queue.json` містить представницькі фрагменти чотирьох master-записів з окремого
архіву. Потрібна перевірка походження, реальності запису, чутності й ліцензій. До цього
матеріал залишається в карантині; прослуховування саме по собі не встановлює права використання.

## Перевірки

Фінальний запуск: **164 passed**, без failures, errors або skips; 66 наявних попереджень
залежностей. Журнал — `regression-tests-final.txt`, JUnit — `tests-final.xml`.
`pip check` пройдено. Невдала перша спроба збору тестів через однакові назви модулів
збережена у `regression-tests.txt`; файл тестів перейменовано, набір повторно виконано повністю.
