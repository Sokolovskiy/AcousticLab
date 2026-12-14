# Drone: окреме дослідження хибних подій

Результат — [REPORT.uk.md](REPORT.uk.md). Пакет ізольований: production-моделі,
реєстр, пороги та GUI не змінюються. Final Holdout і закриті test не читаються.

Канонічний запуск: `runs/run-02`; `run-01` — збережена діагностична спроба,
виключена з вибору через різницю округлення вікон. Revision 2 використовує
робочий `WindowBuffer`, а baseline — робочий `ExtendedYamnetAdapter.predict`.

Команди з кореня AcousticLab, із наявним середовищем за `requirements-lock.txt`:

```powershell
.venv/Scripts/python.exe -X utf8 research/drone_false_alarms_20261214/study.py run --run-name replication-01
.venv/Scripts/python.exe -X utf8 research/drone_false_alarms_20261214/analysis.py analyze --run-name replication-01
.venv/Scripts/python.exe -X utf8 research/drone_false_alarms_20261214/analysis.py reproduce --run-name replication-01
.venv/Scripts/python.exe -m pytest tests research/drone_false_alarms_20261214/test_study.py research/drone_multicopter_v2_20261214/test_v2.py research/drone_v2_review_intake_20261214/test_v2_intake.py -q
.venv/Scripts/python.exe -m pip check
.venv/Scripts/python.exe -X utf8 research/drone_false_alarms_20261214/verify.py --all
git diff --check
```

Нове ім’я run обов’язкове; існуючі runs і завершений звіт не перезаписуються.
`prepare` вже виконано: повторний виклик відмовляє, щоб не змінити frozen manifest.
`finalize.py --run-name run-02` створив завершений звіт, графіки, provenance та
інвентаризацію; не запускайте його повторно в цьому каталозі.
Для нового дослідження з іншим корпусом потрібен новий каталог і протокол.

Перед відтворенням відновіть точні аудіо/моделі за `excluded-artifacts.json` і
перевірте SHA-256. Git не містить великих arrays, моделей або аудіо.
Незалежний backup не підтверджено. При втраті точних моделей метадані не
відновлюють їхніх байтів; перенавчання не гарантує побітового збігу.

`input-lock.json` фіксує revision 2 та успадкований код до канонічного інференсу.
`analysis/code-lock.json` фіксує код до перебору validation. `SHA256.json` — кінцевий
зріз усіх компактних артефактів, крім самого SHA-файлу. Залежності не оновлювалися.
Bootstrap умовний на validation-виборі; незалежного нового test з обома мітками немає.

Атрибуція та ліцензії — [ATTRIBUTION.uk.md](ATTRIBUTION.uk.md), точні джерела
і документи з SHA — `provenance.json`. Результати призначені для внутрішнього
некомерційного дослідження з успадкованими обмеженнями.
