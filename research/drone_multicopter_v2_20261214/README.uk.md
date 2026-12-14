# Drone v2 — окремий дослідницький пакет

Фактичний результат і межі висновку: [REPORT.uk.md](REPORT.uk.md).
Початковий HEAD і залежності: `initial-state.json`, `requirements-lock.txt`.
Цей пакет не реєструє моделі й не змінює робочий застосунок.

## Людська черга

```powershell
.venv/Scripts/pythonw.exe -X utf8 research/drone_multicopter_v2_20261214/review_queue.py
```

Три дизелі та повний 69-секундний DJI-ролик. Передбачення приховані, початкові
мітки Unknown. Прослухайте повністю, позначте Drone та підтверджені інтервали.
Для DJI окремо занотуйте часові межі мовлення й неоднозначних ділянок у коментарі.
Усі чотири апарати ролика залишаються однією development-групою. Права на ролик
не встановлено, людська розмітка не знімає карантин.

Відповіді зберігаються в `review/local-review/default/`, окремо від попередньої
черги й завершеного експерименту. Вони не запускають навчання автоматично.
Невідомі фонові категорії попередніх дев’яти Negative не змінюйте припущеннями.

## Відтворення FP32

Відновіть точні локальні входи з manifest та `excluded-artifacts.json` і перевірте
SHA-256. Збережених у Git метаданих недостатньо для відновлення втрачених байтів
моделей/аудіо; незалежний backup не підтверджено. Первинні archive member, SHA-256
і source crop/channel — `acquisition.json`; точні джерельні WAV можна повторно
отримати через bounded range reader і відновити тим самим `soundfile` за lock.
Початкові ZIP Range-байти теж інвентаризовані. Повторне навчання не гарантує
побітової тотожності експортованої моделі.

```powershell
.venv/Scripts/python.exe -X utf8 research/drone_multicopter_v2_20261214/run.py --run-name replication-01
```

Нове ім’я обов’язкове: завершені/frozen runs не перезаписуються. Успішний запуск —
`runs/pilot-03/`; `pilot-01` зберігає кеш і початкову невдалу підготовку з
непортативним Windows-іменем. `pilot-02` зупинено до вибору моделі: успадкований
`class_weight=balanced` змінював рівні внески груп додатковим класовим множником.
Канонічний `pilot-03` використовує лише ваги груп/записів, `class_weight=None`.
`source-snapshot/*.py.txt` зберігає точний код відповідно до input-lock кожної спроби.

## Перевірки

```powershell
.venv/Scripts/python.exe -m pytest tests research/drone_multicopter_20261213/test_drone_multicopter.py research/drone_manual_review_20261213/test_manual_review.py research/drone_review_intake_20261213/test_intake.py research/drone_multicopter_v2_20261214/test_v2.py -q
.venv/Scripts/python.exe -m pip check
git diff --check
```

`metric-reproduction.json` містить повторну перевірку всіх збережених validation
метрик із scores/windows, а `weight-preservation.json` кожного кандидата —
побітове порівняння backbone і 521 початкової колонки. Великі артефакти не входять
до звичайного Git. Final Holdout не є джерелом прикладів або контрприкладів.
FP16/PTQ/INT16×8/QAT і апаратна перевірка ESP32-S3 залишаються окремими етапами.
