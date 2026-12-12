# AcousticLab — Research Baseline, 2026-12-12

## Початковий стан

Git-репозиторій відсутній, початкового HEAD немає. Вкладених `.git` не виявлено
під час повного обходу. До завдання: 67 018 файлів, 19 920 767 155 байтів (19,92 GB).
`git ls-remote` успішний і не повернув refs: на момент перевірки віддаленої
історії немає. Push не виконувався.

| Початкова група | Байти |
| --- | ---: |
| models | 12 755 119 825 |
| .venv | 3 618 076 222 |
| research | 2 743 790 830 |
| reports | 531 723 433 |
| tmp | 269 816 072 |

Найбільші файли: `models/validation/fsd50k/FSD50K.eval_audio.z01`
(3 221 225 472 bytes) і `.zip` (3 037 675 767 bytes); вони виключені з Git.

## Виконані зміни

- Створено локальний Git із гілкою `main`; налаштовано `origin`.
- Перероблено кореневий `.gitignore`, прибрано blanket exclusions `models/*` і `reports/`.
- У `research/drone_only_v3/.gitignore` прибрано blanket `runs/`: звіти,
  конфігурації та manifests стали видимими; контроль даних перенесено до кореневих правил.
- Доповнено README структурою, відновленням середовища, тестами й обмеженнями
  нового checkout; попередній корисний текст збережений.
- Створено `AGENTS.md` із постійним workflow, Conventional Commits і забороною автоматичного push.
- Додано `scripts/baseline_audit.py`, `docs/THIRD_PARTY.uk.md`, LICENSE до трьох
  директорій фрагментів TFLM і пакет baseline-доказів.
- Код застосунку, моделі, конфігурації моделей і результати досліджень не
  змінювалися. Наявні файли не видалялися й не переміщувалися.

`.gitignore` виключає Python/IDE caches і середовища, локальні secrets,
аудіо, архіви/parquet датасетів, ваги/checkpoints, NPY/NPZ, щільні score CSV,
ESP-IDF build outputs, managed components, завантажені deps, локальні sessions,
`tmp` та `output`. Весь `research` не виключений. Код, tests, locks, registry,
profiles, reports, компактні метрики, manifests, SHA-256, ліцензії й attribution
залишені під контролем версій. PNG включені як наявні ілюстрації досліджень/UI;
ваги й firmware binaries у звичайний Git не додавалися.

## Артефакти й відтворюваність

`file-sha256.csv`: 8 490 початкових файлів, 15 657 164 097 байтів.
Повторна перевірка: **8 490 / 8 490 без змін** (`preservation-verification.json`).
Зріз не включає середовища/кеші/активний build, журнали та три навмисно змінені
документаційні/ignore-файли.

`excluded-artifacts.csv`: **7 494 виключені файли**, індивідуальні шляхи,
розміри, SHA-256, призначення та можливість відновлення. Серед них:
зареєстровані моделі `models/`, Extended V1/V2, V3 candidates, Extended formats,
QAT checkpoints, локальні аудіодані, архіви датасетів, prepared inputs,
архівні firmware binaries, predictions/features і локальні sessions.
Незалежних резервних копій не підтверджено; без них локальна втрата даних
може зробити історичний baseline невідновлюваним.

Стратегія: [ARTIFACTS.uk.md](ARTIFACTS.uk.md). Git LFS не налаштовувався.
Рекомендовано приватне versioned/immutable сховище для моделей і evidence,
окреме сховище датасетів; LFS можливий для вибраного runtime-набору після
перевірки ліцензій і окремого дозволу на upload.

## Перевірки

- `python -m pytest -q`: **132 passed, 66 warnings, 78.05 s**; без skips/failures.
- GUI smoke: offscreen MainWindow, реальне завантаження `extended_fp32`,
  522 класи, Start доступний, capture/engine не запущені; PASS.
- `python -m pip check`: `No broken requirements found`.
- 39 SHA-256 порівнянь із наявними registry/assets/manifest hashes: усі PASS
  (`model-integrity.json`); це не лише новостворені контрольні суми.
- Повторне хешування 8 490 початкових файлів: 0 розбіжностей.

`git diff --cached --check` з коректним розпізнаванням Windows CRLF виявив
2 086 наявних whitespace-зауважень у 9 історичних/сторонніх файлах.
У документації та скрипті цього завдання таких зауважень немає. Історичні
байти збережені; форматування стороннього коду й завершених доказів не
виправлялося. Повний розподіл — `whitespace-check.json`; перевірку не обходили.

Деталі: `pytest.txt`, `smoke.txt`. Попередження стосуються наявних
Torch/Torchvision/random deprecations; сторонні функціональні проблеми не виправлялися.

## Secrets, персональні дані та ліцензії

Евристичний текстовий scan на private keys, GitHub tokens, AWS access keys,
Google API keys і credential assignments не виявив секретів. Локальні sessions
виключені; scan не гарантує вичерпного виявлення. У наявних доказах є публічні
адреси авторів/джерел, upstream commit identities і локальні шляхи користувача;
вони не переписувалися. Commit author використовує вже налаштовані Git name/email.
Перед майбутнім публічним push слід переглянути ці метадані та зображення.

Збережено MIT для EfficientAT і Apache-2.0 для YAMNet/TFLM, dataset licenses,
notices і manifests. Кореневу ліцензію власного коду власник не визначив;
право розповсюджувати кожне аудіо чи похідну модель не підтверджено.
Деталі: `docs/THIRD_PARTY.uk.md`.

## Обмеження

Baseline перевірено в існуючому Windows/Python 3.11 середовищі; чиста інсталяція
на іншому ПК не виконувалася. Без виключених assets усі інтеграційні тести й
запуск default-моделі з нового clone не гарантовані. Installer не відновлює
весь похідний research-набір. Фізичні microphone/loopback/playback, ESP32 та
нова незалежна оцінка якості тут не перевірялися. Навчання, квантування,
оптимізація й нові дослідження не запускалися.

## Ідентифікація baseline

Remote: `https://github.com/Sokolovskiy/AcousticLab.git`.
Commit message: `chore: establish AcousticLab research baseline`.
Локальний annotated tag: `v0.1.0-research-baseline`.
Commit hash і фактичний фінальний Git-стан наведені в повідомленні про завершення;
hash також доступний через `git rev-list -n 1 v0.1.0-research-baseline`.
Повний список staged paths/bytes до коміту: `staged-files.csv` (крім самого CSV).
