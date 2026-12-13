# Незалежний аудіокорпус: розширення 13.12.2026

Результат і всі обмеження — [REPORT.uk.md](REPORT.uk.md). Джерела та права —
[SOURCES.uk.md](SOURCES.uk.md), [ATTRIBUTION.uk.md](ATTRIBUTION.uk.md).
Це підготовка корпусу для YAMNet Extended 522 без нового інференсу.
Первинні невеликі документи/анотації джерел збережено byte-exact у
`sources/text-artifacts.json` із SHA-256 кожного файла, включно з оригінальними
CRLF та пробілами. `source_texts.py` відновлює їх до локальних шляхів без
перезапису; `verify.py` автоматично перевіряє/відновлює цей контейнер.
Остаточний зріз — `v2/`; незмінний початковий v1 збережено в корені цього етапу.
Пріоритет із AGENTS.md: повсякденні, природні, побутові, людські та механічні
звуки. Спеціалізовані музичні корпуси більше не завантажуються; вже наявні
FMA записи й природний музичний фон залишені. Музичні класи залишаються у 522.

## Вхідні й вихідні дані

Батьківський етап `../independent_audio_dataset_20261213/` не змінюється.
`v2/dataset-manifest.json` містить старі 677 рядків та прийняті нові першоджерела;
split manifests у `v2/` мають версію `expansion-20261213-v2`. Канонічна карта незмінна.
Сирі/канонічні/людські анотації розмежовані; джерельні мітки не є ручною
перевіркою AcousticLab. Нерозмічені класи — Unknown.

Команди з кореня репозиторію, середовище `.venv` та `dependencies-lock.txt`:

```powershell
.venv/Scripts/python.exe research/independent_audio_dataset_expansion_20261213/verify.py
.venv/Scripts/python.exe research/independent_audio_dataset_expansion_20261213/restore.py
.venv/Scripts/python.exe research/independent_audio_dataset_expansion_20261213/annotate_expansion.py
.venv/Scripts/python.exe -m pytest research/independent_audio_dataset_expansion_20261213/test_expansion.py -q
```

GUI повторно використовує попередній `AnnotationWindow` через окремий адаптер:
імпорт подій, provenance і CSV-експорт; історичний код не змінено.
Стандартний запуск відкриває лише Development/Validation. Reviews зберігаються
локально окремо, ніколи не змінюють manifests; для статусу reviewed потрібен reviewer.
Після зміни manual annotations результати цього замороженого звіту не оновлюються
автоматично — потрібен новий версійований зріз.

## Відтворення та збереження

`acquire.py` збережено як історичний код першого зрізу; його музичний entrypoint
заблоковано після уточнення пріоритету. `build.py` повторно використовує
історичні inventory/core/cache. `acquire_household.py` і `extend_household.py`
отримують та додають немузичні TUT 2016 дані, не перезаписуючи v1.
Для нового запуску потрібен **окремий каталог**, початковий HEAD і незмінні
батьківські результати/кеші; скрипт не перезаписує готовий dataset manifest.
Існуючі великі `sources/tracks.csv` та аудіо не зберігаються у звичайному Git.
`restore.py` відновлює відсутнє прийняте аудіо за заблокованим SHA-256; доступність
серверів у майбутньому не гарантована. На наявних файлах виконується перевірка.
`summarize.py` та `document.py` створюють нові результати лише один раз.
Для графіків застосовано попередні plotting deps, версії — `plot-requirements.txt`.
PDF EULA прочитано pypdf 6.4.1 в ізольованому локальному deps; ваги не завантажувалися.
`SHA256.json` блокує компактні результати/код/ліцензії; `v2/excluded-artifacts.json`
описує великі локальні файли. Незалежний backup не підтверджено.

Тести: основний regression `tests/`, попередній `test_tooling.py`, новий
`test_expansion.py`; GUI smoke запускається `gui_smoke.py`, приглушує лише
власний аудіовихід і автоматично закривається. Системна гучність не змінюється.
Нативний smoke запускається з `--native`; фінальний результат —
`v2/gui-smoke-native.json`. Offscreen screenshot має проблему шрифтів,
тому читабельність підтверджено окремим нативним запуском.
Інференс regression-тестів застосовується лише до їхніх старих fixtures;
новий корпус і Final Holdout у model evaluation не передаються.
