# Немузичне розширення YAMNet Extended 522

Новий незмінний зріз `non-music-20261213-v2`; попередній зріз `../independent_audio_dataset_expansion_20261213/v2/` збережено.
Фактичні результати, область міток і невиконані критерії: [REPORT.uk.md](REPORT.uk.md).
Ліцензії й походження: [SOURCES.uk.md](SOURCES.uk.md).

З кореня репозиторію у наявному середовищі:

```powershell
.venv/Scripts/python.exe research/non_music_expansion_20261213/restore_sources.py
.venv/Scripts/python.exe research/non_music_expansion_20261213/verify.py
.venv/Scripts/python.exe -m pytest research/non_music_expansion_20261213/test_non_music.py -q
```

`policy.json` фіксує відбір, mapping і межі Negative. `acquire.py` перевіряє/відновлює RealDESED;
`acquire_ami.py` — AMI. Для прийнятих файлів контрольні SHA-256 заблоковані в manifests.
Після відновлення обов’язковий `verify.py`; актуальні байти сервера не можна автоматично приймати замість заблокованих.
Метадані й вихідні XML/CSV byte-exact збережені у `sources/text-artifacts.json` (gzip + base64 + SHA-256).
Оригінальні AMI LICENCE/README — також у `sources/additional-text-artifacts.json`; читабельні копії мають LF.
Чинний lock — `SHA256.json`; `SHA256-pre-normalization.json` є лише історичним зрізом до нормалізації власних текстових артефактів.
`build.py` і `summarize.py` відмовляються перезаписувати готові результати; новий запуск потребує нового каталогу,
відповідного `policy.json` та незмінних батьківських даних. Це код замороженого дослідження, не production pipeline.
Залежності: [environment.json](environment.json), точні використані інструменти попереднього етапу захищені `protected-before.json`.

`draft-before-guideline-review/` — відхилений підготовчий зріз до звірки Appendix A інструкцій видавця;
його мітки не є фінальним корпусом. `revise.py` створив фінальні manifests у корені, змінивши лише
mapping RealDESED за визначеннями джерела. Аудит тих самих аудіобайтів і груп повторно використано через SHA-256.

Повні та split manifests зберігають усі попередні JSON-рядки дослівно за значенням, включно з відносними шляхами;
старі аудіобайти доступні через локальні hardlinks. Hardlink не є незалежною резервною копією.
Великі аудіо/ZIP/кеші не входять до Git: шляхи, SHA-256, призначення, відновлення та backup status —
[excluded-artifacts.json](excluded-artifacts.json). Незалежного backup не підтверджено.

Final Holdout зарезервовано для остаточної оцінки. На ньому виконано лише перевірки цілісності,
розмежування джерел і агрегований облік анотацій. Слухання, інференс, навчання, вибір порогів,
аналіз контрприкладів або зміни алгоритмів за його вмістом не виконувалися.
