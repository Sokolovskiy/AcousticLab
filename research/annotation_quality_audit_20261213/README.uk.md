# Annotation Quality Audit

Корпус: `non-music-20261213-v2`. Автоматичний аудит — 820 Development/Validation
записів. Черга — 100 першоджерел, 5294,003368 с (88 хв 14 с), 80 категорій
із джерельними Positive. Ручна перевірка AcousticLab — **0/100**.

Запуск із `C:\Projects\AcousticLab` у наявному Python-середовищі:

```powershell
.venv\Scripts\python.exe research\annotation_quality_audit_20261213\annotate_audit.py --queue research\annotation_quality_audit_20261213\review-queue.json --review-directory research\annotation_quality_audit_20261213\local-review\reviewer-01
```

Почніть з [інструкції анотатора](ANNOTATOR_GUIDE.uk.md).
Повторний запуск тієї ж команди відновлює чернетки й останній запис.
Для іншої людини використовуйте інший каталог, наприклад `reviewer-02`.
Final Holdout у цьому адаптері недоступний. Передбачень моделей немає.

Поточні reviewed/flagged/pending — у `local-review/<reviewer>/annotation-progress.json`.
Перевірені результати експортуються кнопкою GUI або командою:

```powershell
.venv\Scripts\python.exe research\annotation_quality_audit_20261213\annotate_audit.py --review-directory research\annotation_quality_audit_20261213\local-review\reviewer-01 --export research\annotation_quality_audit_20261213\local-review\reviewer-01\annotations-v1.json
```

Експорт містить тільки `reviewed`, scope, reviewer, UTC дату, версію протоколу,
вихідні locks, зміни та метрики. Файл має бути новим; для наступної версії
вкажіть інше ім'я. Це overlay над незмінними parent manifests, не новий split.
Спільні метрики двох незалежних людей доступні через `reviews.agreement()`;
порівнюються reviewed record-class пари у перетині їхніх явних scope.
Після завершення людиною зберігайте експорт і SHA-256 як окремий результат у Git.

Артефакти: [звіт](REPORT.uk.md), `annotation-audit.json`, докази
`annotation-issues.csv`, попередня придатність `annotation-eligibility.json`,
`review-queue.json`, `review-protocol.json`, `coverage-report.json`,
початкові нульові `annotation-progress.json` / `human-reviewed-annotations.json`,
`input-locks.json`, `protected-before.json`, `environment.json`, `SHA256.json`.
Початкові нульові файли фіксують стан цього етапу; живий прогрес зберігається
окремо в reviewer-каталозі. Семантичні попередження не виправляються автоматично.

Відтворення аудиту в **новий каталог**, без перезапису завершених результатів:

```powershell
.venv\Scripts\python.exe research\annotation_quality_audit_20261213\audit.py --output C:\Projects\AcousticLab\tmp\annotation-audit-reproduction-01
.venv\Scripts\python.exe research\annotation_quality_audit_20261213\verify.py
.venv\Scripts\python.exe -m pytest research\annotation_quality_audit_20261213\test_audit.py -q
.venv\Scripts\python.exe research\annotation_quality_audit_20261213\gui_smoke.py --native --output C:\Projects\AcousticLab\tmp\annotation-gui-smoke-01
```

Для offscreen smoke приберіть `--native` та задайте новий output-каталог.
Остаточний native smoke — `smoke-complete/`; попередні smoke залишені як
окремі етапи перевірки. Тести використовують тимчасові чернетки та синтетичні
рішення, не додають вигаданих human reviews. Повторні звіти smoke не перезаписуються.

Model-free regression (чотири старі тести з читанням реальних holdout annotations
поза поточним scope замінені byte-integrity перевіркою та новим integration test):

```powershell
.venv\Scripts\python.exe -m pytest research\independent_audio_dataset_20261213\test_tooling.py research\independent_audio_dataset_expansion_20261213\test_expansion.py research\non_music_expansion_20261213\test_non_music.py -q -k "not frozen_corpus_integrity and not frozen_real_corpus_integration and not frozen_corpus_integration and not conversation_events"
```

Залежності — `requirements-lock.txt`; середовище — Python із `environment.json`.
Усі вхідні аудіо вже локальні в parent corpus; нових завантажень немає.
Їхні відновлення, права, SHA-256 і непідтверджений backup описані в parent
`excluded-artifacts.json`, `SOURCES.uk.md` і `docs/baseline/ARTIFACTS.uk.md`.
Пряме перенесення цього каталогу без parent corpus не дає доступу до аудіо.
Перевірка метаданих не доводить акустичної достовірності міток; людські
confirmation/correction/rejection/agreement метрики наразі N/A.
