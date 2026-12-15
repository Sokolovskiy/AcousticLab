# Stage 7 — незалежне scoped оцінювання стандартної YAMNet

Результат: [REPORT.uk.md](REPORT.uk.md). Джерела: [SOURCES.uk.md](SOURCES.uk.md).
FP32 — публічна YAMNet із 521 виходом; W8A16/W16A16 — незмінні моделі
Stage 4 з desktop reference Stage 6. Це не оцінювання Extended 522.

Виконувати з кореня AcousticLab у **новому** research-каталозі того самого
рівня: скопіювати лише Python-код, `.gitignore`, `public.tsv`, README та SOURCES.
Скрипти захищають завершені результати від перезапису. Проміжні JSON
незавершеної підготовки дозволено лише повторно перевірити на рівність.
Для точного історичного зрізу потрібен checkout початкового Stage 6 HEAD
`d3e2df590fb466e7c88f5003398ac7536e515da5`: historical index залежить від
тодішнього Git inventory. Не перемикати зайняте робоче дерево; використати
окремий checkout і відновлені виключені залежності за SHA-256.

1. `.venv/Scripts/python.exe NEW/prepare.py` — pinned архів, MD5, metadata,
   історичні exclusions, ліцензії, canonical mel, FP32. Не встановлювати
   додаткових пакетів у чинні середовища.
2. `.venv/Scripts/python.exe NEW/audit_creators.py` — історичні автори;
   за перетину зупинка до quantized inference.
   `.venv/Scripts/python.exe NEW/audit_pcm.py` — PCM hashes за історичною
   конвенцією з rate/shape header; за перетину або cross-author дублем зупинка.
3. `research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe NEW/infer.py w8a16`
   та окремо `w16a16` — FP64 desktop inference. Два незалежні процеси
   дозволено запускати одночасно; змінюються лише нові outputs.
4. `.venv/Scripts/python.exe NEW/summarize.py` — середні scores кліпів,
   masked quality, усі 521 outputs для agreement/error, paired clustered CI.
5. Окремими процесами виконати repository pytest, Stage 4–6 unittest та
   обидва Stage 7 test files. Точні команди/exit codes — `checks.json`.
6. `.venv/Scripts/python.exe NEW/seal.py` — hashes, provenance, locks,
   виключені артефакти, перевірка незмінності попередніх tracked файлів.
   Після цього `git diff --check`, огляд staged diff і окремий commit.
   `python NEW/verify.py` перевіряє всі локальні outputs, dependency manifests
   та успадковані докази Stage 4–6 за розмірами й SHA-256 без inference.

Поріг 0,5, window 0,975 с, hop 0,5 с, 16 kHz, mel 96×64, внутрішній
patch hop 48 mel frames. Для кожного application window береться один
canonical patch; незавершений хвіст не доповнюється окремим вікном.
Clip scores — арифметичне середнє всіх його windows, як агрегація Stage 6.
Тому короткі події можуть розмиватися; event-level точність не оцінюється.

Bootstrap: 2000 повторів, seed 20261215, повторна вибірка авторів із
поверненням; усі відео/кліпи автора зберігаються разом. Один набір
bootstrap draws для всіх форматів забезпечує paired differences.
Percentile 95% CI; це не перевірка non-inferiority з погодженою межею.
AP використовує групування однакових scores в одному порозі; mAP лише
по шести зафіксованих класах. Bootstrap replicate без P або N для
будь-якого з них має undefined mAP і виключається саме для цього CI;
кількість визначених повторів записана явно.

Апаратних запусків, навчання, квантування, зміни порогів або доступу до
Final Holdout немає. Логи незавершених preparation attempts збережено
окремо; вони не є незалежними вимірюваннями чи додатковими даними.
