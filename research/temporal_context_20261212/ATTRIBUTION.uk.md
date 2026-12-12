# Джерела та умови використання

Нових моделей, квантування, навчання чи завантаження аудіо не виконано.

- FSD50K: наявний локальний eval corpus; точні source ID, індивідуальні
  Freesound URL, ліцензії та SHA-256 кожного WAV збережено в
  [plan.json](run-01/plan.json). Оригінальна багатоміткова розмітка,
  vocabulary та provenance походять із попереднього зафіксованого плану
  `research/independent_extended_20261212/run-01/plan.json`.
  Вихідний набір: [FSD50K](https://zenodo.org/records/4060432).
- AudioSet Strong: використано наявні локальні test FLAC та оригінальні
  start/end/mid із `reports/live-thresholds/dataset.json`.
  [AudioSet temporal annotations](https://research.google.com/audioset/download_strong.html).
  Анотації поширюються за CC BY 4.0; права на underlying YouTube audio
  залишаються у правовласників. Source video URL і SHA-256 збережено в plan.
  Аудіо не перевидається в Git.
- Original YAMNet та похідні наявні формати: Google YAMNet, ліцензійні
  файли й attribution залишаються в наявному vendor/model provenance.
  Exact input hashes, шляхи та розміри п'яти незмінених артефактів — у plan.
  QAT — навчений `pilot-03`, а не ненавчений smoke-артефакт.

URL наведено для provenance; нова перевірка їхньої доступності не виконувалася.
Наявність URL не є підтвердженням незалежного backup.
