# Відтворення часового дослідження

Результати: [REPORT.uk.md](REPORT.uk.md). Усі команди — із кореня AcousticLab.
Залежності не встановлювалися і не оновлювалися. Фактичні версії —
`run-01/environment.txt`; matplotlib/sklearn для аналізу доступні також
через наявний `research/independent_extended_20261212/deps`.

Початковий запуск:

```powershell
.venv/Scripts/python.exe research/temporal_context_20261212/study.py prepare
.venv/Scripts/python.exe research/temporal_context_20261212/study.py run
.venv/Scripts/python.exe research/temporal_context_20261212/padding.py prepare
.venv/Scripts/python.exe research/temporal_context_20261212/impulses.py prepare
.venv/Scripts/python.exe research/temporal_context_20261212/padding.py run
.venv/Scripts/python.exe research/temporal_context_20261212/benchmark.py
.venv/Scripts/python.exe research/temporal_context_20261212/analyze.py
.venv/Scripts/python.exe research/temporal_context_20261212/impulses.py run
.venv/Scripts/python.exe research/temporal_context_20261212/plot_timelines.py
.venv/Scripts/python.exe research/temporal_context_20261212/report.py
.venv/Scripts/python.exe -m pytest -q tests research/temporal_context_20261212/test_study.py research/temporal_context_20261212/test_metrics.py
.venv/Scripts/python.exe research/temporal_context_20261212/verify.py
```

Не запускайте `prepare` у завершеному каталозі. Для нового запуску без
перезапису evidence використайте новий output parent:

```powershell
$replayPath = 'C:/Projects/AcousticLab/research/temporal_context_20261212/replay-02'
.venv/Scripts/python.exe research/temporal_context_20261212/reproduce.py prepare $replayPath
.venv/Scripts/python.exe research/temporal_context_20261212/reproduce.py impulses_replay $replayPath
.venv/Scripts/python.exe research/temporal_context_20261212/reproduce.py run $replayPath
.venv/Scripts/python.exe research/temporal_context_20261212/reproduce.py padding-prepare $replayPath
.venv/Scripts/python.exe research/temporal_context_20261212/reproduce.py padding $replayPath
.venv/Scripts/python.exe research/temporal_context_20261212/reproduce.py benchmark $replayPath
.venv/Scripts/python.exe research/temporal_context_20261212/reproduce.py analyze $replayPath
.venv/Scripts/python.exe research/temporal_context_20261212/reproduce.py impulses_replay $replayPath
.venv/Scripts/python.exe research/temporal_context_20261212/reproduce.py plot_timelines $replayPath
.venv/Scripts/python.exe research/temporal_context_20261212/reproduce.py report $replayPath
.venv/Scripts/python.exe research/temporal_context_20261212/reproduce.py verify $replayPath
```

Exact input artifacts мають бути доступні за шляхами старих manifests;
вхідні model/audio hashes перевіряються. Фізичні timings не будуть тотожними.
Raw NPZ не додаються в Git; compact CSV/JSON, графіки, плани та manifests
зберігаються в Git. Відновлення: точні локальні моделі та аудіо з плану,
зафіксовані залежності, виконання скриптів у новому output parent.
Незалежний backup не підтверджено.

Основний фактичний запуск після перших завершених записів продовжено трьома
неперетинними source shards (`resume.py 0 3`, `resume.py 1 3`, `resume.py 2 3`).
Вони не запускають агентів, не змінюють конфігурацій і пропускають наявні NPZ.
У журнал `inference.txt` потрапив зупинений початковий процес; це явна
зупинка виконання для зміни scheduling, не помилка inference чи обхід тестів.
`execution-amendment.json` зберігає точний код і кількість готових записів.
Окремий benchmark виконується лише після завершення всіх shards і тестів.

Модельні weights, frontend, class maps, threshold profiles, UI та попередні
дослідження мають залишитися byte-identical; `verify.py` звіряє початковий
protected snapshot, включно з локальними research/model artifacts.
