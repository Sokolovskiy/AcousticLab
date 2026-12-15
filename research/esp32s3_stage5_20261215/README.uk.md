# Stage 5: запуск і докази

Основний висновок і межі — [REPORT.uk.md](REPORT.uk.md).
Працювати в новому каталозі запуску: скрипти JSON/capture навмисно відмовляються
перезаписувати завершені результати. Не запускати повторно в цьому каталозі.

Перед будь-яким записом плати створити повний 16 MiB Flash backup і перевірити
завершення читання. `hardware.py` вимагає його наявності; порт — COM42.

1. ESP-PPQ Python: `research/esp32s3_stage3_20261214/deps/python/Scripts/python.exe`.
   Запустити `prepare.py`: SHA-256 Stage 4, frozen graph restore, baseline
   desktop replay, нейтральні inputs і expected intermediate arrays.
2. ESP-IDF Python: `C:/Espressif/tools/python/v6.1/venv/Scripts/python.exe`.
   `hardware.py baseline w8a8`, `w8a16`, `w16a16` прошиває незмінні Stage 4
   firmware та збирає один новий boot на формат. `analyze.py baseline FORMAT`
   перевіряє повноту й тотожність старим device-виходам.
3. PowerShell: `build.ps1 w8a8`, `w8a16`, `w16a16`; після кожної збірки
   firmware копіюється в окремий `runs/FORMAT`. `hardware.py audit FORMAT`
   виконує 4 inputs × 2 режими × 30 операторів. `analyze.py audit FORMAT`
   перевіряє ідентичності, coverage і hashes/counts, створює summary.
4. `precision.py FORMAT`: діагностичний frozen graph з FP64 до округлення;
   створює фінальні `precision-all-*.json`. `witness.py FORMAT` для W8A16
   і W16A16 записує scalar integer-докази в `witness-verified-*.json`.
5. `minimal_reference.py`, PowerShell `build-minimal.ps1`, IDF Python
   `hardware.py audit minimal-fixed`: незалежні Conv/LUT controls без моделі.
   Код використовує штатну підготовку S3 packed bias.
6. IDF Python `hardware.py restore-final`: повернення первісного Flash,
   esptool verify і повний read-back із SHA-256. Не завершувати завдання
   до успішного відновлення. Не підміняти backup моделлю або новою прошивкою.
7. `.venv/Scripts/python.exe -m pytest -q`;
   `-m unittest discover -s research/esp32s3_stage4_20261215 -p test_benchmark.py -v`;
   `-m unittest discover -s research/esp32s3_stage5_20261215 -p test_audit.py -v`.
   Завершити `freeze.py`, `git diff --check`, review staged diff і один commit.

`precision-*.json` без `all` — збережена рання діагностика, яка ще втрачала
FP64 на passive boundary. `audit-minimal.txt` — збережений некоректний
base-API harness без packing; його виправлений повтор — `audit-minimal-fixed.txt`.
Первісний failed test log не приховано. UART збережений байтово, включно з
можливими не-UTF8 boot bytes; JSON декодується строго лише для записів
із відповідним prefix.

Для Stage 1–4 та production немає змін. Не читати Final Holdout, не
перекалібровувати моделі і не виконувати push під час відтворення.
