# Stage 8 — відтворення ESP32-S3 audio frontend

Результати: [REPORT.uk.md](REPORT.uk.md). Це окремий експеримент з frontend стандартної YAMNet, без inference моделей. Завершені Stage 1–7 не змінювати.

Для нового запуску створити **новий каталог у research**, скопіювати лише Python-код, `build.ps1`, `firmware` без managed_components, `sdkconfig.defaults`, dependency lock та notices. Скрипти використовують власний каталог. Не запускати preparation, capture, analyze або build поверх цього завершеного експерименту.

## Послідовність

1. Перевірити чистоту Git та зафіксувати HEAD. Перевірити SHA-256 залежностей і manifests Stage 7. Використовувати зафіксований ESP-IDF `fff9895c82d744c7237be8847347bdd1b07c6643`, не оновлювати моделі.
2. У root TensorFlow environment виконати `prepare.py`. Він створює 18 PCM16 сигналів, повні еталонні масиви всіх шести етапів і flash fixture. Точні формули — `signals()`, seed 20261215, PCG64. Канонічний frontend звіряється поелементно з незмінним `vendor/yamnet/features.py`.
3. Запустити `build.ps1` у PowerShell. Він активує локальний ESP-IDF; `firmware/dependencies.lock` фіксує ESP-DSP 1.8.2. Активна конфігурація збережена як `sdkconfig`. Boot console 115200; перед READY application явно перемикає UART0 на 921600. Мікрофон, LoRa, Wi-Fi та нейромережі не ініціалізуються.
4. **До запису** прочитати повний Flash у новому каталозі:

```powershell
C:/Espressif/tools/python/v6.1/venv/Scripts/python.exe -m esptool --chip esp32s3 --port COM42 --baud 921600 read-flash 0 0x1000000 <NEW_STAGE>/pre-stage8-flash.bin
```

5. ESP-IDF Python: `verify_elf.py`, потім `hardware.py --port COM42`. Перевірка ELF доводить точні байти PCM, Hann і sparse mel coefficients. Capture спершу виконує verify-flash backup проти плати, потім записує лише benchmark firmware. Три hardware resets через EN/RTS; один warmup, 10 timed patches на кожний із 18 входів. Diagnostic arrays передаються лише після всіх timed patches першого boot. На кожний вхід — один окремий profile patch; instrumentation overhead не віднімається. UART, CRC, finite validation, memcpy diagnostics, warmup і task delay поза total timing.
6. `hardware.py` у `finally` відновлює початковий Flash, виконує verify-flash і повний 16 MiB readback із SHA-256. Не завершувати завдання без `final-device-state.json` з `full_readback_match: true`. Для ручного відновлення після аварійного припинення: `hardware.py --restore-only`; якщо recovery вже частково писав logs, спочатку зберегти їх під новими назвами. `--resume` передбачений лише для продовження нового candidate після перерваного capture зі збереженим і вже перевіреним первісним backup. Він перевіряє SHA backup та журнал успішного первісного verify; не створює backup з поточної benchmark firmware.
7. Root Python: `analyze.py`. Він перевіряє повноту всіх 108 масивів, розміри, скінченність, exact normalization/windowing та CRC32 патчів між усіма 540 повтореннями. Пише `summary.json`, `capture-metadata.json`, 18 графіків reference/device/absolute error. Відносна похибка визначена лише для reference != 0; для нулів — явний count, жодного epsilon mask.
8. Root Python: `regressions.py` запускає всі suites, включно з Stage 8. `--historical-only` запускає попередні перевірки окремо; Stage 8 suite після capture додається до checks.json окремим записом. Середовище ESP-PPQ для Stage 5/6 відокремлене від TensorFlow. Потрібні точні локальні historical artifacts, а не нові inference або дані Final Holdout.
9. `numerical_audit.py`, звіт, `seal.py`, `verify.py`, `git diff --check`, staging лише Stage 8, review cached diff, окремий research commit. Push не виконувати.

## Артефакти

PCM та масиви у `prepared/`, Flash images, ELF/BIN/MAP, managed dependencies, `.uart` і оригінали нормалізованих console logs виключені зі звичайного Git; шляхи, SHA-256, розміри, призначення, відновлення і backup status — `excluded-artifacts.json`. Compact JSON, code, config, locks, український звіт, графіки, review logs і notices залишаються у Git. Незалежного зовнішнього backup немає; не видаляти локальні первинні докази.

Початковий dense candidate (`dense-attempt-*`) збережено окремо. Це неповна діагностика продуктивності, не одна з трьох фінальних серій. Після встановлення причини витрат його UART capture припинено, наступний candidate прошито з тим самим перевіреним первісним backup; наприкінці весь первісний Flash відновлено. Перша compilation attempt зупинилася через строгий format check `%u`/`uint32_t`; виправлено явним unsigned cast, перевірку не вимикали.
