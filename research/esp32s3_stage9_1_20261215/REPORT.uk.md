# Stage 9.1 — цифрове підсилення та Limiter

Дата: 2026-12-15. Початковий HEAD: `bf87cc914ecac27a6538a31c16c47212687f7064`.
Робоче дерево на початку було чистим. Усе виконано локально на ПК.

## Висновки

Для наявного запису мовлення **Fixed ×8** є початковим кандидатом для
прослуховування: peak −1,70 dBFS, RMS −31,37 dBFS, clipping 0, фактичний gain ×8.
Це найбільший перевірений fixed gain без цифрового кліпінгу саме на цьому записі;
запас 1,70 dB не гарантує захисту від сильніших майбутніх звуків.
Fixed ×16 уже насичує 45 відліків (0,028125%); ×64 — 875 (0,546875%).

**Gain + Limiter ×16** для мовлення: peak −18,06 dBFS, RMS −31,82 dBFS,
clipping 0, фактичний RMS gain ×7,60; limiter активний 57,8% часу.
Він пригнічує сильний імпульс біля 1,46 с, дозволяючи підсилити тихіші ділянки.
×32 і ×64 дають побайтово однакові WAV для мовлення: RMS −31,00 dBFS,
фактичний gain ×8,35, активність 100%. Для цього запису ×64 користі понад ×32
не дає. Те саме спостерігається для automatic-10s; для інших записів — ні.

У всіх 28 варіантах з limiter saturation відсутня; peak не перевищує поріг
−18,0618 dBFS. Такий поріг успадкований від STM32-принципу й суттєво нижчий
за full scale. Його не підбирали під максимальну гучність. Вищий gain піднімає
також фоновий шум; limiter не покращує співвідношення сигнал/шум сам по собі.

Суб'єктивне комфортне прослуховування, розбірливість та артефакти release
користувачем ще не оцінені. RMS у dBFS не є SPL або LUFS, а рівень навушників
залежить від тракту відтворення. Для порівняння використовуйте сталий рівень
плеєра та вимкнену автоматичну нормалізацію; починайте з помірної гучності.

## Вхідні дані й обмеження

Використані всі чотири наявні захоплення Stage 9: automatic-10s (10 с),
automatic-30s (30 с), automatic-stop (1,76 с, штатно зупинений частковий запис)
і speech-10s (10 с). Це 51,76 с сирого аудіо; акустичні умови не контрольовані.
Назва speech відображає призначення попереднього запису, а не нову розмітку.
Правий слот відкинуто; PCM24 лівого INMP441 декодовано з bits 31:8.
Підтверджено CRC/transport, raw/UART SHA-256, відповідність повторного decode.

Оригінали, прошивка ESP32, моделі, їхні конфігурації й попередні етапи
не змінювалися. Нового фізичного вимірювання не було. Нейромережі, шумозаглушення
та Final Holdout не використовувалися. Результати — обчислені похідні від
фактичних записів, а не нові вимірювання мікрофона.

Докладна [методика та формули](ALGORITHM.uk.md). Джерело принципу — погоджена
користувачем реалізація `C:/Projects/ESP_FiberDroneAudio_TX`, задокументована
як перенесення STM32 TX. Оригінальний STM32 source незалежно не звірений.
У results/reference-sha256.json — hashes локальних reference-файлів;
у config.json — reference commit, точні параметри та початковий HEAD.

## Порівняльні таблиці

Peak/RMS — dBFS; clip — відліки, які потребували цифрової saturation,
та їхня частка. «Активний» включає attack і release. Gain RMS — відношення
RMS виходу до входу; gain min/mean/max — керувальні коефіцієнти.
Повна точність і rail_samples: [CSV](results/comparison.csv), [JSON](results/comparison.json).
У таблицях значення округлені; «0,00000%» не підміняє число clipped samples.

### automatic-10s

| Режим | × | Peak | RMS | Clip n | Clip % | Активний % | Gain RMS | Gain min/mean/max |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Оригінал | 1 | -29.16 | -49.89 | 0 | 0.00000 | 0.00 | 1.000 | 1.000/1.000/1.000 |
| Fixed | 1 | -29.16 | -49.89 | 0 | 0.00000 | 0.00 | 1.000 | 1.000/1.000/1.000 |
| Limiter | 1 | -29.16 | -49.89 | 0 | 0.00000 | 0.00 | 1.000 | 1.000/1.000/1.000 |
| Fixed | 2 | -23.14 | -43.87 | 0 | 0.00000 | 0.00 | 2.000 | 2.000/2.000/2.000 |
| Limiter | 2 | -23.14 | -43.87 | 0 | 0.00000 | 0.00 | 2.000 | 2.000/2.000/2.000 |
| Fixed | 4 | -17.12 | -37.85 | 0 | 0.00000 | 0.00 | 4.000 | 4.000/4.000/4.000 |
| Limiter | 4 | -18.06 | -37.89 | 0 | 0.00000 | 0.27 | 3.984 | 3.590/3.999/4.000 |
| Fixed | 8 | -11.10 | -31.83 | 0 | 0.00000 | 0.00 | 8.000 | 8.000/8.000/8.000 |
| Limiter | 8 | -18.06 | -32.73 | 0 | 0.00000 | 6.66 | 7.215 | 3.590/7.880/8.000 |
| Fixed | 16 | -5.08 | -25.81 | 0 | 0.00000 | 0.00 | 16.000 | 16.000/16.000/16.000 |
| Limiter | 16 | -18.06 | -29.69 | 0 | 0.00000 | 56.62 | 10.237 | 3.590/13.575/16.000 |
| Fixed | 32 | 0.00 | -19.79 | 6 | 0.00375 | 0.00 | 31.992 | 32.000/32.000/32.000 |
| Limiter | 32 | -18.06 | -29.30 | 0 | 0.00000 | 100.00 | 10.708 | 3.590/15.398/27.023 |
| Fixed | 64 | 0.00 | -14.06 | 614 | 0.38375 | 0.00 | 61.914 | 64.000/64.000/64.000 |
| Limiter | 64 | -18.06 | -29.30 | 0 | 0.00000 | 100.00 | 10.708 | 3.590/15.398/27.023 |

[Оригінал WAV](results/automatic-10s/original.wav). Варіанти:

| × | Fixed WAV | Limiter WAV | Графіки до/після | Gain у часі |
|---:|---|---|---|---|
| 1 | [WAV](results/automatic-10s/fixed-x01.wav) | [WAV](results/automatic-10s/limiter-x01.wav) | [PNG](results/automatic-10s/x01.png) | [PNG](results/automatic-10s/x01-gain.png) |
| 2 | [WAV](results/automatic-10s/fixed-x02.wav) | [WAV](results/automatic-10s/limiter-x02.wav) | [PNG](results/automatic-10s/x02.png) | [PNG](results/automatic-10s/x02-gain.png) |
| 4 | [WAV](results/automatic-10s/fixed-x04.wav) | [WAV](results/automatic-10s/limiter-x04.wav) | [PNG](results/automatic-10s/x04.png) | [PNG](results/automatic-10s/x04-gain.png) |
| 8 | [WAV](results/automatic-10s/fixed-x08.wav) | [WAV](results/automatic-10s/limiter-x08.wav) | [PNG](results/automatic-10s/x08.png) | [PNG](results/automatic-10s/x08-gain.png) |
| 16 | [WAV](results/automatic-10s/fixed-x16.wav) | [WAV](results/automatic-10s/limiter-x16.wav) | [PNG](results/automatic-10s/x16.png) | [PNG](results/automatic-10s/x16-gain.png) |
| 32 | [WAV](results/automatic-10s/fixed-x32.wav) | [WAV](results/automatic-10s/limiter-x32.wav) | [PNG](results/automatic-10s/x32.png) | [PNG](results/automatic-10s/x32-gain.png) |
| 64 | [WAV](results/automatic-10s/fixed-x64.wav) | [WAV](results/automatic-10s/limiter-x64.wav) | [PNG](results/automatic-10s/x64.png) | [PNG](results/automatic-10s/x64-gain.png) |

### automatic-30s

| Режим | × | Peak | RMS | Clip n | Clip % | Активний % | Gain RMS | Gain min/mean/max |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Оригінал | 1 | -27.62 | -51.53 | 0 | 0.00000 | 0.00 | 1.000 | 1.000/1.000/1.000 |
| Fixed | 1 | -27.62 | -51.53 | 0 | 0.00000 | 0.00 | 1.000 | 1.000/1.000/1.000 |
| Limiter | 1 | -27.62 | -51.53 | 0 | 0.00000 | 0.00 | 1.000 | 1.000/1.000/1.000 |
| Fixed | 2 | -21.60 | -45.51 | 0 | 0.00000 | 0.00 | 2.000 | 2.000/2.000/2.000 |
| Limiter | 2 | -21.60 | -45.51 | 0 | 0.00000 | 0.00 | 2.000 | 2.000/2.000/2.000 |
| Fixed | 4 | -15.58 | -39.49 | 0 | 0.00000 | 0.00 | 4.000 | 4.000/4.000/4.000 |
| Limiter | 4 | -18.06 | -39.62 | 0 | 0.00000 | 0.54 | 3.940 | 3.004/3.998/4.000 |
| Fixed | 8 | -9.56 | -33.47 | 0 | 0.00000 | 0.00 | 8.000 | 8.000/8.000/8.000 |
| Limiter | 8 | -18.06 | -35.94 | 0 | 0.00000 | 7.42 | 6.021 | 3.004/7.826/8.000 |
| Fixed | 16 | -3.54 | -27.45 | 0 | 0.00000 | 0.00 | 16.000 | 16.000/16.000/16.000 |
| Limiter | 16 | -18.06 | -32.56 | 0 | 0.00000 | 19.47 | 8.883 | 3.004/14.866/16.000 |
| Fixed | 32 | 0.00 | -21.44 | 64 | 0.01333 | 0.00 | 31.940 | 32.000/32.000/32.000 |
| Limiter | 32 | -18.06 | -30.35 | 0 | 0.00000 | 63.67 | 11.450 | 3.004/24.172/32.000 |
| Fixed | 64 | 0.00 | -16.08 | 2562 | 0.53375 | 0.00 | 59.190 | 64.000/64.000/64.000 |
| Limiter | 64 | -18.06 | -29.83 | 0 | 0.00000 | 100.00 | 12.163 | 3.004/27.591/58.824 |

[Оригінал WAV](results/automatic-30s/original.wav). Варіанти:

| × | Fixed WAV | Limiter WAV | Графіки до/після | Gain у часі |
|---:|---|---|---|---|
| 1 | [WAV](results/automatic-30s/fixed-x01.wav) | [WAV](results/automatic-30s/limiter-x01.wav) | [PNG](results/automatic-30s/x01.png) | [PNG](results/automatic-30s/x01-gain.png) |
| 2 | [WAV](results/automatic-30s/fixed-x02.wav) | [WAV](results/automatic-30s/limiter-x02.wav) | [PNG](results/automatic-30s/x02.png) | [PNG](results/automatic-30s/x02-gain.png) |
| 4 | [WAV](results/automatic-30s/fixed-x04.wav) | [WAV](results/automatic-30s/limiter-x04.wav) | [PNG](results/automatic-30s/x04.png) | [PNG](results/automatic-30s/x04-gain.png) |
| 8 | [WAV](results/automatic-30s/fixed-x08.wav) | [WAV](results/automatic-30s/limiter-x08.wav) | [PNG](results/automatic-30s/x08.png) | [PNG](results/automatic-30s/x08-gain.png) |
| 16 | [WAV](results/automatic-30s/fixed-x16.wav) | [WAV](results/automatic-30s/limiter-x16.wav) | [PNG](results/automatic-30s/x16.png) | [PNG](results/automatic-30s/x16-gain.png) |
| 32 | [WAV](results/automatic-30s/fixed-x32.wav) | [WAV](results/automatic-30s/limiter-x32.wav) | [PNG](results/automatic-30s/x32.png) | [PNG](results/automatic-30s/x32-gain.png) |
| 64 | [WAV](results/automatic-30s/fixed-x64.wav) | [WAV](results/automatic-30s/limiter-x64.wav) | [PNG](results/automatic-30s/x64.png) | [PNG](results/automatic-30s/x64-gain.png) |

### automatic-stop

| Режим | × | Peak | RMS | Clip n | Clip % | Активний % | Gain RMS | Gain min/mean/max |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Оригінал | 1 | -38.66 | -55.41 | 0 | 0.00000 | 0.00 | 1.000 | 1.000/1.000/1.000 |
| Fixed | 1 | -38.66 | -55.41 | 0 | 0.00000 | 0.00 | 1.000 | 1.000/1.000/1.000 |
| Limiter | 1 | -38.66 | -55.41 | 0 | 0.00000 | 0.00 | 1.000 | 1.000/1.000/1.000 |
| Fixed | 2 | -32.64 | -49.39 | 0 | 0.00000 | 0.00 | 2.000 | 2.000/2.000/2.000 |
| Limiter | 2 | -32.64 | -49.39 | 0 | 0.00000 | 0.00 | 2.000 | 2.000/2.000/2.000 |
| Fixed | 4 | -26.62 | -43.37 | 0 | 0.00000 | 0.00 | 4.000 | 4.000/4.000/4.000 |
| Limiter | 4 | -26.62 | -43.37 | 0 | 0.00000 | 0.00 | 4.000 | 4.000/4.000/4.000 |
| Fixed | 8 | -20.60 | -37.35 | 0 | 0.00000 | 0.00 | 8.000 | 8.000/8.000/8.000 |
| Limiter | 8 | -20.60 | -37.35 | 0 | 0.00000 | 0.00 | 8.000 | 8.000/8.000/8.000 |
| Fixed | 16 | -14.58 | -31.33 | 0 | 0.00000 | 0.00 | 16.000 | 16.000/16.000/16.000 |
| Limiter | 16 | -18.06 | -32.35 | 0 | 0.00000 | 22.61 | 14.234 | 10.711/15.464/16.000 |
| Fixed | 32 | -8.56 | -25.31 | 0 | 0.00000 | 0.00 | 32.000 | 32.000/32.000/32.000 |
| Limiter | 32 | -18.06 | -31.26 | 0 | 0.00000 | 91.99 | 16.140 | 10.711/21.804/32.000 |
| Fixed | 64 | -2.54 | -19.29 | 0 | 0.00000 | 0.00 | 64.000 | 64.000/64.000/64.000 |
| Limiter | 64 | -18.06 | -31.21 | 0 | 0.00000 | 99.94 | 16.229 | 10.711/21.923/64.000 |

[Оригінал WAV](results/automatic-stop/original.wav). Варіанти:

| × | Fixed WAV | Limiter WAV | Графіки до/після | Gain у часі |
|---:|---|---|---|---|
| 1 | [WAV](results/automatic-stop/fixed-x01.wav) | [WAV](results/automatic-stop/limiter-x01.wav) | [PNG](results/automatic-stop/x01.png) | [PNG](results/automatic-stop/x01-gain.png) |
| 2 | [WAV](results/automatic-stop/fixed-x02.wav) | [WAV](results/automatic-stop/limiter-x02.wav) | [PNG](results/automatic-stop/x02.png) | [PNG](results/automatic-stop/x02-gain.png) |
| 4 | [WAV](results/automatic-stop/fixed-x04.wav) | [WAV](results/automatic-stop/limiter-x04.wav) | [PNG](results/automatic-stop/x04.png) | [PNG](results/automatic-stop/x04-gain.png) |
| 8 | [WAV](results/automatic-stop/fixed-x08.wav) | [WAV](results/automatic-stop/limiter-x08.wav) | [PNG](results/automatic-stop/x08.png) | [PNG](results/automatic-stop/x08-gain.png) |
| 16 | [WAV](results/automatic-stop/fixed-x16.wav) | [WAV](results/automatic-stop/limiter-x16.wav) | [PNG](results/automatic-stop/x16.png) | [PNG](results/automatic-stop/x16-gain.png) |
| 32 | [WAV](results/automatic-stop/fixed-x32.wav) | [WAV](results/automatic-stop/limiter-x32.wav) | [PNG](results/automatic-stop/x32.png) | [PNG](results/automatic-stop/x32-gain.png) |
| 64 | [WAV](results/automatic-stop/fixed-x64.wav) | [WAV](results/automatic-stop/limiter-x64.wav) | [PNG](results/automatic-stop/x64.png) | [PNG](results/automatic-stop/x64-gain.png) |

### speech-10s

| Режим | × | Peak | RMS | Clip n | Clip % | Активний % | Gain RMS | Gain min/mean/max |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Оригінал | 1 | -19.76 | -49.43 | 0 | 0.00000 | 0.00 | 1.000 | 1.000/1.000/1.000 |
| Fixed | 1 | -19.76 | -49.43 | 0 | 0.00000 | 0.00 | 1.000 | 1.000/1.000/1.000 |
| Limiter | 1 | -19.76 | -49.43 | 0 | 0.00000 | 0.00 | 1.000 | 1.000/1.000/1.000 |
| Fixed | 2 | -13.74 | -43.41 | 0 | 0.00000 | 0.00 | 2.000 | 2.000/2.000/2.000 |
| Limiter | 2 | -18.06 | -44.22 | 0 | 0.00000 | 1.04 | 1.822 | 1.215/1.996/2.000 |
| Fixed | 4 | -7.72 | -37.39 | 0 | 0.00000 | 0.00 | 4.000 | 4.000/4.000/4.000 |
| Limiter | 4 | -18.06 | -39.31 | 0 | 0.00000 | 2.33 | 3.207 | 1.215/3.962/4.000 |
| Fixed | 8 | -1.70 | -31.37 | 0 | 0.00000 | 0.00 | 8.000 | 8.000/8.000/8.000 |
| Limiter | 8 | -18.06 | -34.57 | 0 | 0.00000 | 14.65 | 5.534 | 1.215/7.683/8.000 |
| Fixed | 16 | 0.00 | -25.60 | 45 | 0.02812 | 0.00 | 15.548 | 16.000/16.000/16.000 |
| Limiter | 16 | -18.06 | -31.82 | 0 | 0.00000 | 57.80 | 7.598 | 1.215/12.714/16.000 |
| Fixed | 32 | 0.00 | -20.26 | 177 | 0.11063 | 0.00 | 28.732 | 32.000/32.000/32.000 |
| Limiter | 32 | -18.06 | -31.00 | 0 | 0.00000 | 100.00 | 8.347 | 1.215/15.050/31.594 |
| Fixed | 64 | 0.00 | -15.05 | 875 | 0.54688 | 0.00 | 52.392 | 64.000/64.000/64.000 |
| Limiter | 64 | -18.06 | -31.00 | 0 | 0.00000 | 100.00 | 8.347 | 1.215/15.050/31.594 |

[Оригінал WAV](results/speech-10s/original.wav). Варіанти:

| × | Fixed WAV | Limiter WAV | Графіки до/після | Gain у часі |
|---:|---|---|---|---|
| 1 | [WAV](results/speech-10s/fixed-x01.wav) | [WAV](results/speech-10s/limiter-x01.wav) | [PNG](results/speech-10s/x01.png) | [PNG](results/speech-10s/x01-gain.png) |
| 2 | [WAV](results/speech-10s/fixed-x02.wav) | [WAV](results/speech-10s/limiter-x02.wav) | [PNG](results/speech-10s/x02.png) | [PNG](results/speech-10s/x02-gain.png) |
| 4 | [WAV](results/speech-10s/fixed-x04.wav) | [WAV](results/speech-10s/limiter-x04.wav) | [PNG](results/speech-10s/x04.png) | [PNG](results/speech-10s/x04-gain.png) |
| 8 | [WAV](results/speech-10s/fixed-x08.wav) | [WAV](results/speech-10s/limiter-x08.wav) | [PNG](results/speech-10s/x08.png) | [PNG](results/speech-10s/x08-gain.png) |
| 16 | [WAV](results/speech-10s/fixed-x16.wav) | [WAV](results/speech-10s/limiter-x16.wav) | [PNG](results/speech-10s/x16.png) | [PNG](results/speech-10s/x16-gain.png) |
| 32 | [WAV](results/speech-10s/fixed-x32.wav) | [WAV](results/speech-10s/limiter-x32.wav) | [PNG](results/speech-10s/x32.png) | [PNG](results/speech-10s/x32-gain.png) |
| 64 | [WAV](results/speech-10s/fixed-x64.wav) | [WAV](results/speech-10s/limiter-x64.wav) | [PNG](results/speech-10s/x64.png) | [PNG](results/speech-10s/x64-gain.png) |

## Графіки

![Мовлення ×16: до, fixed і limiter](results/speech-10s/x16.png)

На збільшеному waveform Fixed ×16 видно зрізані піки; limiter зберігає їх
нижче 0,125 FS. На спільній PSD-шкалі підсилення піднімає і корисні компоненти,
і фон. На gain-графіку видно негайне зниження після піка та повільне відновлення.
Ці графіки не встановлюють походження імпульсу або суб'єктивну якість звуку.
Збережено 28 порівняльних PNG та 28 графіків applied gain.

## Перевірки й відтворюваність

- Нові автоматичні тести: 9/9 PASS, [лог](results/tests-stage9-1.txt).
  Незалежний scalar reference для всіх gain, attack/release, неповний блок,
  межі signed PCM24, saturation, ×1 identity, тиша, пошкоджений input,
  roundtrip PCM24 WAV та перевірка всіх 60 файлів/метрик.
- Регресійні тести Stage 9: 14/14 PASS, [лог](results/tests-stage9.txt).
- Попередній sealed Stage 9: hashes перевірені, [лог](results/integrity-stage9.txt).
- Окремий запис мовлення: старий manifest та точний raw/WAV match перевірені,
  [лог](results/integrity-speech.txt).
- Усі 12 вхідних raw/UART/metadata hashes повторно звірені після обробки.
- `git diff --check` перевіряється перед commit; до staging додається лише Stage 9.1.

Код: evaluate.py, test_evaluate.py, validate.py, report.py. Версії залежностей:
results/pip-lock.txt; Python/platform: results/environment.json.
Команди повторення наведені в методиці. validate.py зберігає нові логи один раз;
для повторного запуску тестів без зміни evidence використовуйте unittest напряму.
Після завершення `evaluate.py --seal` створює results/manifest.json з розмірами
та SHA-256 коду, звіту, тестів, метрик, графіків і локальних WAV.
Перевірка: `evaluate.py --verify`. Manifest не хешує сам себе.
Згенерований текст нормалізовано до LF для Git; точні початкові CRLF-байти
та попередній draft manifest збережено локально як .raw із SHA-256 у manifest.

## Зберігання аудіо

60 WAV (mono PCM24, 16 kHz) залишені локально й виключені з Git правилами *.wav.
Дозвіл на публікацію голосу або окрема ліцензія на поширення не надані.
До Git входять код, звіт, компактні метрики, lock, manifests і графіки.
results/manifest.json містить точні шляхи WAV, розміри, hashes, призначення
та спосіб відновлення. results/inputs.json містить hashes точних джерел.
Для raw/UART незалежний backup не підтверджений; потрібні точні локальні байти
з попередніх Stage 9 manifests. Новий запис їх не відтворить. WAV відновлюються
з цих raw, коду й pinned залежностей. Зовнішню резервну копію не створювали.
Автоматичного push не виконували.
