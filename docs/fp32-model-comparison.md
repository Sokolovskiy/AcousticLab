# YAMNet FP32 та EfficientAT MN04: ті самі реальні записи

## Заміна в застосунку

Активний YAMNet — **оригінальний Google FP32**, `yamnet.h5`, SHA256 `13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744`. Використано оригінальний Google front end і FP32 core без quantization, clipping або корекції score. Усі масиви ваг перевірено на точну рівність із завантаженою оригінальною waveform-моделлю. У regression test score збігаються з прямим Google forward у допуску `2e-5`.

Оновлено startup, назви панелей/вікна/таблиць, Model Manager, Settings, default downloads та README. Старі INT8 preferences мігрують на FP32. Classification History не повертався. Інтервал 0.5 s та source context0.975 s збережено. Історичні quantization scripts залишилися ізольованими експериментами.

## Дані й методика

Використано ті самі **52 реальні записи**, що й у попередньому порівнянні INT8: 50 ESC-50 fold1, по одному з кожної категорії, плюс public metro і Google speech/whistling clips. Кожний файл звірено зі збереженим SHA256. Обидві моделі отримали ідентичні вихідні PCM-фрагменти з власними оригінальними front ends.

Режими: повні записи (52) з mean YAMNet patches / повним EfficientAT window та live-вікна0.975 s/hop0.5 s на одному mono16k PCM (477). До збору timing проведено три warmup passes. Вектори оцінок усіх 521/527 класів збережено.

## Узгодженість прогнозів

| Режим | Top-1 збіг серед спільних MID | Середній перетин Top-5 |
|---|---:|---:|
| Повні записи | 25.0% | 57.3% |
| Live-вікна | 21.4% | 34.0% |

Обидві моделі мають 521 спільний MID. Для цієї таблиці ранжуються саме спільні класи; у CSV додатково збережено native Top-1 кожної моделі. Розбіжність між родовим та конкретнішим класами (наприклад Vehicle/Train) теж рахується як розбіжність. Збіг моделей не є доказом правильності; raw scores не порівнюються як калібровані ймовірності.

## Обмежений тест цільового класу

20 категорій ESC-50 мали точну відповідність повної нормалізованої назви класу в обох оригінальних AudioSet maps та однаковий MID. Синоніми й спеціальні групи не вигадувалися. Повний mapping збережено в JSON. Для цих **20 повних записів**:

| Модель | Цільовий клас Top-1 | Цільовий клас Top-5 |
|---|---:|---:|
| YAMNet FP32 | 6/20 = 30% | 15/20 = 75% |
| EfficientAT MN04 | 12/20 = 60% | 19/20 = 95% |

Це **single-label target retrieval на піднаборі**, а не загальна multi-label accuracy/F1/AP на 521 класі. ESC-50 задає основний клас цілого запису, але не повну AudioSet-розмітку всіх супутніх звуків чи активність кожного live-вікна. Тому live target hit із машинного JSON — лише weak clip-target proxy; його не трактуємо як window accuracy й не використовуємо для вибору переможця у live. Піднабір малий і обмежений точними назвами; непопадання родового/іншого супутнього класу не доводить помилковість усієї класифікації.

## Окремий CPU benchmark

Після завершення порівняльного прогону й тестів окремо виконано benchmark на тому самому metro PCM: 3 warmup +20 measured iterations на режим. У таблиці mean **preprocessing + inference**:

| Source context / режим | YAMNet FP32 | EfficientAT MN04 |
|---|---:|---:|
| 5 s, кожна модель окремо | 43.86 ms | 24.26 ms |
| 5 s, одночасно | 53.89 ms | 36.15 ms |
| 0.975 s, кожна модель окремо | 26.55 ms | 13.41 ms |
| 0.975 s, одночасно | 41.47 ms | 28.24 ms |

Ці числа стосуються поточного CPU/runtime та конкретного аудіо, не гарантовані для іншого комп'ютера. Час GUI, hardware capture і внутрішні буфери драйвера сюди не включені. Process RSS у JSON належить усьому процесу, а не кожній моделі окремо. EfficientAT показав меншу latency в усіх цих режимах. Його оригінальне навчання використовувало довші clips; результати на короткому live context можуть відрізнятися.

## Висновок і артефакти

Заміна усуває деградацію саме нашої INT8-версії YAMNet: тепер GUI виконує оригінальну FP32-функцію. У цьому експерименті EfficientAT швидший і кращий за exact-label retrieval на 20 повних clips. Доказу універсальної переваги за точністю на всіх AudioSet класах немає; для цього потрібна спільна повна multi-label ground truth.

- [Повні результати, mapping і кожне вікно](../reports/fp32-model-comparison/results.json).
- [CSV прогнозів обох моделей](../reports/fp32-model-comparison/predictions.csv).
- [Усі вектори score, NPZ](../reports/fp32-model-comparison/scores.npz).
- [Окремий benchmark: усі timings/percentiles/RTF](fp32-model-benchmark.json).
- [Протокол pytest: 51 passed, 8 warnings, 17.91 s](../reports/fp32-model-comparison/pytest.txt).

```powershell
.\.venv\Scripts\python.exe scripts/compare_fp32_models.py
.\.venv\Scripts\python.exe -m pytest -q
```

GUI smoke відрендерює всі сім вкладок на реальних FP32 прогнозах без відкриття microphone/loopback. Фізичне захоплення не запускалося автоматично.
