# Stage 9.1 — методика

Джерело принципу погоджене користувачем: `C:/Projects/ESP_FiberDroneAudio_TX`,
`main/audio_processing.c`, `main/audio_config.h`, `main/main.c` та README.
README описує перенесення gain/limiter з попереднього STM32 TX; оригінальний
STM32 source у цьому дослідженні не знайдений і незалежно не звірений.
Commit і SHA-256 фактично прочитаних файлів збережені у results.
Чужий source не копіюється до Git: ліцензію на повторне поширення не підтверджено.

Адаптація зберігає Q8 gain, блок 16 відліків, peak detector, миттєвий attack,
release +4/256 на блок, початковий gain рівний замовленому. Для піка P ціль
`min(requested_gain*256, floor(1048576*256/P))`, для P=0 — замовлений gain.
Якщо ціль нижча за стан, стан одразу дорівнює цілі; інакше зростає на 4 Q8
до цілі. Один gain застосовується до всього блока після перегляду його піка.
Це блокова затримка до 1 мс при 16 kHz, а не причинний sample-by-sample limiter.
Останній неповний блок обробляється за його фактичною довжиною.
Максимальний release від майже нуля до ×64 — приблизно 4,096 с;
його тривалість залежить від замовленого gain. При новому піку release скидається.
Тривалість блока тут 1 мс; в TX з nominal 16666,67 Hz вона була 0,96 мс.

Поріг 1048576/8388608=0,125 FS = −18,0618 dBFS збережено з джерела.
Це свідомо низький поріг. Навіть ×1 може активувати limiter на гучному вході.
Квантування Q8 може дати пік трохи нижче порога. DC та фоновий шум зберігаються.
Немає AGC, шумозаглушення, фільтрів, нормалізації, dither чи resampling.

На відміну від PCM16 TX тут вихід PCM24: `floor(pcm24*gain_q8/256)`.
Fixed Gain: ціле множення з saturation у [−8388608; 8388607]. Операції до
saturation виконуються в int64. Gain ×1 у Fixed побайтово зберігає PCM24.
Mono WAV 16 kHz призначені для локального прослуховування; правий неактивний
I²S слот не використовується. Вихідні .s32le не змінюються.

Метрики обчислені з точних відліків, записаних у WAV, без видалення DC:

- Peak dBFS: `20 log10(max(abs(pcm24))/2^23)`.
- RMS dBFS: `20 log10(sqrt(mean((pcm24/2^23)^2)))`.
- Clipping: число та частка відліків, що потребували saturation до PCM24;
  rail_samples окремо рахує точні крайні коди. Це різні показники.
- Limiter active: частка відліків з applied gain нижче requested gain,
  включно з release; останній блок зважується за реальною довжиною.
- Фактичний gain: RMS(output)/RMS(input), включно з квантуванням і clipping.
  Окремо — min/mean/max керувального gain. Для тиші RMS gain та dBFS — null.

Для кожного ×1…×64 збережено before/fixed/limiter waveform, збільшений
фрагмент навколо найбільшого вхідного піка та спектрограму PSD.
Спільні шкали waveform ±1 FS, PSD −120…−30 dBFS/Hz; Hann NFFT512,
overlap384, без зміни аудіо. Це не mel frontend. Окремо — applied gain у часі.
Звичайний waveform малюється min/max bins для збереження коротких піків.

Відтворення з кореня репозиторію:

```powershell
.venv/Scripts/python.exe research/esp32s3_stage9_1_20261215/evaluate.py --output research/esp32s3_stage9_1_20261215/reproduction-01
.venv/Scripts/python.exe -m unittest discover -s research/esp32s3_stage9_1_20261215 -p test_evaluate.py -v
```

Автотести completed evidence перевіряють канонічний `results`; новий run
порівнюють з ним за WAV SHA-256 та comparison.json. Скрипт відмовляється
перезаписувати наявний output. `evaluate.py --seal` — завершальна інвентаризація
після тестів і звіту; manifest не включає сам себе.
