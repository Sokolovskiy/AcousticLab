# Stage 8 — ESP32-S3 Audio Frontend Benchmark

Дата: 15 грудня 2026, Europe/Kyiv. Початковий HEAD і перевірений фінальний коміт Stage 7: `f8ee58c7b247f1681fca67ef8f4d15e331bf3d19`. Гілка main; початкове дерево чисте, сторонніх змін немає. Дослід збережено окремо, Stage 1–7 не перезаписані.

## Фактичний результат

На фізичній ESP32-S3 N16R8 обчислено frontend стандартної YAMNet: 18 детермінованих PCM16-входів, 3 hardware reset, 540 timed patches. Median **41322 мкс**, P95 **41500.3 мкс**, maximum **41510 мкс**. Нормалізація PCM і windowing збігаються поелементно точно. Log-mel не bit-exact: pooled MAE **0.0005086999255789133**, RMSE **0.001400366905802001**, max absolute error **0.021487712860107422**. Це виміряна похибка FP32 реалізацій, яку не приховано глобальним допуском.

Побудова патча на цій платі вкладається в application hop 0.5 с у досліджених ізольованих умовах. Це підтвердження можливості frontend, без висновку про одночасну роботу з моделлю, LoRa або live audio. Моделі не запускалися; W8A16, W16A16, Extended, production і пороги не змінювалися. Final Holdout нового корпусу не використовувався. Енергоспоживання не вимірювалося.

## Оригінальний контракт YAMNet

Аналіз виконано за незмінними `vendor/yamnet/features.py` і `params.py`; hashes у `reference-config.json`. Це ті самі Params та standard TensorFlow STFT path, що використовували Stage 4 і Stage 7; `tflite_compatible=False`. Джерела й ліцензії — [SOURCES.uk.md](SOURCES.uk.md).

- Вхід оригінального frontend — одновимірний mono float32 waveform 16 kHz з амплітудами [-1,1]. PCM16 — транспортна конвенція цього експерименту: signed little-endian int16, `float32(x)/32768`, діапазон [-1,32767/32768]. Немає peak/RMS normalization, DC removal, dithering чи pre-emphasis. Resampling тут відсутній, бо входи одразу 16 kHz.
- STFT: 25 мс = 400 відліків; hop 10 мс = 160. Periodic Hann `0.5 - 0.5*cos(2*pi*n/400)`, n=0..399; не symmetric Hann. Коефіцієнти FP32 з TensorFlow збережено точними бітами, а не повторно обчислено іншою DSP window utility.
- RFFT довжини 512, без FFT normalization; позитивні bins 0..256. Віконна функція застосовується до 400 відліків, потім 112 нулів праворуч. Немає centered STFT, reflect padding або зсуву початку кадру. Окремий TFLite-compatible helper upstream розміщує нулі інакше; його complex FFT не використовується як reference.
- Magnitude `sqrt(real²+imag²)`, не power. Mel: 64 трикутні смуги, 125–7500 Hz, TensorFlow `linear_to_mel_weight_matrix`, mel scale `1127*ln(1+f/700)`, нульовий DC row, без area normalization. Точна FP32 матриця 257×64 отримана з TensorFlow.
- Log-mel: натуральний логарифм `ln(mel + 0.001)`, не log10, dB або `ln(max(mel,epsilon))`.
- Повне вікно 0.975 с = 15600 відліків дає `(15600-400)/160+1=96` STFT frames. Додатковий waveform padding для нього не потрібний. Upstream `pad_waveform` доповнює короткий вхід до 15600 нулями праворуч, а довший — до цілого числа internal hops 7680 samples. Shorter/longer padding перевірений на ПК; device benchmark приймає лише точні 15600.
- Вихід C — row-major float32 `[time=96,mel=64]`, offset `time*64+mel`, не transpose. Canonical API patch `[1,96,64]`; application hop 0.5 с і internal patch hop 48 mel frames збережені. Продукційні виходи 522 класів не стосуються цього frontend-only досліду.

## Реалізація та залежності

ESP-IDF **6.1.0**, Git `fff9895c82d744c7237be8847347bdd1b07c6643`; CPU 240 MHz, Octal PSRAM 80 MHz, Flash 16 MiB. ESP-DSP **1.8.2**, registry content SHA у `firmware/dependencies.lock`, вимога upstream IDF >=4.2. Сумісність підтверджено реальною збіркою і трьома апаратними серіями. Використано `dsps_fft2r_fc32` → S3 AES3 і `dsps_bit_rev_fc32`; optimized symbol зафіксований у MAP. Complex FFT512 із нульовою imaginary частиною, збережені перші 257 комплексних bins. FP32 арифметика, без fast-math, без INT16 FFT.

ESP-DL audio utilities перевірено на pinned SHA `e7eba2388d892a71d99c2c9baf3d8e5dbac0cf1a`; hashes оглянутих файлів у provenance. Вони мають FFT/spectrogram/fbank, але defaults містять DC removal, preemphasis=.97, power spectrum, 26 mel bins і log clamp. Налаштування API можливе, однак числової тотожності їхньої побудови Hann/mel TensorFlow не встановлено. Окремої збірки саме ESP-DL audio з цим IDF не виконували, тому її сумісність тут не оголошується доведеною. Для контрольованого порівняння обрано тільки FFT із ESP-DSP та явні операції YAMNet із канонічними коефіцієнтами.

Mel multiplication використовує всі **461 ненульові** ваги початкової матриці, згруповані за смугою; порядок FFT bins у сумі зростає. Жодного порога sparsification, зміни коефіцієнтів або вилучення малих ненульових значень. Нульові доданки не обчислюються. ELF verification підтвердив байти PCM, Hann, offsets/bins/weights. Input fixtures у flash; normalized PCM і patch у internal heap; FFT workspace/magnitude статичні. Діагностичні масиви створюються у PSRAM після benchmark.

## Контрольні сигнали

18 входів: silence; синусоїди 50,125,440,1000,7490,7990 Hz з amplitude .5; mixture 250/1000/3500 Hz з .2 на компоненту; uniform white noise [-.8,.8); pink noise з Gaussian noise через FFT weighting 1/sqrt(f), DC=0 і peak=.8; impulses на indices 0,199,399,8000,15599; linear sweep 20→7900 Hz за .975 с, amplitude .8; 997 Hz з amplitudes 1/32768, .001, .99; DC +32767/-32768; чергування PCM limits. Seed **20261215**, Generator **PCG64**. Quantization — `rint(x*32768)` з clip[-32768,32767]. Результати signal generator, повні формули й порядок RNG у `prepare.py`; per-file SHA-256 і розміри у `input-manifest.json`. Ідентичність фактичного device PCM підтверджено точним порівнянням усіх normalized samples, а також ELF bytes.

## Числове порівняння

Усі шість етапів передані з пристрою для всіх 18 входів: 108 масивів. Немає NaN/Infinity; перевірено count/shape, відсутність duplicate/truncated records, точний input/windowing, heap integrity, сталість patch CRC32. Для FFT MAE/RMSE рахуються за real та imaginary компонентами; pooled metrics зважують елементи однакового етапу. Числа нижче не обнулено округленням; повні float values — у JSON.

| Етап | MAE | RMSE | Max abs | Relative L2 |
| --- | ---: | ---: | ---: | ---: |
| PCM normalization | 0.0 | 0.0 | 0.0 | 0.0 |
| Windowing | 0.0 | 0.0 | 0.0 | 0.0 |
| FFT (real/imag components) | 1.0058231443927224e-06 | 3.3295567964670428e-06 | 0.00014495849609375 | 6.402826815627167e-07 |
| Magnitude | 9.442651361293256e-07 | 2.763155789932919e-06 | 6.103515625e-05 | 3.757298511447843e-07 |
| Mel | 1.851698865382476e-06 | 4.116548538060299e-06 | 0.0001068115234375 | 4.1532804971841286e-07 |
| Log-mel | 0.0005086999255789133 | 0.001400366905802001 | 0.021487712860107422 | 0.00024284866274918208 |

Pointwise relative error визначена як abs(delta/reference) **тільки коли reference != 0**, без epsilon mask. Великі значення біля FFT нулів залишені у звіті; це погано обумовлена характеристика cancellation, а не прихований fail. Для повністю нульового reference relative L2 і pointwise mean/max — null. Кількість виключених exact zeros:

| Етап | Mean relative | Max relative | Виключені нулі |
| --- | ---: | ---: | ---: |
| PCM normalization | 0.0 | 0.0 | 39443 |
| Windowing | 0.0 | 0.0 | 98344 |
| FFT (real/imag components) | 0.1707726874972554 | 596.9130116959064 | 101835 |
| Magnitude | 0.03551327239362925 | 23.31474297444359 | 49434 |
| Mel | 0.0066862641963108555 | 0.6275005872949129 | 11904 |
| Log-mel | 8.067463833209422e-05 | 0.003310214306313861 | 0 |

Log-mel по входах:

| Вхід | MAE | RMSE | Max abs |
| --- | ---: | ---: | ---: |
| silence | 0.0 | 0.0 | 0.0 |
| sine_50 | 0.000889140646904707 | 0.0020058250805791494 | 0.012083053588867188 |
| sine_125 | 0.0007030856795608997 | 0.0011995414000865827 | 0.006288051605224609 |
| sine_440 | 0.0005430983195158964 | 0.0009097819898579985 | 0.006681919097900391 |
| sine_1000 | 0.00048514362424612045 | 0.0011963703027398904 | 0.005480766296386719 |
| sine_7490 | 0.000654437307578822 | 0.0016596075196716245 | 0.010947704315185547 |
| sine_7990 | 0.0003399678583567341 | 0.0006663365516542621 | 0.006675243377685547 |
| mixture | 0.0002512037754058838 | 0.0005597269046091018 | 0.002948284149169922 |
| white | 3.6785163122961723e-07 | 5.122682859652179e-07 | 6.556510925292969e-06 |
| pink | 4.0649130520857096e-07 | 5.4908253808128e-07 | 7.152557373046875e-06 |
| impulse | 1.5658874493359083e-08 | 8.279354107350595e-08 | 1.043081283569336e-06 |
| sweep | 0.0009715549111509366 | 0.0018652280987430906 | 0.017650604248046875 |
| amplitude_3.05176e-05 | 1.0749014715353648e-07 | 2.2770027503276059e-07 | 9.5367431640625e-07 |
| amplitude_0.001 | 1.7446776231129963e-06 | 2.850626928915109e-06 | 2.2411346435546875e-05 |
| amplitude_0.99 | 0.0007814411073923111 | 0.002080846184989468 | 0.021487712860107422 |
| dc_positive | 0.001264890655875206 | 0.002524384072459131 | 0.012407779693603516 |
| dc_negative | 0.0013042408972978592 | 0.0025136485404724605 | 0.012409210205078125 |
| alternating_limits | 0.0009657517075538635 | 0.0018883088647641776 | 0.009994983673095703 |

## Пояснення похибки та межі числового висновку

Нормалізація через степінь двійки точна в FP32; common Hann constants дають exact windowing. Розходження починається у FFT. Окремий NumPy FP64 FFT над тими самими FP32 window samples — діагностичний oracle, який не замінює TensorFlow reference; `numerical-audit.json` містить обидві похибки до нього. Unit roundoff u=2^-24. Максимальне спостережене complex FFT error / (u*L1(window)) = **37.631667838425884**. Це спостережувана масштабна оцінка, а не доведений універсальний bound DSP sine/cosine чи довільний pass threshold.

Найбільша log-mel різниця — amplitude .99, 997 Hz, frame15/band62: reference mel **0.000516521860845387**, device mel **0.00048428287846036255**; reference log **-6.491335868835449**, device log **-6.512823581695557**. Різниця mel ≈3.224e-5 у слабкій високочастотній смузі після FFT cancellation підсилюється похідною log `1/(mel+.001)` ≈674. Це пояснює log difference .02149; це не проста різниця останнього біта logf і не приховується форматом графіка.

Тести перевіряють propagation: |delta magnitude| <= |delta complex FFT| плюс FP32 roundoff; mel error <= abs(delta magnitude)·W плюс `gamma_514` accumulation term; log error <= abs(delta mel)/(min(mel)+.001) плюс FP32 add/log roundoff. `gamma_n=n*u/(1-n*u)`, для magnitude/log використано консервативні gamma_8 terms. Це перевірка узгодженості downstream з виміряною upstream похибкою, **не незалежний доказ точності FFT** і не сертифікована ulp-bound libm. Вона не вводить підібраний загальний log-mel tolerance. FP64 diagnostic окремо показує масштаб FFT rounding.

Висновок: контракт preprocessing і індексація відповідають стандартній YAMNet на перевірених входах; встановлено finite, відтворювані результати з наведеною FP32 похибкою. Bit-exact equivalence не досягнута. Допустимість max .02149 для незмінного класифікатора не встановлена: inference тут заборонений, а вимог до граничної frontend похибки не задано. Називати ці дані повною numerical interchangeability або доказом збереження accuracy не можна.

## Апаратний час

Кожна серія — окремий EN/RTS hardware reset, без відключення живлення. На кожний вхід один warmup, потім 10 timed patches. Загалом 180 samples/boot, 540 pooled. Total region містить normalization, windowing, FFT, magnitude, mel і log та контроль циклів; не містить UART, loading fixtures, finite/CRC checks, diagnostic copies чи delay. Переривання/OS scheduling не віднімаються. Час береться `esp_timer_get_time`, мкс. Це warm repeated execution з flash-resident PCM, не cold first-patch latency.

| Boot | Init, мкс | Min | Mean | Median | P95 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 646 | 41093.0 | 41343.6 | 41321.0 | 41500.3 | 41509.0 |
| 2 | 647 | 41092.0 | 41344.055555555555 | 41322.0 | 41500.4 | 41510.0 |
| 3 | 646 | 41093.0 | 41343.6 | 41321.0 | 41500.3 | 41509.0 |

Init summary, мкс (n=3): {'n': 3, 'minimum': 646.0, 'mean': 646.3333333333334, 'median': 646.0, 'p95': 646.9, 'maximum': 647.0}.

Pooled: {'n': 540, 'minimum': 41092.0, 'mean': 41343.751851851855, 'median': 41322.0, 'p95': 41500.3, 'maximum': 41510.0}. P95 — linear percentile, метод збережено у коді. Init включає allocation і DSP FFT table init, не boot time. Три init samples не є достатніми для надійної tail distribution. Повні per-input stats — summary.json.

Окремі instrumented profile passes, 18 входів × 3 boots = 54 samples/operation; значення — сума по 96 frames, мкс:

| Етап | Min | Mean | Median | P95 | Max |
| --- | ---: | ---: | ---: | ---: | ---: |
| PCM normalization | 1063.0 | 1221.7777777777778 | 1205.5 | 1333.0 | 1333.0 |
| Windowing | 2856.0 | 2888.1666666666665 | 2894.5 | 2899.35 | 2902.0 |
| FFT (real/imag components) | 22075.0 | 22085.48148148148 | 22083.5 | 22096.7 | 22102.0 |
| Magnitude | 7413.0 | 7429.074074074074 | 7430.0 | 7439.0 | 7439.0 |
| Mel | 2047.0 | 2117.5185185185187 | 2135.0 | 2149.0 | 2154.0 |
| Log-mel | 5975.0 | 5989.092592592592 | 5989.0 | 6001.1 | 6007.0 |

Profile має додаткові timer calls, їхній overhead не віднімається; суму профілю не підмінено вимірюванням total. Output CRC32 усіх 10 повторень кожного входу однаковий і збігається між трьома boots та binary diagnostic patch; це перевірка відтворюваності, не криптографічний доказ відсутності будь-якого збою UART.

## Пам'ять і прошивка

Однакові показники у всіх трьох boots, байти:

| Показник | До init | Після init / benchmark peak | Після diagnostics (boot1) |
| --- | ---: | ---: | ---: |
| Internal heap free | 372999 | 284987 | 284987 |
| Internal heap minimum free | 340968 | 252956 | 252956 |
| Largest internal free block | 278528 | 192512 | 192512 |
| PSRAM free | 8382864 | 8382864 | 7901568 |
| PSRAM minimum free | 8382864 | 8382864 | 7901568 |
| Largest PSRAM free block | 8257536 | 8257536 | 7864320 |
| Main task stack high-water free | 15624 | 15624 | 15592 |

Виміряний приріст internal heap allocation frontend **88012 bytes**; normalized buffer payload62400 і patch24576 bytes, решта — DSP/allocator. Static workspace FFT4096 і magnitude1028 bytes не входить до heap delta. Додаткового PSRAM heap для звичайного frontend не виділено; diagnostic heap delta **481296 bytes**, включно з allocator/system overhead. Minimum-free — low-water mark з моменту boot, тому містить і startup transients; це не sampled RSS і не можна приписати весь startup peak frontend. Stack budget16384, minimum free15592 після diagnostics. Whole-image static size з linker MAP: DIRAM58662 bytes (data13147, bss8000, решта code/alignment), IRAM16384 bytes; ці статичні totals не додавати повторно до heap-free measurements як одну категорію.

App BIN **779664 bytes**, включно з усіма 18 PCM fixtures (561600 bytes), firmware і coefficients; без моделі. Це не розмір production frontend-only image. Firmware size JSON, повний sdkconfig, BIN/ELF/MAP hashes і build logs збережені. Heap integrity checks пройшли до/після diagnostics; це разом із exact windowing і array shape перевіряє практичні indexing/memory faults, але не замінює формальну верифікацію C.

## Виявлені проблеми та обмеження

Перший dense candidate дав близько3.265 с/patch; його окремий profile на silence: mel3217634 мкс. Обхід щільної flash-матриці зі stride64 і нульовими доданками домінував у цьому профілі. Cache-miss counters не вимірювалися, тому вплив кешу окремо не доведено. Candidate capture припинено після діагностики, його source/BIN/UART збережені як dense-attempt; це не фінальна серія. Заміна на exact sparse traversal скоротила final mel profile приблизно до2.1 мс без зміни параметрів.

Перша compilation attempt зупинена strict format check uint32_t/%u; виправлено явним cast, checks не вимикали. Початковий decoder відхилив capture через boot bytes115200 перед READY921600; виправлено лише виявлення READY у boot prefix, binary payload/count/finite validation не послаблено. Первинні журнали збережені. Ранній повний Stage8 test run відбувся ще до завершення restore і закономірно відхилив відсутній final-device-state; фінальний запуск після відновлення обов'язковий.

Синтетичні PCM16 не представляють усі float32 amplitudes чи реальне акустичне середовище. Немає microphone/I2S/resampling/stream assembly, concurrent inference, network/LoRa, thermal/power-cycle endurance, power measurement або контролю всіх DSP/libm rounding cases. Час math із fixtures не є end-to-end latency живої системи. Щонайбільше три reset серії підтверджують відтворюваність цього ізольованого firmware.

## Графіки та відтворюваність

У plots/ — 18 наборів reference/device/absolute error, однакова color scale для reference/device, окрема лінійна шкала помилки без логарифмічного маскування. Осі — STFT time і mel index, не лінійна частота.

![Amplitude .99: еталон, ESP32-S3, абсолютна похибка](plots/14-amplitude_0.99.png)

![Sweep: еталон, ESP32-S3, абсолютна похибка](plots/11-sweep.png)

Код генерації, firmware, config, dependencies.lock, pip locks, source manifests, compact metrics, повні timing/memory metadata і review logs у Git. Dense arrays, UART raw, Flash/BIN/ELF/MAP залишаються локально за переліком SHA-256 у excluded-artifacts.json; незалежного зовнішнього backup немає. Команди — [README.uk.md](README.uk.md). Фінальний стан Flash і перевірки — final-device-state.json та checks.json; фінальний seal містить hashes усіх доказів. Push не виконується.

## Остаточне відновлення та перевірки

Початковий Flash повністю відновлено. Verify-flash успішний; SHA-256 усіх 16777216 байтів readback збігається з backup: `847ad7d24e86c7efbd36216cc1508e0430a53964ecca988d85b32a1be71c436d`. Фактичні suites пройшли: **216 tests**, включно з 11 Stage 8; repository має 66 наявних warnings. Stage 7 integrity перевірив 1367 локальних файлів за SHA-256. Exit codes і logs — checks.json та execution.json. Signed zero врахований у bit-exact перевірці: silence FFT може мати нульову числову похибку й різні біти знака нуля.
