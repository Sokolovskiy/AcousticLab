# Поточна версія: YAMNet FP32

YAMNet виконує оригінальні Google features та FP32 core без квантування. Історичні INT8 деталі нижче не застосовуються до активної моделі; поточні результати — `fp32-model-comparison.md`.

# Архітектура

```mermaid
flowchart TD
    MIC[SoundDevice microphone] --> Q[Bounded capture queue · 64 blocks]
    WASAPI[PyAudioWPatch WASAPI loopback · stereo] --> Q
    FILE[SoundFile decoder + optional SoundDevice playback] --> Q
    Q --> D[Audio dispatcher · contiguous sample timeline + epoch]
    D --> VIS[Locked latest 2 s snapshot]
    VIS --> DSP[Waveform / FFT / spectrogram / RMS / peak]
    D --> B[Shared immutable source window · default 0.975 s / 0.5 s hop]
    B --> YQ[Latest queue · default 1 window]
    B --> EQ[Latest queue · default 1 window]
    YQ --> YP[Mono → 16 kHz → Google magnitude log mel → 96 × 64 patches]
    YP --> Y[Original Google YAMNet FP32 CPU]
    Y --> YR[Mean patch sigmoid scores · 521 classes]
    EQ --> EP[Mono → 32 kHz → official AugmentMelSTFT.eval]
    EP --> E[Official mn04_as · FP32 PyTorch CPU]
    E --> ER[Independent sigmoid scores · 527 classes]
    YR --> QT[Qt queued result signals]
    ER --> QT
    QT --> UI[Model panels / classes / input mels]
    QT --> C[Compare only equal epoch + source start/end, join by AudioSet MID]
```

Захоплення запускається лише кнопкою **Start**. Ініціалізація моделей не відкриває аудіопотоків. Один callback копіює блок PCM у неблокувальну чергу. Dispatcher зводить канали до mono, зберігає останні дві секунди для візуалізації та формує спільні вікна. Повільний inference не блокує захоплення або іншу модель: переповнення черги замінює найстаріше очікуване вікно, лічильники показують пропуски окремо.

Час у результатах — індекси відліків джерела / частота дискретизації. Epoch змінюється після перемотування або повідомлення про переповнення capture. Розрив послідовності скидає накопичений контекст. Вікна мають фактичні межі; доповнення тишею, яке потрібне YAMNet для останнього STFT patch, зберігається окремо. Наприкінці файла аналізується також неповний залишок. Різні часові межі ніколи не об'єднуються в один рядок порівняння.

Capture watchdog використовує monotonic timestamp кожного callback: за відсутності нових блоків 0.5 s GUI очищує поточні дані й показує очікування джерела. Жодних синтетичних PCM blocks або прогнозів Silence не додається. Loopback callback після такого проміжку змінює epoch, тому нове вікно не змішує samples до й після паузи. Результат старого epoch, що завершився пізніше, використовується лише для часово узгодженого Comparison. Stop блокує повторне показування вже відправлених Qt signals як активних детекцій.

Timestamp останнього sample кожного вікна походить від часу callback з поправкою на позицію в блоці. Prediction вимірює очікування до початку preprocessing, GUI показує також вік вихідного аудіо. Внутрішня latency драйвера не вимірюється. Live default 0.975 s відповідає одному повному YAMNet patch без доповнення; коротший контекст EfficientAT явно відрізняється від 10 s навчальних clips. Offline benchmark/evaluation використовують власні інтервали до 10 s.

Рівні та DSP обчислюються з фактичного PCM. Графіки оновлюються таймером GUI; відображення не змінює модельний препроцесинг. Кожний адаптер належить одному inference worker. Offline benchmark та evaluation запускаються тільки після завершення live workers, тому адаптери не викликаються конкурентно двома задачами.

Завантаження, локальна PTQ-конвертація, ініціалізація, benchmark, evaluation і завершення потоків виконуються у фонових QThread-задачах. Вихід чекає їхнього коректного завершення. Черги аудіо/моделей, вікна Comparison (500), динаміка класів (300 прогнозів) і вимірювання latency (1000) обмежені.

Benchmark виключає три прогріви та зберігає окремі затримки препроцесингу й inference. Concurrent mode запускає два адаптери через незалежні executor threads. Evaluation використовує однакові файли, не перекривані вікна до 10 секунд і зважене за тривалістю усереднення оцінок на рівні файла. Спільні класи проектуються за MID перед порівнянням метрик.
