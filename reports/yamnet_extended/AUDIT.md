# Аудит вихідного Acoustic Model Lab

Перевірено 11 грудня 2026 року перед розширенням.

README описував поточний Improved YAMNet INT8. `docs/architecture.md` та частина старих звітів описують попередню FP32/двомодельну версію й не є достовірним описом активного GUI. Фактичний `MainWindow.load_models` завантажував лише `ImprovedYamnetAdapter`; settings примусово мігрували старі варіанти на Improved. Окремий selector у Model Manager тепер зберігає цей default та повертає доступ до контрольних моделей для лабораторного порівняння.

| Компонент | Фактичний стан до змін | Використання в експерименті |
|---|---|---|
| YAMNet FP32 | Офіційний vendored Google YAMNet; `yamnet-reference.h5`; mel core отримує всі ваги waveform reference із точною array equality; 521 незалежний sigmoid | Початковий заморожений backbone і classifier, числовий еталон |
| Improved INT8 | Закріплений SHA256 96c61c5f…; 4 044 176 B; builtin integer CPU kernels без XNNPACK | Незмінний контрольний реліз, default GUI збережений |
| EfficientAT MN04 FP32 | Збережені PyTorch weights `mn04_as_mAP_432.pt`, width0.4; 527 logits → sigmoid, official AugmentMelSTFT.eval | Повернуто вибір у тій самій панелі; доступний для offline comparison |
| Frontend YAMNet | Mono/resample16k, periodic Hann400, hop160, FFT512 magnitude, HTK64 bands125–7500, log .001; 96×64 patches hop48 | Повторно використано `src.models.yamnet.patches`; окремий frontend не написано |
| Квантування | `prepare_yamnet.py` та `build_live_ptq_candidates.py`: real calibration, BN folding, channel equalization, bounded logits | Повторно використано equalization і stabilization; параметризовано число виходів |
| Карта класів | CSV `index,mid,display_name`, 521 послідовний індекс; load_labels вимагав зовнішній count | Підтримано count із карти, додано custom:drone без підміни AudioSet MID |
| Оцінювання | `src.research`: duration-weighted non-overlap <=10s clip evaluation, MID mapping, micro/macro/AP/per-class; live study має окремі 0.975s/hop0.5 windows | Offline comparison використовує існуючу Evaluation; додано known_mids для частково перевірених міток |
| Датасети | Локальні ESC-50, FSD50K, AudioSet Strong і calibration mel; legacy study artifacts і SHA256 збережені | Для нового класу завантажено окремий CC0 набір; старий test не використовується для навчання |
| Тести | Наявні DSP, queues, capture mocks, codecs, Qt, adapters, PTQ, пороги та datasets split checks | Запускається весь попередній набір разом із новими тестами |

Попередній frozen live test: 361 відео / 6768 вікон / 103 розмічені класи. FP32 micro-F1 44.04%, Improved INT8 40.84%, пороги 0.049 і 0.085 відповідно. Це не якість усіх 521 класів. `docs/yamnet-live-int8-improved.md`, `reports/yamnet-int8-improved/` та `reports/live-thresholds/` зберігають протоколи. Раніші PTQ експерименти також мали невдалі кандидати; факт integer-only конвертації не гарантує якості.

Основні файли аудиту: README, `docs/architecture.md`, `docs/fp32-model-comparison.md`, `docs/yamnet-real-ptq-results.md`, `docs/yamnet-live-int8-improved.md`, `docs/testing-report.md`, `docs/drone-detection-plan.md`; `src/models/{base,yamnet,yamnet_fp32,yamnet_improved,efficientat,manager}.py`, `src/{dsp,research,live_thresholds,config}.py`, `src/ui/main_window.py`; vendored YAMNet та scripts build/evaluate/prepare pipelines. Попередній план окремого Drone adapter не використано як фінальну архітектуру: експорт має один Dense522 й один inference.

Середовище містить `.venv` і готові ваги, але директорія не є Git checkout. Експерименти ізольовані в `research/yamnet_extended/`; контрольні файли перевіряються до й після запуску, результат у `control_integrity.json`. Сумісність із ESP32-S3 N16R8 без фізичних вимірювань не підтверджується.
