# Походження моделей та перевірка INT8

**Розширена real-audio перевірка PTQ v2 не пройдена:** поточні score не відтворюють FP32 достатньо близько. Перевірка походження ваг і функціональні тести не встановлюють числову еквівалентність. Див. [52 записи та 477 live-вікон](yamnet-real-audio-validation.md).

## Прийнятий варіант YAMNet

За явним вибором користувача за замовчуванням використовується **Google YAMNet Mel INT8 · verified local PTQ v2**. Це справжній INT8 TFLite з Mel-входом, отриманий з оригінальних попередньо навчених Google ваг, без навчання. Це окремий артефакт, а не файл з Hugging Face.

- Ваги: [Google yamnet.h5](https://storage.googleapis.com/audioset/yamnet.h5), SHA256 `13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744`.
- Код Google: commit `bdd08ddf6f23b0ee43f18dc3c531b0ca3daff9cd`, збережений у `vendor/yamnet`.
- Скрипт `scripts/prepare_yamnet.py` спочатку завантажує ваги за топологією в офіційний waveform model, переносить усі масиви в mel model і перевіряє їхню точну рівність. `by_name=True, skip_mismatch=True` не використовується.
- PTQ: TensorFlow 2.15.1, усі обчислювальні тензори INT8 / INT32, 161 детермінований PCM calibration patch, seed 20261210. Калібрування синтетичне; навчання відсутнє.
- Локальний файл: `models/yamnet-google-verified-int8.tflite`, **4 049 368 байтів**, SHA256 поточного файла `ed80ea32a77ae786345b1d0ba228b18b754e49864633ba9cda0fbcf8810a55cb`. При повторній конвертації службові імена/байти можуть відрізнятися; локальний JSON manifest містить актуальний hash.
- Вхід `[1,96,64] int8`: scale `0.045869722962379456`, zero point `23`. Вихід `[1,521] int8`: scale `0.00390625`, zero point `-128`.
- 3 751 369 Keras model variables, включно зі статистикою BatchNorm. Після згортання BatchNorm TFLite містить 3 718 016 елементів INT8-констант; це інший показник, ніж кількість змінних Keras.
- Ліцензія: Apache-2.0, копія у `vendor/yamnet/LICENSE`.

Препроцесинг повторює Google: 16 kHz mono, periodic Hann 400, hop 160, FFT 512, **magnitude**, 64 HTK mel bands 125–7500 Hz, `log(mel + 0.001)`, 96 кадрів / patch, 48 кадрів / hop. Один patch потребує 15 600 PCM samples (0.975 s), хоча 96 mel hops становлять 0.96 s. Для повного покриття вікна додається тиша, і її тривалість показується. Оцінки patches усереднюються; softmax відсутній.

## Аудит запитаного Hugging Face артефакту

[chayuto/yamnet-mel-int8-tflm](https://huggingface.co/chayuto/yamnet-mel-int8-tflm), revision `43178fa4e1adb03a3a108bf5453061e89f8de89c`, збережений як `models/yamnet.tflite` для аудиту. 4 052 672 байти; SHA256 `d6f508a6a5cb9926f3e5d6fb20d21e2127c3d9eff42c37cf8e8b4c1f5c2b1948`. Картка декларує Apache-2.0, оригінальні Google ваги, синтетичне PTQ-калібрування.

Фактичний dense kernel цього артефакту після деквантування має кореляцію **0.0001938** з оригінальним Google kernel. На цифровій тиші він дає Top-1 `Tubular bells`, тоді як Google дає `Silence`; середня абсолютна розбіжність 521 оцінки ≈0.506. Це не узгоджується з малою похибкою INT8. Причина конвертації остаточно не встановлена; provenance попередньо навченого класифікатора не підтверджено. Скрипт репозиторію використовує завантаження `by_name=True, skip_mismatch=True`, яке може пропустити невідповідності, але це саме по собі не доводить причину.

Окремо картка описує power spectrum та `log + 1e-10`, що суперечить оригінальному front end і коду архітектури, використаному конвертером. Код конвертера збережений у `vendor/convert_yamnet.py` без виконання.

Опублікований варіант доступний лише як явно позначений **unverified** у Settings → YAMNet; його не слід використовувати для висновків про якість оригінальних попередньо навчених ваг.

## EfficientAT MN04

[Офіційний EfficientAT](https://github.com/fschmid56/EfficientAT), commit `a425fdce92572e602a1d5634799bd9f1f2efa806`, MIT. Checkpoint: **`mn04_as` → `mn04_as_mAP_432.pt`**, release `v0.0.1`.

- Архітектура MobileNetV3 width multiplier **0.4**, MLP head, 527 оригінальних AudioSet класів.
- Ваги **4 066 513 байтів**; SHA256 `899a8c6217063f6941793102a2780b3dd788ab11fce468d9cf5f0577c453321c`.
- Фактично **983 599 параметрів**, обчислено `sum(p.numel() for p in model.parameters())`.
- CPU inference **FP32**, без квантування; строгий `load_state_dict(..., strict=True)`, завантаження `weights_only=True`.
- Офіційний `AugmentMelSTFT.eval()`: 32 kHz, pre-emphasis 0.97, symmetric Hann 800, hop 320, FFT 1024, 128 Kaldi mel bands, fmax 15000 Hz, `(log(power_mel + 1e-5) + 4.5) / 5`. Аугментація вимкнена.
- Вхід `[1,1,128,T] float32`; вихід `[1,527] logits`, до яких застосовується незалежний sigmoid.
- Оригінальний mapping з `metadata/class_labels_indices.csv`. Спільні з YAMNet 521 класи зіставляються за MID, шість додаткових показано в Comparison.

Vendored EfficientAT змінений лише для namespace-імпортів і читання metadata відносно файла замість поточної робочої папки. Google має відносний імпорт `features` та сумісний імпорт `tensorflow.keras` замість `tf_keras`. Математика офіційних моделей не змінена. Ліцензії збережені.

## Обмеження кількісної перевірки

Поточні числа PTQ v2 збережено в `model-verification.json`; наведені далі історичні числа PTQ v1 — у `model-verification-v1.json`. Різницю бекендів та квантування виходу виправлено у v2: див. `yamnet-score-fix.md`. На тиші, noise, metro та speech/whistling фрагментах mean absolute error локального INT8 проти FP32 становить приблизно 0.001–0.005, але окремі оцінки відрізняються до **0.506**. На seeded noise Top-1 відрізняється. На тиші, metro та speech/whistling Top-1 збігається. Синтетичне калібрування залишається суттєвим обмеженням; мала середня похибка серед багатьох майже нульових оцінок не означає високу якість.

EfficientAT adapter відтворює прямий офіційний forward на тих самих ресемпльованих PCM samples з максимальною спостереженою абсолютною різницею **0.0**. Google mel відтворено з максимальною спостереженою різницею близько **0.0001531** (числова точність FFT/filterbank). Це smoke/reference перевірки, не оцінка accuracy на розміченому тестовому наборі.
