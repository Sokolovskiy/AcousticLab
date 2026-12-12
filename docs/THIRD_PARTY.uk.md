# Сторонні компоненти та attribution

- `vendor/yamnet`: Google YAMNet; copyright Google, Apache-2.0; повний текст у `vendor/yamnet/LICENSE`, notices у вихідних файлах.
- `vendor/efficientat`: EfficientAT, Florian Schmid, MIT; `vendor/efficientat/LICENSE`. Похідний preprocessing містить attribution у коді.
- Фрагменти TensorFlow Lite Micro у `research/quantization_formats_20261212/upstream-tflm`, `research/esp32s3_benchmark_20261212/source-audit` і `research/extended_formats_20261212/runs/extended-04/micro-sources`: Apache-2.0, notices у файлах збережені. Додано повний LICENSE із локального пакета esp-tflite-micro. Commit/URL/SHA-256 збережені в наявних manifests, де вони були записані.
- ESP-IDF managed components не включені до Git; версії й component hashes збережені у `firmware/dependencies.lock`: esp-nn 1.6.0 та esp-tflite-micro 1.4.4. Локальні LICENSE обох компонентів вказують Apache-2.0.
- Ваги й датасети виключені з Git. Для ESC-50 збережені наявні LICENSE та subset manifests; для FSD50K — LICENSE-DATASET і README. Умови окремих записів та джерел можуть відрізнятися; наявність коду під Apache/MIT не надає права розповсюджувати аудіо.
- `research/yamnet_extended/datasets/source_LICENSE.txt` та наявні source/dataset manifests зберігаються як джерела attribution.

Ліцензію для власного коду проєкту власник не визначив: кореневий LICENSE не створювався. Цей аудит зберігає наявні notices і виявляє прогалини; він не підтверджує права на публікацію кожного зовнішнього артефакту. Перед публікацією моделей чи датасетів потрібна перевірка умов відповідних джерел.
