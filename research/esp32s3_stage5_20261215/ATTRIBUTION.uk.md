# Джерела й ліцензії Stage 5

Аудит стандартної публічної Google YAMNet, 521 категорія; ваги та class map
не дублюються, їхні SHA-256 і attribution залишаються в Stage 4.
YAMNet — TensorFlow Authors, Apache-2.0; `third-party-licenses/YAMNet-LICENSE`.
Джерело: https://github.com/tensorflow/models/tree/master/research/audioset/yamnet

ESP-DL — Espressif Systems, MIT; `third-party-licenses/ESP-DL-LICENSE`.
Зафіксований commit: https://github.com/espressif/esp-dl/tree/e7eba2388d892a71d99c2c9baf3d8e5dbac0cf1a

ESP-PPQ — Apache-2.0; `third-party-licenses/ESP-PPQ-LICENSE`.
Зафіксований commit: https://github.com/espressif/esp-ppq/tree/8af54796548b9b43c0b55420499ad9a300b1bc8c

У цьому каталозі новий діагностичний код, без копії повних сторонніх бібліотек.
Scalar witnesses містять компактні числові значення з публічних параметрів
YAMNet для перевірки арифметики. Незалежний minimal control використовує
власні синтетичні числа. Нова акустична вибірка не створювалася.
