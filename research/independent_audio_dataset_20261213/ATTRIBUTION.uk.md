# Авторство та ліцензії

ESC-50: Karol J. Piczak, *ESC: Dataset for Environmental Sound Classification*,
ACM Multimedia 2015. [Репозиторій та умови](https://github.com/karolpiczak/ESC-50).
Зафіксовано revision `33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6`.
Upstream LICENSE збережено без змін як `ESC50-LICENSE.txt`; канонічні WAV,
CSV та LICENSE перевіряються через Git blob SHA-1 pinned source-tree, аудіо —
також через SHA-256. Кожний прийнятий запис має початковий Freesound URL,
ім'я uploader, індивідуальну ліцензію і рядок attribution у manifest.

Колекція ESC-50 має CC BY-NC 3.0; окремі файли зберігають умови їхніх авторів.
Локальні аудіо не публікувалися та не додаються у Git. Призначення цього зрізу —
локальне некомерційне дослідження; розповсюдження та комерційне використання
цим завданням не виконувалися. Наявність Git metadata не є резервною копією аудіо.

Канонічна карта — наявна карта AcousticLab YAMNet Extended: перші 521 рядок
ідентичні `models/yamnet_class_map.csv`, 522-й вихід залишено незмінним.
Походження початкової онтології — [AudioSet](https://research.google.com/audioset/download.html),
CC BY-SA 4.0 для онтології. Цей каталог додає схему та зіставлення; не змінює карту.

Для інших розглянутих корпусів див. `SOURCES.uk.md`; їхні аудіодані не включено.
