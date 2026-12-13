# Атрибуція та ліцензії

- ESC-50: незмінна атрибуція кожного з 677 записів у manifest та попередньому `ESC50-LICENSE.txt`.
- FMA: Michaël Defferrard, Kirell Benzi, Pierre Vandergheynst, Xavier Bresson, *FMA: A Dataset For Music Analysis*, ISMIR 2017. [Публікація](https://arxiv.org/abs/1612.01840). Імена виконавців, track/album IDs, назви треків і точні опубліковані назви ліцензій збережено в `acquired.json` та `source_original_annotation.metadata` кожного прийнятого запису. Метадані FMA: CC BY 4.0; аудіо має індивідуальні ліцензії, див. `SOURCES.uk.md`.
- LibriSpeech: Vassil Panayotov, Guoguo Chen, Daniel Povey, Sanjeev Khudanpur, *LibriSpeech: An ASR corpus based on public domain audio books*, ICASSP 2015. Оригінальна ліцензія й таблиці читців/книжок/розділів у `sources/librispeech/LibriSpeech/`; [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- TUT: Annamaria Mesaros, Toni Heittola, Tuomas Virtanen, *TUT database for acoustic scene classification and sound event detection*, EUSIPCO 2016. Запис і розмітка: Eemi Fagerlund та Aku Hiltunen. [DOI 10.5281/zenodo.1040179](https://doi.org/10.5281/zenodo.1040179). Незмінний EULA: `sources/TUT-EULA.pdf`; копія publisher README та первинних анотацій — у `sources/tut/`.

Імпортовані людські мітки джерел не є ручною перевіркою AcousticLab. Ліцензії
похідних компактних manifests не розширюють права на вихідне аудіо.
Незалежна резервна копія локальних виключених артефактів не підтверджена.

Немузичне доповнення TUT 2016: ті самі автори та збирачі; джерела
[development](https://doi.org/10.5281/zenodo.45759) і
[evaluation](https://doi.org/10.5281/zenodo.996424). Оригінальні EULA й README
кожної частини — `sources/tut2016/TUT-sound-events-2016-*/`.
