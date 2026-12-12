# Аудит відкритих джерел аудіо

Перевірено 11 грудня 2026 року. Використані записи — реальні, синтетичне аудіо не додається до навчання чи PTQ.

| Джерело | Доступність і ліцензія | Рішення |
|---|---|---|
| [Svanström: Drone-detection-dataset](https://github.com/DroneDetectionThesis/Drone-detection-dataset) | 90 WAV; Drone/Helicopter/Background; [CC0-1.0](https://github.com/DroneDetectionThesis/Drone-detection-dataset/blob/442d0c6750708cc221636f7a1fd31cbd8cb0aeb8/LICENSE). Зафіксовано commit 442d0c6750708cc221636f7a1fd31cbd8cb0aeb8. | Завантажено; 89 унікальних після вилучення точного дубліката. Розмітка на рівні файла, ID вихідних сесій відсутні. Пілотна оцінка за файлами. |
| [DroneAudioDataset](https://github.com/saraalemadi/DroneAudioDataset/blob/master/LICENSE.md) | Окрема обмежувальна ліцензія; не слід автоматично вважати permissive. | Не використовувався; для першого експерименту обрано джерело з явно зафіксованою CC0. |
| [DDL, Zenodo 6459183](https://zenodo.org/records/6459183) | 12.6 GB real ZIP і 4.6 GB synthetic ZIP. Імена містять flight/recording session IDs. | Перспективний для незалежного сесійного тесту; не завантажувався в цьому компактному пілоті. Ліцензію конкретного архіву необхідно окремо зафіксувати перед використанням. |
| [UAV + speech, Zenodo 15190811](https://zenodo.org/records/15190811) | Приблизно 12 GB, окремі ZIP за апаратами. Аудіо UAV і мови у присутності UAV. Формулювання про CC-BY для AAM саме по собі не доводить ліцензію кожного WAV. | Не використовувався; потрібна окрема перевірка data license і групування за сесіями. |

Не завантажувалися великі архіви чи дані з непідтвердженою ліцензією. Контрольний AudioSet Strong тест використано з наявного проєкту лише для збереження початкових категорій; його WAV/FLAC не додаються до нового навчання. Ліцензії AudioSet annotations і YouTube-записів не прирівнюються одна до одної.

Публікація походження використаного набору: Svanström F., Alonso-Fernandez F., Englund C. (2021), [A Dataset for Multi-Sensor Drone Detection](https://www.sciencedirect.com/science/article/pii/S2352340921007976). Dataset DOI: [10.5281/zenodo.5500576](https://doi.org/10.5281/zenodo.5500576). Походження кожного використаного WAV простежується до шляху за immutable commit у `datasets_manifest.csv`; походження довших первинних сесій цим не встановлюється.
