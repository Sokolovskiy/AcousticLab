# Аудит незалежних джерел — Stage 7, 15.12.2026

Аудит стосується незалежності від відомих calibration/evaluation AcousticLab.
Незалежність від усього навчання публічної YAMNet не доведена. Вебсторінку
не прирівнюємо до фактично завантаженого аудіо.

| Джерело | Розмітка та придатність | Рішення |
| --- | --- | --- |
| [ESC-50](https://github.com/karolpiczak/ESC-50) | 2000 уривків, 50 категорій, мітка основного звуку; не повна multi-label перевірка супутніх подій | Уже використовувався. Відсутня мітка не створює Negative; новий quality benchmark не формуємо |
| [FSD50K](https://zenodo.org/records/4060432), [опис протоколу](https://signalprocessingsociety.org/sites/default/files/uploads/publications_resources/docs/FSD50KFonseca.pdf) | Eval має вичерпні анотації в області словника; dev може мати пропуски. Помилки експертів можливі | Весь eval раніше оцінювався за історичним аудитом; повторне використання не незалежне |
| [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html) | 8732 уривки з 10 класів, відомі parent Freesound IDs; класифікація основної події | Не дає вичерпних негативів для 521 класу; нове аудіо не завантажували |
| [AudioSet Strong](https://research.google.com/audioset/download_strong.html) | Часові мітки; окремий ground-truth release містить явні Positive/Negative. Права на аудіо окремі від анотацій | Придатний кандидат після нового аудіо/source audit; попередні shards і ризик перетину з AudioSet pretraining обмежують незалежність |
| [DESED public eval, pinned record 4560759](https://zenodo.org/records/4560759), [репозиторій](https://github.com/turpaultn/DESED), [протокол DCASE](https://dcase.community/challenge2019/task-sound-event-detection-in-domestic-environments) | Реальні записи, сильні анотації 10 domestic targets; таблиця авторів/ліцензій у самому архіві | Фактично отримано архів, перевірено опублікований MD5 та збережено SHA-256. Приймаємо лише записи з явною per-file CC-BY ліцензією та автором, без відомого історичного перетину |

DESED targets не тотожні всім класам YAMNet: видавець прямо зазначає складені
категорії. Шість прямих проєкцій: Speech, Dog, Cat, Blender, Frying (food),
Vacuum cleaner. У межах цього протоколу відсутність target у повній анотації
дає scoped Negative. Це не перетворення Unknown на Negative. Решта 515
YAMNet-виходів залишаються Unknown, навіть коли джерело має споріднену мітку.
Alarm/bell/ringing, Dishes, Running water, Electric shaver/toothbrush не
розкладаємо автоматично на окремі виходи або ширших предків.

Це звужує покриття, проте уникає неоднозначної розмітки. Природні звуки
представлені лише Dog/Cat; погода, вода в природі, птахи та широкий спектр
побутових/людських подій не отримують повного quality assessment.

# Атрибуція й відновлення

DESED public evaluation: Nicolas Turpault, Romain Serizel, Ankit Shah,
Justin Salamon. DOI: [10.5281/zenodo.4560759](https://doi.org/10.5281/zenodo.4560759).
Персональні uploader, uploader_id, оригінальний URL і ліцензія кожного
прийнятого запису збережені в `data-manifest.json`; review-копія таблиці
`license_public_eval.tsv` зберігається поряд із цим звітом. У ній усі поля
взято в лапки, значення клітинок тотожні оригіналу (`license-normalization.json`);
початкові байти залишаються у виключеному `data/`. Перелік усіх
member hashes — `release-manifest.json`. Аудіо й архів виключено з Git.
Відновлення потребує точних байтів архіву, MD5 і SHA-256; URL сам собою
не гарантує майбутньої доступності. Незалежної резервної копії немає.

Опис DESED на Zenodo вказує Creative Commons для аудіо; для прийняття
використано суворішу перевірку явного рядка ліцензії кожного файла.
Відсутні/порожні рядки не вважаємо дозволом. Первинний `public.tsv`
з репозиторію перевірено на рівність анотаціям усередині pinned архіву;
саме ця рівність, а не рухомий `master`, фіксує використану версію.
