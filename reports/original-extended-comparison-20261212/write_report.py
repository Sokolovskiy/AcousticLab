"""Render measured data into a Ukrainian report; reads only existing results."""
import json
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
D=json.loads((P/'results.json').read_text(encoding='utf-8'))
M=json.loads((P/'models.json').read_text(encoding='utf-8'))
keys=['original_fp32','improved_int8','extended_fp32','extended_int8']
titles=['Original FP32','Improved INT8','Extended FP32 V1/V2','Extended INT8 V1/V2']
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,row))+' |' for row in rows])
def cell(v):return f"{v['mean']:.6f} / {v['max']:.6f} / {v['above03']}"
lines=['# AcousticLab: Original / Improved / Extended YAMNet — числова регресія',
'Дата: 12 грудня 2026 року. Чотири моделі, чотири фрагменти по 30 с, 240 PCM-вікон, 125 040 пар «вікно × початкова категорія» на модель.',
'**Висновок.** На цих записах значні відхилення початкових категорій виникають уже в Improved INT8. Extended INT8 додатково змінює функцію відносно Improved, причому зміни не мають єдиного напряму: деякі score знижуються, інші зростають. Extended FP32 V1/V2 зберігає початкові 521 вихід із похибкою порядку 10⁻⁵ у штатному pipeline та 10⁻⁶ на однакових mel-входах. Це діагноз числового відтворення на чотирьох фрагментах; точну зміну accuracy/recall без перевіреної часової розмітки не встановлено.',
'## Моделі та ідентичність V1/V2',
'Поточний `models/registry.json` позначає Extended як **V1/V2** з одними FP32 та INT8 файлами. Окремих ваг V2 для порівняння з V1 у реєстрі немає. Тому це чотири моделі, а не шість. V3 та відхилені кандидати не використовувалися.',
table(['Модель','Виходи','SHA256'],[[t,521 if i<2 else 522,M[k]['sha256']] for i,(k,t) in enumerate(zip(keys,titles))]),
'Повні шляхи та runtime metadata: [models.json](models.json). Для Original використано наявний `yamnet-reference.h5` через штатний адаптер; його mel-core створюється в пам’яті та отримує ваги з перевіркою array equality. Нових модельних файлів не експортовано.',
'## Дані та фактичний аудіовміст',
table(['Умовна мітка','Джерело та інтервал','PCM','Вікна'],[[n,f"[{e['title']}]({e['url']}&t={e['source_start']}s), {e['source_start']}–{e['source_end']:.3f} с",f"{e['rate']} Hz × {e['channels']} канали",e['windows']] for n,e in D.items()]),
'Speech, Diesel та Nature взято з точних попередніх `decoded.wav`, без повторного мережевого кодування. Для нового посилання отримано фрагмент 36–66 с, формати YouTube 396+251; FFmpeg лише декодував аудіо в float32 WAV зі збереженням частоти та каналів. Точні SHA256 PCM, WAV і кожного вікна: [results.json](results.json). Метадані нового джерела: [source.info.json](motorcycle/source.info.json). Назва джерела **BEST SOUND YZ125 Pro Circuit Exhaust** підтримує намір користувацької мітки, проте не підтверджує фактичний звук.',
'**Мітку Motorcycle / Enduro акустично не підтверджено.** Video Understanding підтвердив аудіодоріжку, але запит кадрів повернув «The video could not be read or decoded». Незалежне прослуховування в цій сесії недоступне; веб-перегляд YouTube також не відкрив сторінку. Назва, наявність доріжки, спектр і score не є незалежною акустичною анотацією. У попередньому `content-verification.json` для трьох старих джерел також немає підтвердженого прослуховування. Тому всі чотири назви тут є умовними мітками джерел, а не ground truth. [Стан перевірки](content-verification.json).',
'## Протокол без зміни preprocessing',
'Усі чотири штатні адаптери отримали ті самі незмінні PCM-вікна з `WindowBuffer`: 0,975 с, hop 0,5 с; `finish()` додає кінцеве коротке вікно. На кожному 30-секундному фрагменті є 59 повних вікон і останнє 29,5–30,0 с. Воно доповнюється нулями штатним frontend. Час графіків — абсолютний час кінця вікна у джерелі. Вікна перекриваються; 240 вікон не є 240 незалежними записами.',
'Mono, resample16k, STFT, mel, padding та усереднення sigmoid за патчами виконані наявним кодом без редагування. Original FP32 застосовує офіційний TensorFlow frontend; Improved та обидва Extended — наявний NumPy frontend `src.models.yamnet.patches`. Для трьох останніх точна рівність mel перевірена на кожному вікні. Для Original додатково зроблено **контроль mel-core**: його `infer()` отримав ті самі готові mel-патчі. Це допоміжний діагностичний прогін, а не зміна штатного preprocessing чи нова модель.',
'Порівнюються незалежні sigmoid-score без softmax, нормалізації між класами, зміни порогів або вибору нового порога. INT8 виходи деквантуються за scale/zero point наявного тензора. Карти 521 категорії звірені за MID, назвою та порядком; custom:drone виключений із метрик старих класів.',
table(['Запис','max |Δ mel TF–NumPy|','max |Δ score Original–Extended FP32|','max |Δ score за спільного mel|'],[[n,f"{e['frontend_max_abs']:.8g}",f"{e['comparisons']['original_fp32__extended_fp32']['max_abs']:.8g}",f"{e['comparisons']['shared_original__extended_fp32']['max_abs']:.8g}"] for n,e in D.items()]),
'В обох FP32 порівняннях top-1 серед 521 класу збігається в усіх 240 вікнах, змін рішень за спільного 0,3 — 0. Виміряний frontend/FP32 runtime drift на цьому корпусі значно менший за INT8 drift.',
'## Числові відхилення всіх 521 категорії',
'MAE/RMSE обчислено за всіма вікнами та 521 виходом кожного запису. Малий MAE може приховувати великий локальний дрейф активного класу через численні майже нульові score. Top-1 agreement — узгодженість моделей, не accuracy. Δ-рішення — число пар «вікно × клас», де різниться `score ≥ 0,3`; це спільний діагностичний поріг, який не записувався в налаштування.',
table(['Запис','Порівняння','MAE','RMSE','max |Δ|','Top-1 agreement','Δ-рішення 0,3'],[[n,{'original_fp32__improved_int8':'Original → Improved INT8','original_fp32__extended_int8':'Original → Extended INT8','improved_int8__extended_int8':'Improved → Extended INT8','extended_fp32__extended_int8':'Extended FP32 → INT8'}[pair],f"{v['mae']:.6f}",f"{v['rmse']:.6f}",f"{v['max_abs']:.6f}",f"{100*v['top1_agreement']:.2f}%",v['changed_at_common_03']] for n,e in D.items() for pair,v in e['comparisons'].items() if pair in ['original_fp32__improved_int8','original_fp32__extended_int8','improved_int8__extended_int8','extended_fp32__extended_int8']]),
'Всі підписані середні Δ, P95, локалізації максимумів та значення обох моделей збережено в [results.json](results.json). Окремі per-class CSV містять середні, підписаний Δ, MAE, max |Δ| і кількість перевищень 0,3 для **кожної** з 521 категорії та п’яти пар моделей.']
relevant={'speech':['Speech','Engine','Vehicle','Music'], 'diesel':['Engine','Idling','Vehicle','Motorcycle','Speech'],
 'nature':['Bird','Bird vocalization, bird call, bird song','Water','Stream','Waterfall','Speech'],
 'motorcycle':['Motorcycle','Engine','Vehicle','Speech','Accelerating, revving, vroom','Car']}
for n,e in D.items():
    lines += [f'## {n}: початкові категорії',
    'У клітинці: **середній score / максимальний score / кількість вікон ≥0,3 з 60**.',
    table(['Категорія']+titles,[[c]+[cell(e['models'][k]['classes'][c]) for k in keys] for c in relevant[n]]),
    'Перші п’ять початкових категорій за середнім score:',
    table(['Модель','Top-5'],[[t,'; '.join(f"{c['name']} {c['mean']:.4f}" for c in e['models'][k]['top8'][:5])] for k,t in zip(keys,titles)]),
    f'![Score у часі: {n}]({n}-scores.png)',
    f'[Всі score CSV]({n}-scores.csv) · [масиви NPZ]({n}-scores.npz) · [всі per-class відхилення]({n}-per-class.csv)']
lines += ['## Де саме виникає регресія',
'**Diesel.** Engine: 0,469626 → 0,138997 уже в Improved INT8 (−70,40% середнього score), потім 0,137826 в Extended INT8. Idling: 0,386200 → 0,095247 → 0,098177. За спільного порога 0,3 це великі втрати перевищень очікуваного сімейства класів. Окремої категорії Diesel engine у вихідній карті немає. Vehicle не повторює того самого падіння: 0,438384 → 0,466211 → 0,431185. Отже, зміна не є простим загальним масштабуванням усіх score.',
'**Speech.** Середній Speech: 0,733436 → 0,674479 → 0,647331. У вікні 10,000–10,975 с Original=0,956981, Improved=0,074219, Extended INT8=0,335938. Великий локальний провал уже присутній до Extended, а Extended тут частково підвищує score. Середній score і кількість перевищень порога можуть змінюватися по-різному.',
'**Motorcycle, умовна мітка.** Motorcycle mean: 0,082961 → 0,078906 → 0,099284; max: 0,391274 → 0,246094 → 0,363281; перевищення 0,3: 4 → 0 → 1. Extended INT8 не зменшує середній Motorcycle відносно Original, але має менше високих піків. Engine mean падає 0,160720 → 0,076107 → 0,096094. Це підтверджена зміна score, проте без прослуховування її не можна переводити у recall Motorcycle чи визнати всі інші класи хибними.',
'Найбільше Original–Improved відхилення нового фрагмента — Chainsaw, 52,000–52,975 с: 0,851724 проти 0,023438. Для Original–Extended INT8 максимум — Whir, 37,000–37,975 с: 0,000011975 проти 0,898438. Додаткова різниця Improved–Extended INT8 сягає 0,671875 у Dental drill, dentist\'s drill, 52,500–53,475 с: 0,0078125 → 0,6796875. Навіть Original може мати неоднозначні великі score на цьому джерелі; він є числовим еталоном, а не ground truth.',
'**Nature.** Bird mean: 0,222539 → 0,157747 → 0,177930; Water: 0,139917 → 0,086263 → 0,100000. Extended INT8 частково повертає score відносно Improved. Це ще один приклад відсутності монотонного погіршення всіх класів.',
'Таким чином, твердження «регресія з’явилася лише після додавання Extended» спростовується цими вимірюваннями. Водночас Extended INT8 не є просто Improved INT8 із додатковою колонкою: старі виходи змінені. Наявний код `research/yamnet_extended/scripts/run_experiment.py:export` описує окрему equalization/calibration/PTQ 522-вихідної моделі з Original FP32. Це не побайтове розширення закріпленого Improved INT8. Код лише прочитано; conversion не запускався. Точні внески calibration, equalization, обмеження logits та окремих integer kernel тут не розділено, тому приписувати весь дрейф одному з цих механізмів було б припущенням.',
'## Вплив наявних порогів',
'Збережені налаштування: sample rate 48000 Hz, window/hop 0,975/0,5 с, live_calibration=true, manual YAMNet=0,085, generic evaluation threshold=0,3. Штатний `LiveThresholdPolicy` обчислено окремо для **кожного** вікна та моделі, включно з коротким кінцевим вікном.',
'Original FP32 має поріг 0,049 лише для 103 класів профілю за відповідності частоти, повної тривалості, hop і SHA256; решта мають manual=0,085. Improved INT8 має профіль 0,085 для цих 103 класів; поточний manual теж 0,085. Extended має 0,3 для всіх старих класів, а Drone окремо 0,781 FP32 / 0,768 INT8. Drone-пороги не застосовувалися до 521 категорії. Коротке кінцеве вікно не відповідає live-протоколу й повертає Original до manual. Motorcycle не входить до підтриманих профілем класів: Original/Improved тут мають 0,085, Extended — 0,3.',
table(['Запис / клас']+titles,[[f'{n} / {c}']+[f"{e['models'][k]['classes'][c]['above_policy']}/60" for k in keys] for n,e in D.items() for c in relevant[n][:3]]),
'Таблиця вище використовує фактичну наявну політику, тому не ізолює вплив ваг. Наприклад, Motorcycle у штатних рішеннях Original=20/60, Improved=23/60, Extended FP32=4/60, Extended INT8=1/60. Original та Extended FP32 мають практично тотожні score, а різницю 20 проти 4 тут пояснює поріг. За однакового 0,3 обидва дають 4/60. Для Engine на новому фрагменті штатні числа 44/60, 27/60, 8/60, 0/60 поєднують вплив порогів та INT8 дрейфу. Це не FN без акустичної розмітки.',
'На графіках пунктир 0,3 є спільною діагностичною опорною лінією, а не твердженням про активний live-поріг усіх моделей. Масиви фактичних порогів кожного вікна збережені в NPZ.',
'## Підтверджено та не встановлено',
table(['Статус','Результат'],[
['Підтверджено','Чотири моделі виконали новий інференс на ідентичних PCM-вікнах; карти спільних 521 категорії збігаються.'],
['Підтверджено','Extended FP32 зберігає початкову функцію з малим числовим drift; суттєві INT8 відхилення вже присутні в Improved.'],
['Підтверджено','Extended INT8 додатково змінює старі score; напрям зміни залежить від класу й часу.'],
['Підтверджено','Вищий робочий поріг Extended може зменшувати видимі детекції навіть за практично тотожних FP32 score.'],
['Припущення','За наявності безперервного двигуна падіння Engine/Idling означало б додаткові пропуски INT8. Умову не підтверджено часовою акустичною розміткою.'],
['Не встановлено','Фактична Motorcycle/Enduro аудіомітка, присутність сторонніх звуків, точний FN/FP, accuracy, recall чи статистична значущість на незалежному корпусі.'],
['Не встановлено','Окремий причинний внесок квантування, калібрувального домену, equalization та інших відмінностей історичного експорту.']]),
'Ці чотири вибрані діагностичні джерела не утворюють репрезентативного тесту побутових і транспортних звуків загалом. Попередні три вже переглядалися, а новий запис обрано користувачем; це не незалежний final test. Неперетин із первинним навчанням Google/AudioSet не доведено. Перекривні вікна й неперевірені мітки не дозволяють подавати частки перевищень як accuracy, обчислювати alarms/hour або довірчі інтервали узагальнення.',
'## Відтворюваність і цілісність',
'Команда з кореня проєкту: `.\\.venv\\Scripts\\python.exe -B reports/original-extended-comparison-20261212/compare.py`; потім аналогічно `write_report.py`. Скрипт порівняння читає локальні WAV та перезаписує лише власні діагностичні результати. Завантаження нового джерела й декодування були окремими кроками. [Код](compare.py), [середовище](environment.json), [лог](run.log), [налаштування](settings.json).',
'Повторно отримані Extended score трьох старих фрагментів побітово збіглися з попереднім `all522.npz` (max |Δ|=0 для обох precision). Це перевірка відтворюваності, а не використання кешу замість нового інференсу.',
f"До і після інференсу SHA256 **{json.loads((P/'integrity-after.json').read_text())['files']}** наявних файлів моделей, карт, manifests, профілів, src та vendored YAMNet не змінилися: [до](integrity-before.json), [після](integrity-after.json). Навчання, квантування, export, зміни ваг, архітектури, порогів та preprocessing не виконувалися. Нових модельних артефактів немає; створено лише дослідницький код, звіт, графіки, score-масиви та копію нового тестового медіа. Виробничий код не редагувався; перевірка — прямий інференс, assertions, контроль hashes і повторне зіставлення з попередніми score."]
(P/'REPORT.uk.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
print('Report written',len(lines),'blocks')
