"""Render the Ukrainian report from the frozen diagnostic measurements."""
import json,csv,hashlib
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
def read(n):return json.loads((OUT/n).read_text(encoding='utf-8'))
def table(headers,rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def main():
    full=read('full-test-analysis.json');s=read('experiment-summary.json');sup=read('supplement.json');sens=read('frontend-sensitivity.json')
    target=[next(r for r in full['classes'] if r['index']==c) for c in [0,132,282,106,107,508]]
    layers=list(csv.DictReader((OUT/'layer-errors.csv').open(encoding='utf-8')))
    controls=[('Повний Improved INT8','int8'),('Лише округлений mel → оригінальний FP32','input_quantization_only'),
        ('Округлені ваги й bias → FP32 арифметика','weight_bias_shadow'),('Вирівняний FP32 без квантування','equalized_fp32'),
        ('FP32 head на INT8 embedding','float_head_on_int8_embedding'),('Raw INT8 до обмеження logits','raw_int8')]
    controltable=table(['Контроль на тих самих 154 mel','MAE усіх score','Top-5 union MAE','Max |Δscore|','Top-1 збіг'],
        [(name,f"{s[k]['mae']:.8f}",f"{s[k]['top5_union_mae']:.6f}",f"{s[k]['max']:.6f}",f"{s[k]['top1_agreement']*100:.2f}%") for name,k in controls])
    classtable=table(['Клас / index','MAE','P95 |Δ|','Max |Δ|','Позитивних вікон у розмітці','У 103 класах'],
        [(f"{r['name']} / {r['index']}",f"{r['mae']:.6f}",f"{r['p95']:.6f}",f"{r['max']:.6f}",r['truth_support'],'так' if r['in_103_scope'] else 'ні') for r in target])
    examples=table(['Клас','Video ID','Інтервал, s','FP32','INT8'],[(r['name'],r['worst_distinct_videos'][0]['video_id'],
        f"{r['worst_distinct_videos'][0]['start']:.3f}–{r['worst_distinct_videos'][0]['end']:.3f}",
        f"{r['worst_distinct_videos'][0]['fp32']:.8f}",f"{r['worst_distinct_videos'][0]['int8']:.8f}") for r in target])
    layertable=table(['Шар, індекс від 0','Середня relative L2','Середня частка FP32 > INT8 upper range'],
        [(k,f"{np.mean([float(r['relative_l2']) for r in layers if int(r['layer'])==k]):.4f}",
            f"{np.mean([float(r['float_above_range_fraction']) for r in layers if int(r['layer'])==k]):.8f}") for k in [0,10,20,21,22,23,24,25,26]])
    thresholdtable=table(['Незмінний контрольний поріг','FP32 micro-F1','Improved INT8 micro-F1'],
        [(t,f"{r['FP32']['f1']*100:.4f}%",f"{r['INT8']['f1']*100:.4f}%") for t,r in sup['threshold_metrics'].items()])
    b=sens['backend']; checked=len(read('integrity-before.json'))
    text=f'''# Діагностика деградації базового YAMNet INT8

Дата: 12 грудня 2026. Об’єкт: **Original Google YAMNet FP32 та поточний Improved YAMNet INT8, усі 521 оригінальні виходи**. Extended-моделі не запускалися й не редагувалися. Навчання, нової конвертації та створення кандидатів не було.

## Висновок

Суттєва числова деградація підтверджена **на ідентичних mel-входах**. Найбільший внесок серед перевірених контрольних шляхів пов’язаний із проміжним integer-шляхом backbone: квантуванням активацій, повторним requantization і їхньою взаємодією з округленими вагами. Похибка зростає в останніх блоках. Повернення FP32 classifier head після INT8 backbone її не усуває. Це експериментальна локалізація; внески окремих шарів та механізмів не розкладено на незалежні адитивні компоненти.

Алгебраїчне вирівнювання у FP32 зберігає функцію. Лише квантування входу або лише округлення ваг/bias дають значно меншу середню похибку, ніж повний INT8. Обмеження logits покращує збережений raw PTQ, але не відновлює втрачений embedding. Відмінності integer kernels на цій вибірці малі порівняно з деградацією.

Preprocessing має **два різні ефекти**: власна різниця FP32 frontend мала, проте INT8 може різко посилювати її через межі округлення. Виявлено зміну одного елемента mel-input на один INT8 крок, яка змінює score на 0.449219. Отже назвати preprocessing практично неважливим для поточного INT8 було б неправильно. При цьому однакові офіційні mel не усувають основну деградацію.

## 1. Ідентифікація та походження поточного артефакту

- FP32: `models/yamnet-reference.h5`, SHA-256 `13c3308955bbfaef262f175ac9c40e47b134573a93984f009220dd7cc12a1744`.
- Improved: `models/yamnet-live-improved-int8/yamnet-google-verified-int8.tflite`, SHA-256 `96c61c5f144e449728843b89141e318e2749c6b96addf4621704abb9f38c38f4`; 4 044 176 байтів; рецепт `activation_bounded`, conversion version 4.
- Це саме артефакт, зафіксований у `src/models/yamnet_improved.py`, `frozen-candidate.json` та release manifest. Старий root INT8 має інше походження; його PTQ v2/v3 не слід ототожнювати з Improved.
- Перевірено відповідність хешів FP32-джерела, release, calibration manifest, calibration mel, builder, finalizer і кешованих FP32/INT8 score їхнім попереднім manifest-файлам. Усі 8 перевірок пройдено; деталі — [supplement.json](supplement.json).

У каталозі немає `.git`: `git status` і `git log` повертають «not a git repository». Тому історію комітів та авторство змін перевірити неможливо. Ланцюг відновлено з поточного коду, збережених сирого й фінального графів, логів та хешів. Це сильна узгодженість артефактів, але не повне повторення конвертації біт у біт.

### Фактичний рецепт

1. [prepare_live_int8_calibration.py](../../scripts/prepare_live_int8_calibration.py) бере AudioSet Strong, revision `e73e1318430f2ce3fce12cfd26229b0be203642e`, shard `train-00001-of-00216.parquet`. Збережено 369 відео, по 5 рівномірно вибраних вікон: **1845 реальних mel-патчів**. Production-контекст 0.975 s, hop 0.5 s, capture 48 kHz; далі mono/resample до 16 kHz і mel 96×64. Мітки не використовуються для calibration.
2. [build_live_ptq_candidates.py](../../scripts/build_live_ptq_candidates.py) додає **один патч фізичної цифрової тиші**: разом 1846. Нульова хвиля після log mel дає близько −6.907755, а не нульову mel-матрицю.
3. З тих самих Google ваг формується FP32 mel-head. Спостерігач проходить 200 рівномірно вибраних із 1846 входів і збирає поканальні абсолютні максимуми після 27 ReLU. Відновлено цей самий observer у пам’яті.
4. [yamnet_equalization.py](../../scripts/yamnet_equalization.py) алгебраїчно згортає BatchNorm у ваги й bias. За `scale=False` у BatchNorm: `W_fold = W / sqrt(var + eps)`, `b_fold = beta − mean / sqrt(var + eps)`.
5. Позитивне міжшарове масштабування: `s = clip(sqrt(next_weight_max / activation_max), 0.1, 10)`. Попередній канал ваг і bias множиться на `s`, відповідні входи наступного шару діляться на `s`. Для вибраного activation-рецепта — один прохід. Це власний activation-aware варіант CLE. Окремий weight-only `cle_bounded` із 10 проходами — **інший, невибраний рецепт**.
6. FP32-еквівалентність перевірялася перед PTQ на 12 входах; manifest записав max error 1.93715×10⁻⁶. Нова перевірка на 154 діагностичних входах дала max 2.47359×10⁻⁶.
7. `TFLiteConverter`, `Optimize.DEFAULT`, representative dataset з усіх 1846 патчів, `TFLITE_BUILTINS_INT8`, INT8 input та output. Градієнтного навчання, QAT або навченої bias correction у вибраному шляху немає. Bias змінюється алгебраїчно через BN/CLE та округлюється конвертером. Окремі старі bias/caps експерименти не входять до цього рецепта.
8. Після конвертації [stabilize_logistic_input](../../scripts/prepare_yamnet.py) змінює quantization metadata FC-output перед sigmoid: scale **2.86294055 → 0.0625**, zero point **101 → 0**; діапазон **[−8; 7.9375]**. Це фактична зміна integer-функції, з requantization/clipping у FC; окремого float clamp у графі немає.
9. Порівняння збереженого `reports/yamnet-int8-improved/activation_bounded.tflite` з release показало однакові константні буфери й одну зміну scale/zero point — tensor 88 перед LOGISTIC. Ваги/bias після цього кроку не перераховуються.
10. Рецепт обрали за micro-F1 на валідації: 369 відео / 6875 вікон, 103 класи; tie-break — Top-5 union MAE. Обраний поріг 0.085 зафіксували перед тестом. Фінальний тест уже використовувався в попередніх дослідженнях і не є новим сліпим набором.

Нульовий перетин calibration з validation/test за video ID і точними audio SHA-256 повторно підтверджено. Це не доводить незалежність джерел за автором, сценою або акустично близькими записами. Семантичну репрезентативність 369 нерозмічених calibration-відео для кожного з 521 класу не встановлено.

### Quantization та граф

`q = clip(round(x / scale + zero_point), −128, 127)`, `x_hat = (q − zero_point) × scale`.

- Input: [1,96,64], INT8, scale **0.0484663211**, zero point **15**, представний діапазон **[−6.930684; 5.428228]**.
- Output: [1,521], INT8, scale **1/256**, zero point **−128**. Оцінки незалежних sigmoid, не softmax; сума не повинна дорівнювати 1. Найбільший представний score — 255/256.
- 14 CONV_2D, 13 DEPTHWISE_CONV_2D, MEAN, FULLY_CONNECTED, LOGISTIC, RESHAPE: **31 оператор**. Float-тензорів і DELEGATE немає. Frontend виконується окремо у float.
- Ваги convolutions/depthwise — symmetric INT8 з zero point 0, **per-output-channel** scales. Фінальний Dense — **один per-tensor weight scale** на всі 521 виходи. Per-class conv-head існував як інший кандидат, але до release не входить.
- Активації — **per-tensor INT8**; усі канали конкретного тензора ділять одну сітку. Bias — INT32, zero point 0 за стандартним integer-представленням; перевірено `bias_scale = input_scale × weight_scale` для всіх 28 обчислювальних шарів, relative error **0**. Ознак неправильного множника bias не виявлено.
- У FP32 є явні BN/ReLU та Dense; у release BN згорнуто, ReLU fused з convolutions, додано integer requantization. Positive scaling переносить координати каналів і не дає права порівнювати original FP32 activations з INT8 без відповідного вирівняного FP32-контролю.

Параметри 28 шарів наведено в [graph-audit.json](graph-audit.json). Відновлені вирівняні FP32 константи узгоджуються з dequantized release: максимальна похибка ваг не перевищує половини найбільшого weight step шару з числовим запасом ~2×10⁻⁶ step; bias — половини найбільшого bias step. Це перевірка узгодженості з рецептом, а не доказ бітової відтворюваності конвертера.

## 2. Корпуси та дизайн діагностики

**Повторний аналіз попереднього тесту:** 361 AudioSet-відео, 6768 вікон, усі 521 score. Використано збережені матриці з перевіреними хешами. У попередньому тесті frontend кожної моделі був її штатним; тому ці 6768 рядків самі по собі не є чистим same-mel експериментом.

**Новий same-mel експеримент:** 154 вікна по 0.975 s із 41 файла:

- 140 вікон із 28 наявних ESC-50 fold-4 записів: вода, дощ, птахи, побутові прилади, двері, годинники, клавіатура, тварини, людські немовні звуки тощо. Категорії обрані за побутовим/природним змістом, по 5 фіксованих початків 0/1/2/3/4 s. Цей subset не відбирався за величиною похибки.
- 14 унікальних вікон із 13 AudioSet-відео: по три найбільші відхилення на різних відео для шести цільових класів, із видаленням дублікатів. Це **свідомо відібрані контрприклади**, а не незміщена оцінка частоти збоїв.

FP32 та INT8 отримували одну й ту саму float32 mel-матрицю; обов’язкове округлення INT8 input є частиною досліджуваного квантування. Потім обидві моделі повторно перевірено на однакових **офіційних Google mel**. Preprocessing-код не змінювали. Записані mel, всі 521 score і походження кожного вікна збережено в [identical-mel.npy](identical-mel.npy), [scores.npz](scores.npz), [inputs.json](inputs.json).

Для 14 AudioSet-контрприкладів новий INT8 відтворив кеш **точно**; max різниця нового FP32 з кешем — 7.10×10⁻⁵. Це підтверджує відтворюваність цих прикладів; повний повторний inference всіх 6768 вікон не виконувався.

На 140 побутових ESC-50 вікнах окремо: Top-1 збіг **52.86%**, Top-5 union MAE **0.133605**, max error **0.875939**. На 14 навмисно відібраних AudioSet-контрприкладах: 42.86%, 0.305453, 0.847560. Не слід переносити сукупний показник 154 вікон на генеральну частоту побутових подій.

## 3. Підтверджені відмінності для цільових класів

На попередніх 6768 вікнах:

{classtable}

Це абсолютні відмінності raw score, до порогів. Підтримка означає позитивні часові мітки, не число незалежних файлів. Нуль support для Environmental noise не доводить відсутності цього звуку в записах: розмітка не є повною перевіркою цього класу.

Найбільші локальні розбіжності кожного цільового класу, повторені в новому same-mel експерименті:

{examples}

Векторні значення наведено за попереднім кешем; повторний FP32 відрізняється не більш ніж на вказаний вище допуск, INT8 збігається. FP32 використано як числовий reference, а не як безпомилкову акустичну істину. Bird та Bird vocalization залишено окремими виходами; їхню підтримку не об’єднували.

## 4. Локалізація причин контрольними обчисленнями

Усі рядки нижче використовують ті самі 154 вікна та 521 виходи. Weight/bias shadow — FP32-обчислення на **dequantized константах release**; це тимчасовий об’єкт у RAM, без export, навчання чи нового артефакту. Input-only контроль подає dequantized INT8 mel у незмінний original FP32.

{controltable}

Підтверджено:

1. **CLE/BN самі по собі не пояснюють деградації:** вирівняний FP32 практично еквівалентний original. Це перевірено ширше за 12 початкових calibration checks, але не доведено для всіх можливих входів.
2. **Вхідне округлення дає похибку**, проте не відтворює великої середньої деградації повного INT8. Input clipping на 154 входах: **0** елементів поза діапазоном; max mel rounding error 0.02423334. У calibration mel частка поза release input range — 1.76434×10⁻⁷; її недостатньо для пояснення всіх збоїв через масове input saturation.
3. **Округлені ваги й bias теж погіршують score**, але їхній FP32 shadow значно ближчий до original: all-score MAE 0.000408 проти 0.003866 повного INT8. Їхній внесок не нульовий: локальний max 0.248828. Вплив ваг та bias окремо не розділено.
4. **Проміжний integer-шлях backbone має головний залишковий ефект.** При подачі фактичного dequantized INT8 embedding на оригінальний вирівняний FP32 Dense/sigmoid max error залишається 0.872954. Отже проблема вже присутня до фінального classifier.
5. **Фінальний integer head — менший внесок на цій вибірці.** Для однакових INT8 embedding і dequantized Dense constants різниця float sigmoid проти release head: MAE 0.00027464, max 0.007914. Через близькі класи Top-1 може змінюватися й від малої score-похибки. Це не доводить, що per-tensor Dense weights нешкідливі на будь-яких записах.
6. **Вихідний крок 1/256 не пояснює похибок 0.7–0.9.** Ідеальне саме округлення sigmoid до такої сітки має масштаб близько половини кроку, за винятком краю представного діапазону. Реальний integer head додає також logit rounding; його сукупний контроль наведено вище.

Контролі змінюють різні залежні частини нелінійної мережі; їхні MAE **не можна додавати або віднімати як незалежні внески**. Не встановлено єдиного «винного» convolution або відсоткового розподілу причин.

### Пошарова похибка

Порівнювали release activations з FP32 activations **у тих самих equalized координатах**, після кожного convolution/ReLU. `relative L2 = ||INT8_dequant − FP32||₂ / ||FP32||₂`; нижче середнє по 154 патчах. Це поширена похибка від усіх попередніх шарів, не ізольована похибка одного оператора.

{layertable}

Похибка зростає від близько 2.18% на першому convolution до 69.10% на останньому. Особливо різке зростання видно після шару 20. Наприклад output step шару 22 дорівнює 0.0670876, тоді як на ранніх шарах — переважно 0.01–0.02. Це узгоджується з втратою роздільності й накопиченням округлень у per-tensor activation path; сам по собі більший scale між різними шарами не є доказом неправильності.

Вихід за верхню межу INT8 для FP32 activation рідкісний: у шарах 21–25 на цій вибірці **не спостерігався**, хоча propagated error там різко зростає. Тому твердження «все пояснюється масовим clipping пізніх активацій» даними не підтверджено. Рідкісні outliers або округлення слабких каналів можуть мати великий downstream-вплив; для їхнього точного розділення потрібні інші контрольні експерименти. Частка tensor endpoint сама по собі не дорівнює частці saturation. Повні пошарові рядки — [layer-errors.csv](layer-errors.csv).

### Preprocessing: мала FP32-похибка, велика INT8-чутливість

На 154 вікнах production NumPy mel проти офіційного frontend: max |Δmel| **0.00105095**; вплив на FP32 score — MAE 3.30×10⁻⁸, max **0.00007093**, Top-1 незмінний.

На INT8 зміна frontend дає max **0.44921875**, Top-1 збігається лише на 94.16% цих самих вікон. Водночас при **однакових офіційних mel для обох моделей** max FP32−INT8 становить **0.875939**, Top-5 union MAE **0.149235**. Отже preprocessing може запускати локальні стрибки, але його уніфікація не усуває базової числової проблеми.

Конкретний приклад: `4-151242-A-37.wav`, clock_alarm, 0–0.975 s. Різниця mel не перевищує **5.93662×10⁻⁵**, але після input quantization змінюється **1 із 6144 елементів, лише на 1 integer step**. У класі **{b['class_name']}** score змінюється **{b['builtin_numpy']:.8f} → {b['builtin_official']:.8f}**. BUILTIN_REF відтворює ефект: **{b['reference_numpy']:.8f} → {b['reference_official']:.8f}**. Це пряме свідчення чутливості поточного integer-графа до меж округлення; [frontend-sensitivity.json](frontend-sensitivity.json) містить пошарове поширення зміни.

Це не було штучною зміною preprocessing: обидві реалізації вже існують у проєкті. Тест не визначає, яка саме частина цієї чутливості неминуча для архітектури, а яка зумовлена calibration/діапазонами.

### Raw PTQ, bounded logits та kernels

Raw PTQ має logit step 2.86294; близько нуля це надто груба сітка для sigmoid. Зміна на 0.0625 зменшує Top-5 union MAE **0.164972 → 0.149716**, max error **0.945312 → 0.875939** на same-mel subset. Між raw та bounded score різняться аж на **0.308594**, за однакових констант. Таким чином постобробка logit range має реальний числовий ефект і в цьому контролі корисна; вона не забезпечує FP32-еквівалентності. Нові діапазони не підбиралися.

BUILTIN_REF проти production builtin integer kernels на 154 патчах: max **0.0078125**, MAE **2.14×10⁻⁶**, Top-1 збіг 100%. Це значно менше за FP32−INT8 error на цій вибірці; відмінності backend не є головним поясненням знайденої деградації. ESP32/ESP-NN не перевірялися.

## 5. Пороги та чому попередні метрики приховували локальні проблеми

Пороги не входять до розрахунку raw score і не можуть породити наведену різницю score. `LiveThresholdPolicy` порівнює їх із порогами після inference; валідований профіль діє лише для відповідного model hash, capture/window/hop і MID scope. В іншому разі застосовується ручне налаштування. Пороги не змінювалися.

Попередні F1 **44.0438% FP32 при 0.049** та **40.8434% INT8 при 0.085** — показники різних operating points на 103 класах. Вони оцінюють порогову якість, а не числову еквівалентність. Для розділення впливів повторено прямий підрахунок із вже наявними контрольними значеннями порогів; нового пошуку не було:

{thresholdtable}

Ці значення — діагностика зафіксованого тесту, **не рекомендація обирати новий поріг** за тестовим F1. На 6768×103 рішеннях: різні штатні пороги дають 8796 розбіжностей FP32/INT8; однаковий 0.049 — 12058. Зміна лише контрольного порога INT8 0.049→0.085 змінює 7418 рішень. Ці множини перетинаються, їх не слід додавати як незалежні ефекти.

Причини недостатності попереднього узагальнення:

- **Розріджені виходи.** Загальна MAE на 6768×521 — лише **0.00274285**, P95 — **0.00780980**, але Top-5 union MAE — **0.100793**, max — **0.994218** (Clapping). Більшість низьких score розбавляє середню похибку значущих класів.
- **Micro-F1 агрегує події**, зокрема часті Speech/Music; не обмежує max помилку для окремої сцени або класу. Підтримка класів різна. Macro-F1 і mAP корисні, але також не гарантують близькості raw score.
- **mAP оцінює ранжування**, а не абсолютну величину score; монотонні зміни score можуть мало впливати на AP та сильно змінювати порогові рішення. Числову похибку потрібно оцінювати окремо.
- **Top-1 agreement 69.80%** уже означає близько 30.20% незбігів; зростання проти старого INT8 не є еквівалентністю FP32. Top-5 union MAE 0.10080 теж уже сигналізувала значний залишковий розрив.
- **103 класи замість 521.** Environmental noise виключений і не має позитивної підтримки; його локальна max похибка 0.416663 не відображається в головному F1. Наявність 521 output не означає 521-класну валідацію якості.
- **Покращення щодо старого INT8** та bootstrap CI для F1 підтверджують саме це порівняння; не встановлюють межу похибки щодо FP32. Cluster-bootstrap по відео враховує корельовані вікна, але не компенсує неповний class/scene coverage.
- **Протокол вузький:** 0.975 s / hop 0.5 s, присутність події будь-де у вікні. Не перевірено всі тривалості, гучності, мікрофони, SNR та реальні домашні умови. ESC-50 компактний і не дає повного AudioSet ground truth; попередній тест відомий із минулих робіт.
- **Software tests перевіряють контракт**: shape, hash, integer graph, cutoff, підрахунок метрик. Вони не доводять малу числову похибку кожного класу. Попередня документація вже застерігала про залишковий розрив; проблема в інтерпретації загального покращення як достатньої локальної точності.

## 6. Встановлене та неперевірене

**Експериментально встановлено:** походження release узгоджується з activation-aware equalization + real-audio PTQ + bounded logits; float function збережено до PTQ; large same-mel error існує; він уже присутній в embedding; weights/input-only controls значно ближчі до FP32; пізній propagated activation error зростає без масового виходу FP32 за range; один input quantization step може дати великий score jump; bounded logits допомагає raw-графу; builtin/reference kernel differences не пояснюють головного ефекту; пороги впливають на рішення, але не raw score.

**Гіпотези, що залишаються неперевіреними:**

1. Які конкретні calibration outliers або недостатньо представлені акустичні режими визначили невдалі проміжні scales. Нового calibration або scale-search не проводили; класова достатність 369 відео невідома.
2. Точний причинний внесок кожного convolution/depthwise, integer MEAN, округлення weak channels та ваг, а також їхніх взаємодій. Поточні пошарові помилки — propagated; немає teacher-forced ізоляції кожного оператора.
3. Чи інший CLE-прохід/порядок/observer, percentile calibration, per-channel activations або інша classifier representation усунули б проблему. Збережені старі кандидати показують різну якість, але не є контрольованою ізоляцією всіх факторів; нових не створювали.
4. Наскільки деградація повторюється на широкому незалежному домашньому корпусі та всіх 521 класах; зокрема якість Environmental noise за позитивною ground truth тут не оцінюється.
5. Реальна числова поведінка на ESP32-S3/TFLM/ESP-NN та інших версіях runtime. Host-результати не є вимірюванням на платі.

## 7. Межі поточного підходу

PTQ без retraining зберігає 521-класну структуру й істотно стискає модель, але не забезпечує стабільної числової відповідності original. Per-channel weights і activation-aware equalization не усувають втрати per-tensor activation resolution у глибокому MobileNet-шляху. Валідація на 12 FP32-входах підтверджує лише передквантувальне перетворення; F1 на 103 класах підтверджує лише заданий operating point у заданому корпусі.

Для оцінювання подальших робіт доцільно зберігати raw per-class MAE/quantiles/max, Top-5 union error, контрприклади з MID/часом, пошарову та input-boundary sensitivity, class support і метрики за однаковими порогами поряд із operating-point F1. Це перелік потрібних вимірювань; він **не є зміною release-критеріїв, preprocessing або порогів**. Поточні результати не дають підстав трактувати Improved scores як числово взаємозамінні з FP32.

## 8. Відтворення та цілісність

TensorFlow **2.15.1**, Python **3.11.9**, host CPU, 2 threads; XNNPACK/default delegates вимкнено. Усі нові файли містяться лише в `reports/yamnet-int8-diagnostic-20261212`. Англомовні коментарі збережено.

Скрипти запускаються з кореня проєкту:

```powershell
.\\.venv\\Scripts\\python.exe reports/yamnet-int8-diagnostic-20261212/diagnose.py
.\\.venv\\Scripts\\python.exe reports/yamnet-int8-diagnostic-20261212/supplement.py
.\\.venv\\Scripts\\python.exe reports/yamnet-int8-diagnostic-20261212/sensitivity.py
.\\.venv\\Scripts\\python.exe reports/yamnet-int8-diagnostic-20261212/write_report.py
```

Повторний запуск перезапише лише результати цієї нової діагностики. Для нового незалежного прогону слід скопіювати діагностичну папку під новим ім’ям; старі результати залишити на місці. Жоден скрипт не викликає converter, fit, training, download, promote або зміну settings.

SHA-256 **{checked} захищених файлів** — усі наявні `.tflite`/`.h5` під models, Python-код під src, файли profiles — однакові до та після дослідження; це включає робочі Extended-артефакти, які не використовувалися в inference. Попередні результатні матриці читалися без запису, їхні хеші збігаються з попередніми manifest. Перевірка цілісності не поширюється на кожен старий report-файл, для якого не було вихідного hash.

Основні докази: [graph-audit.json](graph-audit.json), [full-test-analysis.json](full-test-analysis.json), [experiment-summary.json](experiment-summary.json), [supplement.json](supplement.json), [frontend-sensitivity.json](frontend-sensitivity.json), [layer-errors.csv](layer-errors.csv), [integrity-before.json](integrity-before.json), [integrity-after.json](integrity-after.json). Журнали — [run.log](run.log), [supplement.log](supplement.log), [sensitivity.log](sensitivity.log). Попередні матеріали: [опис Improved](../../docs/yamnet-live-int8-improved.md), [зафіксований рецепт](../yamnet-int8-improved/frozen-candidate.json), [попередні результати](../yamnet-int8-improved/results.json).

Перевірка [verify.py](verify.py) підтвердила форми й скінченність 10 матриць score, повторний розрахунок MAE, кількість класів, calibration-disjointness, точний INT8 replay, відтворення frontend sensitivity через reference kernels, цілісність захищених файлів і наявність усіх локальних посилань звіту. Результат — [verification.json](verification.json). Повний application pytest не запускався, оскільки робочий застосунок не змінювався.
'''
    (OUT/'REPORT.uk.md').write_text(text,encoding='utf-8')
    with (OUT/'all-521-class-errors.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=['index','name','mae','p95','max','signed_mean','fp_ge_05','int8_ge_05']
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(full['classes'])
    before=read('integrity-before.json')
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h for p,h in before.items())
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in OUT.iterdir() if p.is_file() and p.name!='diagnostic-manifest.json'}
    (OUT/'diagnostic-manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f'Report written; {len(before)} protected files unchanged; {len(manifest)} diagnostic files hashed.')

if __name__=='__main__':main()
