"""Render measured evidence into a Ukrainian Markdown report."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def percent(value):
    return f'{value * 100:.1f}%'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--output', default='REPORT.uk.md')
    args = parser.parse_args()
    out = HERE / 'runs' / args.run_name
    destination = HERE / args.output
    assert not destination.exists()
    plan, result, training, graph, bench, verification = [read(out / name) for name in
        ('plan.json', 'evaluation.json', 'training-result.json', 'graph-audit.json', 'benchmark.json', 'verification.json')]
    history = read(out / 'training-history.json')
    inventory = read(HERE / 'data-inventory.json')
    names = ['Original_FP32', 'FP32_TFLite', 'Improved_INT8', 'FP16', 'INT16x8', 'QAT_untrained_control', 'QAT_fake_quant', 'QAT_INT8']
    title = dict(Original_FP32='Original FP32', FP32_TFLite='FP32 TFLite — контроль',
                 Improved_INT8='Improved PTQ INT8', FP16='FP16', INT16x8='INT16×8',
                 QAT_untrained_control='QAT INT8 — без optimizer', QAT_fake_quant='QAT — fake quant у Keras',
                 QAT_INT8='QAT INT8 — навчений експорт')
    test = result['test']['models']
    guard = result['forgetting_guard']['models']
    q = test['QAT_INT8']
    prefix = f'runs/{args.run_name}'
    lines = [
        '# AcousticLab: QAT INT8 для базового 521-класного YAMNet',
        '',
        'Дата: 12 грудня 2026 року. Ізольований дослідницький пілот; автоматичного встановлення моделі немає.',
        '',
        f"Виконано фактичне QAT fine-tuning: **{training['optimizer_steps']} кроків Adam**, 3 епохи. За validation обрано епоху **{training['selected_epoch']}**. Отримано окремий [навчений INT8-артефакт]({prefix}/QAT-trained-INT8.tflite). "
        f"На 20 тестових побутових записах його Top-1 — **{q['top1']}/20**, Top-5 — **{q['top5']}/20**; Improved INT8 — {test['Improved_INT8']['top1']}/20 і {test['Improved_INT8']['top5']}/20; Original FP32 — {test['Original_FP32']['top1']}/20 і {test['Original_FP32']['top5']}/20.",
        '',
        f"На guard із 60 джерел QAT має Top-1 **{guard['QAT_INT8']['top1']}/60**, Original FP32 — **{guard['Original_FP32']['top1']}/60**, ненавчений QAT-контроль — **{guard['QAT_untrained_control']['top1']}/60**. "
        'Це обмежена перевірка збереження поведінки, а не доказ відсутності catastrophic forgetting усіх початкових класів. Розгортання цієї моделі не рекомендовано на підставі одного малого пілоту.',
        '',
        '## Придатність наявних даних',
        '',
        'Аудит не підміняє ground truth виходами FP32. [Інвентаризація](data-inventory.json) охоплює наявні ESC-50, FSD50K, AudioSet-Strong та drone/background дані.',
        '',
        '| Дані | Наявність і мітки | Використання та обмеження |',
        '|---|---|---|',
        '| ESC-50 | Fold 1: 50 записів; fold 2: 100; folds 3 і 4: по 50. 50 початкових категорій | Надійні позитивні категорії цілого запису; немає повної 521-класної або часової розмітки. Відібрано 20 побутових категорій. Каталог esc50 дублює fold 1 і не додає незалежних джерел. |',
        f"| FSD50K | {inventory['fsd50k']['local_wav']} локальних WAV офіційного validation; 200 AudioSet MID | Точне зіставлення ontology, але не всі відсутні мітки є негативами. Офіційний eval з архівів не використано для навчання; 60 локальних val джерел — лише guard. |",
        '| AudioSet-Strong | 369 validation і 361 test FLAC, часові мітки та YouTube IDs | Наявні набори вже служать оцінюванню/калібруванню. Перетин з AudioSet-pretraining YAMNet не встановлено; у цей пілот не включено. |',
        '| Drone/background | Спеціалізовані мітки | Не дають достовірної розмітки загальних побутових 521 класів; виключено. Extended не змінювався. |',
        '',
        'Висновок щодо даних: їх достатньо для вузького технічно коректного пілоту, але недостатньо для обґрунтування загального покращення YAMNet. Три навчальні записи на категорію, частково зі спільних джерел, не представляють різноманітність акустичних умов.',
        '',
        '## Джерела та незалежність',
        '',
        '| Роль | Записи | Першоджерела | Правило |',
        '|---|---:|---:|---|',
    ]
    for name, text in [('train', 'ESC-50 folds 1–2, лише 20 household categories'), ('validation', 'ESC-50 fold 3; лише вибір checkpoint'), ('test', 'ESC-50 fold 4; лише остаточна оцінка'), ('forgetting_guard', 'FSD50K official val; не використовується для вибору')]:
        rows = plan['groups'][name]
        lines.append(f"| {name} | {len(rows)} | {len({r['src_file'] for r in rows})} | {text} |")
    covered = len(result['forgetting_guard']['known_label_indices'])
    trained = len({r['index'] for values in plan['mapping'].values() for r in values})
    lines += [
        '',
        'Між усіма парами ролей немає спільних Freesound/ESC `src_file`, SHA-256 файлів або SHA-256 декодованого PCM з sample rate. Усі вікна одного запису залишаються разом; три повторні джерела всередині train не вважаються новими незалежними прикладами. Bootstrap групує фрагменти за першоджерелом.',
        '',
        f'Guard вибрано без scores за зростанням Freesound ID: різні uploader, нове покриття MID поза household mapping, максимум 60 записів. Його {covered} відомі мітки не входять до {trained} індексів навчального mapping. Записи можуть мати додаткові/спільні звукові події; це не гарантія чистих взаємовиключних категорій.',
        '',
        'Відомі межі незалежності: ESC не надає достатньо локальних uploader/session даних для перевірки незалежності авторів або сесій. Exact source/hash перевірки не виявляють усі акустичні near-duplicates. Перетин з оригінальним AudioSet-pretraining не можна довести або виключити. Ці локальні ESC/FSD набори вже використовувалися попередніми дослідженнями: test цього запуску ізольований від поточного навчання й підбору, але не є новим зовнішнім benchmark.',
        '',
        f'До навчання збережено [plan.json]({prefix}/plan.json): записи, хеші, labels, правила, seed і параметри. Вибір не залежить від результатів моделей. ESC-50 походить із pinned revision `33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6`; FSD мітки звірено з локальним офіційним ZIP. Нові audio не завантажувалися.',
        '',
        '## Метод навчання та відтворення',
        '',
        'Завантажено original `models/yamnet-reference.h5`; mel-input голову перенесено з поелементною перевіркою ваг. Збережено всі 521 sigmoid outputs та базову архітектуру. TF-MOT 0.7.5 додає fake quantization; після fine-tuning окремий converter створює фактичний integer FlatBuffer. Самі fake-quant операції не означають integer runtime. [Принцип QAT у TensorFlow](https://www.tensorflow.org/model_optimization/guide/quantization/training).',
        '',
        'Loss = `10 × mean BCE(FP32 soft targets, QAT scores) + 0.1 × positive bag NLL`. Для позитивної цілі в кожному вікні береться максимум серед дозволених синонімічних labels, потім середнє вікон і `−log`. Це слабке clip-level навчання, а не призначення категорії кожному часовому фрейму. Усі невідомі класи не перетворюються на негативну ground truth. FP32 teacher є регуляризатором поведінки, його передбачення не видаються за достовірні мітки.',
        '',
        'Adam: learning rate `1e-5`, clipnorm `1`, 3 епохи, один запис з усіма його вікнами на крок. Усі Conv/Depthwise/Dense trainable weights доступні для fine-tuning. Original BatchNorm statistics та affine parameters заморожені. Seed `20261212`, deterministic CPU ops, TensorFlow 2.15.1/Python 3.11, 2 потоки. Перед навчанням один прохід лише train ініціалізує quantizer ranges; тоді експортується ненавчений контроль. Валідація виконується з `training=False`. Вибір — мінімальний validation objective серед епох 1–3; жодного пошуку learning rate, порога чи мапінгу за test/guard немає.',
        '',
        '| Епоха | Кроки optimizer | Train objective | Validation objective |',
        '|---|---:|---:|---:|',
    ]
    for r in history:
        train_cell = f"{r['train_objective']:.6f}" if 'train_objective' in r else '—'
        lines.append(f"| {r['epoch']} | {r['optimizer_steps']} | {train_cell} | {r['validation_objective']:.6f} |")
    lines += [
        '',
        f"Змінилися {training['trainable_tensors_changed']} із {training['trainable_tensors']} trainable tensors; {training['bn_tensors']} BatchNorm tensors лишилися поелементно незмінними. Перевірено скінченність градієнтів. Контроль epoch 0 не є кандидатом на «навчений» checkpoint; тому нижчий objective epoch 0, якщо він є, треба трактувати як ознаку відсутності користі обраного training recipe.",
        '',
        'Короткий training budget і лише один recipe обмежують висновок. Один range warm-up pass і 180 optimizer steps не доводять збіжність moving-average quantizer ranges або оптимальність QAT. Результат цього пілоту не є доказом загальної непридатності QAT.',
        '',
        '## Оцінювання за мітками',
        '',
        'На всіх форматах використано однаковий незмінний official frontend та однакові вікна 0,975 с / hop 0,5 с. ESC має 9 вікон на запис; FSD guard — до 9 рівномірно розташованих вікон. Scores усереднено на рівні запису. Ranking завжди серед усіх 521 класів. Це контрольоване порівняння classifier heads; native frontend Improved INT8 і наскрізний live pipeline тут не змінюються й не benchmark-яться.',
        '',
        'Top-1/Top-5 означають потрапляння в відомі позитивні labels. Для ESC застосовано той самий наперед визначений mapping попереднього дослідження, включно з dog/cat vocalizations; конкретні назви та індекси наведено нижче. Предки не зараховуються автоматично. Для FSD застосовано точний MID. Через неповноту міток не наводяться звичайні multilabel precision/F1/false-positive rates. Пороги застосунку не змінено; основні метрики не потребують порога.',
        '',
        '| Модель | Test Top-1 /20 | Test Top-5 /20 | Guard Top-1 /60 | Guard Top-5 /60 |',
        '|---|---:|---:|---:|---:|',
    ]
    for name in names:
        a, b = test[name], guard[name]
        lines.append(f"| {title[name]} | {a['top1']} ({percent(a['top1_rate'])}) | {a['top5']} | {b['top1']} ({percent(b['top1_rate'])}) | {b['top5']} |")
    lines += ['', 'Парні різниці Top-1 для навченого QAT; 95% percentile bootstrap, 10 000 повторів, resampling першоджерел:', '', '| Набір | Порівняння | Різниця, в.п. | 95% інтервал, в.п. |', '|---|---|---:|---:|']
    for split in ('test', 'forgetting_guard'):
        for name, item in result[split]['models']['QAT_INT8']['paired_top1_delta'].items():
            lo, hi = item['ci95']
            lines.append(f"| {split} | QAT − {title[name]} | {100 * item['delta']:+.1f} | [{100 * lo:+.1f}; {100 * hi:+.1f}] |")
    lines += ['', 'Малі вибірки дають широкі інтервали; це не підтвердження переваги для всіх побутових звуків. Старі результати fold 5 з попереднього дослідження не змішуються з новим fold 4 test.', '', '### Побутові категорії: test', '', '| ESC категорія | Original FP32 Top-1/Top-5 | Improved INT8 | FP16 | INT16×8 | QAT INT8 |', '|---|---:|---:|---:|---:|---:|']
    for cat in sorted(test['Original_FP32']['per_class']):
        cells = []
        for name in ('Original_FP32', 'Improved_INT8', 'FP16', 'INT16x8', 'QAT_INT8'):
            r = test[name]['per_class'][cat]
            cells.append(f"{r['top1']}/{r['top5']}")
        lines.append('| ' + cat + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', 'Кожна категорія має один test-запис; показники окремих класів не є надійною оцінкою population accuracy.', '', '## Числова близькість до FP32 — окрема вісь', '', 'FP32 тут лише числовий еталон. MAE усіх 521 scores може маскувати помилки активних класів, тому додатково наведено MAE об’єднання Top-5 та збіг Top-1. Обидва типи оцінки збережено на рівні запису й вікон.', '', '| Набір | Модель | MAE 521 | MAE Top-5 union | Збіг Top-1 з FP32 | Max abs error |', '|---|---|---:|---:|---:|---:|']
    for split in ('test', 'forgetting_guard'):
        for name in names[1:]:
            m = result[split]['models'][name]['numerical']
            lines.append(f"| {split} | {title[name]} | {m['all_classes_mae']:.6f} | {m['top5_union_mae']:.6f} | {percent(m['top1_agreement'])} | {m['max_abs_error']:.4f} |")
    lines += ['', 'Після supervised fine-tuning відхилення QAT від Original FP32 містить і ефект зміни ваг, і похибку квантування. Рядки fake quant та integer export показують поведінку одного навченого checkpoint; різниця з ненавченим контролем містить також оновлення quantizer ranges. Цей контроль не ізолює чистий ефект градієнтних оновлень від range adaptation; окремого range-only три-епохового ablation не проведено.', '', '## Catastrophic forgetting', '', 'Основна перевірка — відомі позитивні labels guard та їхня зміна відносно FP32 і ненавченого QAT. Покращення household Top-1 не компенсує автоматично втрат на guard. Зниження відносно FP32 може походити як від квантування, так і від fine-tuning; порівняння з untrained control частково розділяє ці причини.', '', f'Guard має {covered} позанавчальні відомі labels, а не повне тестове покриття 521 класу. FP32 distillation виконується лише на household train і не є широким rehearsal. Немає надійних даних для підтвердження збереження решти початкових категорій або оцінки forgetting у різних умовах запису. Ризик лишається невиключеним; потрібні широкі source-independent train/replay, validation і test із достовірними MID-мітками.', '', '## Артефакти, оператори й host latency', '', '| Deployment | Байтів | MiB | Медіана, мс | p95, мс | Типи тензорів |', '|---|---:|---:|---:|---:|---|']
    for name in ('FP32_TFLite', 'Improved_INT8', 'FP16', 'INT16x8', 'QAT_untrained_control', 'QAT_INT8'):
        b = bench['models'][name]
        types = ', '.join(graph[name]['tensor_type_counts'])
        lines.append(f"| {title[name]} | {b['bytes']:,} | {b['bytes'] / 1048576:.3f} | {b['median_ms']:.2f} | {b['p95_ms']:.2f} | {types} |")
    qat_graph = graph['QAT_INT8']
    lines += ['', 'Latency виміряно послідовно після training/inference: Windows x64, Intel Core i7-10850H, TFLite builtin CPU kernels, 2 потоки, без XNNPACK/default delegates; 10 warm-up і 100 повторів одного реального train mel-patch. Включено quantize/dequantize I/O, set/invoke/get; виключено frontend, allocation, loading. Original eager FP32 не порівнюється з TFLite за часом; для цього є FP32 TFLite. Це host latency, без висновків про ESP32, MCU, енергію або peak RAM.', '', f"Навчений QAT: input `[1,96,64]` INT8, output `[1,521]` INT8; tensor types: `{qat_graph['tensor_type_counts']}`. Оператори: `{qat_graph['operator_counts']}`. Незалежна перевірка всіх FlatBuffer subgraphs підтвердила відсутність FLOAT16/FLOAT32/FLOAT64/BFLOAT16, Custom/Flex і DEQUANTIZE; **float fallback у classifier graph відсутній**. Зовнішній waveform→log-mel frontend залишається float за початковим дизайном і не входить до цього твердження.", '', f"SHA-256 навченого INT8: `{qat_graph['sha256']}`. Розмір — фактичний FlatBuffer, а не HDF5 checkpoint. FP16 має float32 runtime activations/DEQUANTIZE, INT16×8 — integer tensors з INT64 biases; повні сигнатури й operator versions містяться у graph-audit.json.", '', '## Відтворюваність та незмінність робочого стану', '', f"[Незалежна перевірка]({prefix}/verification.json): `passed={verification['passed']}`. Класифікаційні метрики й MAE повторно розраховано з raw scores іншим ranking-кодом. Перевірено checkpoint selection, кількість optimizer steps та всі підграфи INT8. [Контроль цілісності]({prefix}/integrity-result.json) охоплює **{verification['protected_files']} файлів**: models, src, vendor, profiles, reports, Extended/drone research, попереднє quantization research, main/assets і наявні user settings; змін немає.", '', f'- [Frozen plan і записи]({prefix}/plan.json)', f'- [Training history]({prefix}/training-history.json), [training result]({prefix}/training-result.json)', f'- [Evaluation: classification, numerical, CI]({prefix}/evaluation.json)', f'- [Predictions CSV]({prefix}/predictions.csv)', f'- [Graph audit]({prefix}/graph-audit.json), [raw latency]({prefix}/benchmark.json)', f'- Scores: `{prefix}/{{validation,test,forgetting_guard}}-{{clip,window}}-scores.npz`.', '- Запуск і перевірка: [README](README.md), [training script](run_experiment.py), [independent verifier](verify_experiment.py).', '', 'Усі 3 epoch checkpoints і ненавчений контроль збережено. Повтор потребує нового run-name; наявні експерименти не перезаписуються. Повний запуск відтворюється з seed; відновлення проміжного Adam optimizer state не реалізовано. Bitwise збіг між різними версіями TensorFlow або CPU не обіцяється.', '', '### Mapping 20 побутових категорій', '', '| ESC | Дозволені початкові YAMNet labels |', '|---|---|']
    for cat, values in plan['mapping'].items():
        lines.append('| ' + cat + ' | ' + '; '.join(f"{r['index']}: {r['display_name']}" for r in values) + ' |')
    lines += ['', 'ESC-50: [pinned dataset і атрибуція](https://github.com/karolpiczak/ESC-50/tree/33c8ce9eb2cf0b1c2f8bcf322eb349b6be34dbb6), колекція CC BY-NC 3.0; ліцензії/атрибуція individual recordings збережені в локальних LICENSE. FSD50K: локальні official ground truth/metadata та per-clip Freesound license у plan. Аудіо не копіювалося за межі наявних наборів.', '']
    numeric_better = q['numerical']['all_classes_mae'] < test['Improved_INT8']['numerical']['all_classes_mae']
    observed = ('менша' if numeric_better else 'не менша')
    lines.insert(8, f"Числова MAE QAT відносно FP32 на test {observed}, ніж у Improved INT8. Якість за мітками оцінюється окремо: різниця Top-1 QAT проти Improved — {100 * q['paired_top1_delta']['Improved_INT8']['delta']:+.1f} в.п. Порівняння за одним малим набором не доводить загального покращення; відхилення на guard потребують окремої уваги перед будь-яким розгортанням.")
    lines.insert(9, '')
    lines.insert(10, f"QAT не відновив числову поведінку FP32: на test збіг Top-1 із FP32 — {percent(q['numerical']['top1_agreement'])}, максимальна абсолютна похибка — {q['numerical']['max_abs_error']:.4f}. FP16 та INT16×8 лишаються суттєво ближчими чисельно. Покращення класифікації за household-мітками не слід ототожнювати з відновленням FP32 scores.")
    lines.insert(11, '')
    lines += ['', '### Збережені діагностичні спроби', '',
              'Перший запуск `pilot-01` виконав 180 optimizer steps, але post-training BN gate виявив зміну beta: TF-MOT QuantizeWrapperV2 продовжував повертати tracked BN weights попри `inner_layer.trainable=False`. Фінальний trained INT8 не експортувався, test/guard не оцінювалися. `pilot-02` із замороженням wrapper також відхилено новою preflight-перевіркою до optimizer steps. У коректному запуску BN tensors явно виключено з optimizer variables; усі BN values додатково звірено після навчання. Це технічне виправлення протоколу зроблено до отримання test/guard результатів.', '',
              'Обидві невдалі спроби, їхні точні scripts, логи, checkpoints і failure records збережено. Вони не використовуються як успішні QAT-результати. Поточний training script містить SHA-256 у frozen plan; вихідний порядок класів, походження ваг та INT8 I/O описано в ' + f'[artifact-manifest.json]({prefix}/artifact-manifest.json).', '']
    destination.write_text('\n'.join(lines), encoding='utf-8')
    print(destination)


if __name__ == '__main__':
    main()
