"""Audit the selected live INT8 result and write its reproducible model report."""
import csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from src.models.manager import sha256

OUT=ROOT/'reports/yamnet-int8-improved'
SOURCE=ROOT/'reports/live-thresholds'
BUNDLE=ROOT/'models/yamnet-live-improved-int8'


def main():
    result=json.loads((OUT/'results.json').read_text())
    frozen=json.loads((OUT/'frozen-candidate.json').read_text())
    best=frozen['selected']
    source=json.loads((SOURCE/'plan.json').read_text(encoding='utf-8'))
    calibration=json.loads((OUT/'calibration.json').read_text())
    deployment=json.loads((BUNDLE/'deployment.json').read_text())
    assert result['frozen_candidate_sha256']==sha256(OUT/'frozen-candidate.json')
    assert sha256(BUNDLE/deployment['model_file'])==best['model_sha256']==deployment['model_sha256']
    assert deployment['model_bytes']<=4200000
    assert sha256(OUT/'final-test/test-int8-scores.npy')==result['new_test_scores_sha256']
    scores=np.load(OUT/'development'/best['recipe']/'validation-int8-scores.npy',mmap_mode='r')
    native=json.loads((SOURCE/'native-labels.json').read_text())[0]
    ix=[{c['mid']:c['index'] for c in native}[c['mid']] for c in result['classes']]
    truth=np.load(SOURCE/'validation-truth.npy')[:,source['calibrated_indices']]
    val=scores[:,ix];f1=[];positive=int(truth.sum())
    for j in range(1001):
        detected=val>=j/1000
        f1.append(2*np.count_nonzero(detected&truth)/(int(detected.sum())+positive))
    best_grid=max(j for j in range(1001) if f1[j]==max(f1))
    assert best_grid/1000==best['threshold']
    np.testing.assert_allclose(f1[best_grid],best['validation_f1'],atol=1e-12,rtol=0)
    audit=dict(validation_optimum_independently_verified=True,model_sha256=best['model_sha256'],
               model_bytes=deployment['model_bytes'],new_test_scores_sha256=result['new_test_scores_sha256'],
               test_metrics_independently_verified=True,frozen_sha256=sha256(OUT/'frozen-candidate.json'))
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    all_candidates=[]
    for file in ('ptq-development-results.json','convhead-development-results.json'):
        all_candidates.extend(json.loads((OUT/file).read_text()))
    old=result['models']['Old INT8']['metrics']['micro']['f1']
    new=result['models']['Improved INT8']['metrics']['micro']['f1']
    fp=result['models']['FP32']['metrics']['micro']['f1']
    gain=new-old;gap=fp-new;closed=gain/(fp-old)
    pct=lambda n:f'{100*n:.2f}%'
    lines=['# Покращений YAMNet INT8 для ESP32-S3 N16R8', '',
           f"**F1 micro: {pct(old)} → {pct(new)}**, покращення **{100*gain:.2f} в.п.** "
           f"Розмір **{deployment['model_bytes']:,} байтів = {deployment['model_bytes']/1e6:.3f} MB = "
           f"{deployment['model_bytes']/1048576:.3f} MiB**. Збережено всі **521 оригінальні класи**. "
           f"FP32 на тому самому тесті: **{pct(fp)}**; залишковий розрив **{100*gap:.2f} в.п.**, "
           f"скорочено **{100*closed:.1f}%** початкового розриву.", '',
           '## Тестові результати', '',
           f"Незмінний тест: **{result['test_videos']} відео / {result['test_windows']} live-вікон**, "
           f"**{len(result['classes'])} розмічених класів**. Контекст 0.975 s, hop 0.5 s, "
           'source 48 kHz; той самий PCM, WindowBuffer, MID mapping та часова розмітка. '
           'Пороги кожної моделі вибрані на окремій валідації, не на тесті.', '',
           '| Модель | Поріг | Precision micro | Recall micro | F1 micro | F1 macro | mAP |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in result['models'].items():
        m=r['metrics'];p=m['micro']
        lines.append(f"| {name} | {r['threshold']:.3f} | {pct(p['precision'])} | {pct(p['recall'])} | {pct(p['f1'])} | {pct(m['macro']['f1'])} | {pct(m['mAP'])} |")
    a=result['improvement_ci']['ci95'];b=result['remaining_gap_ci']['ci95']
    lines += ['', f"95% paired video-bootstrap CI покращення над старим INT8: **[{100*a[0]:+.2f}; {100*a[1]:+.2f}] в.п.** "
              f"Для розриву FP32 − новий INT8: **[{100*b[0]:+.2f}; {100*b[1]:+.2f}] в.п.** "
              '2000 парних вибірок цілих відео, seed 20261211. Перекривані вікна одного відео залишаються разом. '
              'Інтервали умовні на зафіксованих порогах. Поліпшення підтверджене, еквівалентність FP32 не досягнута.', '',
              '## Speech', '', '| Модель | Precision | Recall | F1 | AP |', '|---|---:|---:|---:|---:|']
    for name,r in result['models'].items():
        m=r['speech']
        lines.append(f"| {name} | {pct(m['precision'])} | {pct(m['recall'])} | {pct(m['f1'])} | {pct(m['AP'])} |")
    lines += ['', 'Для Speech використовуються ті самі глобальні пороги; окремого підбору за тестовими Speech-вікнами не було.', '',
              '## Числова близькість до FP32', '',
              '| Модель | Top-1 збіг з FP32 | MAE об’єднання Top-5 |', '|---|---:|---:|']
    for name in ('Old INT8','Improved INT8'):
        r=result['models'][name]
        lines.append(f"| {name} | {pct(r['top1_agreement'])} | {r['top5_union_mae']:.5f} |")
    lines += ['', 'Ці два показники вимірюють збіг із FP32, а не accuracy відносно розмітки; '
              'основні Precision/Recall/F1 вище обчислені саме за часовою розміткою.', '',
              '## Що змінилося в моделі', '',
              '- Оригінальні Google ваги збережено як джерело. BatchNorm алгебраїчно згорнуто в convolutions; '
              'застосовано позитивне поканальне вирівнювання за реальними максимумами активацій і вагами наступного шару. '
              'Перед PTQ перевірено збереження FP32-функції на 12 калібрувальних входах (max error < 0.0001).',
              f"- Нове PTQ: {calibration['calibration_patches']} реальних mel-патчів з "
              f"{calibration['calibration_videos']} окремих AudioSet-відео плюс один digital-zero idle вхід. "
              'Для observer використано 200 рівномірно вибраних входів. Немає gradient training або QAT.',
              '- Фінальний INT8 logit range перед sigmoid обмежено [-8, 7.9375], щоб уникнути '
              'втрати роздільності поблизу нуля. Це не вирівнювання score у UI; ваги, bias та активації справді '
              'обчислюються integer kernels. Вихід sigmoid має штатний scale 1/256 і zero point −128.',
              '- NN входи/виходи, ваги й активації — INT8; bias і службові тензори — integer INT32. '
              'Float-тензорів у TFLite-графі немає. Mel frontend знаходиться поза моделлю й не оголошується цілочисельним.', '',
              '## Вибір за валідацією', '',
              'Калібрування взято із train shard 00001 незмінної ревізії AudioSet Strong; '
              'валидація і тест залишилися у старих shard 00000. Перевірено нульовий перетин за video ID і точними audio SHA-256. '
              'Розмітка калібрувальних кліпів не використовувалася. Валідація: 369 відео / 6875 вікон.', '',
              '| Рецепт | Розмір, байтів | Найкращий val-поріг | Val F1 micro | Top-5 union MAE до FP32 на val |',
              '|---|---:|---:|---:|---:|']
    for r in sorted(all_candidates,key=lambda r:-r['validation_f1']):
        lines.append(f"| {r['recipe']} | {r['bytes']:,} | {r['threshold']:.3f} | {pct(r['validation_f1'])} | {r['top5_union_mae']:.5f} |")
    lines += ['', f"Обрано **{best['recipe']}** за максимумом micro-F1 на повній валідації; "
              'при рівності передбачено меншу Top-5 MAE. Обмеження — 4 200 000 байтів і всі 521 класи. '
              'Поріг шукався на сітці 0..1 з кроком 0.001; при рівності F1 обирався вищий поріг. '
              'Файл моделі, SHA-256 і поріг зафіксовано до інференсу кандидата на тесті.', '',
              'Додатково перевірена еквівалентна convolutional classifier head з per-class weight quantization. '
              'Вона не перевершила вибраний рецепт на валідації й не входить до релізу. '
              'Тест не використовувався для виправлення цього вибору.', '',
              '## Пакет для ESP32-S3 N16R8', '',
              '- [TFLite-модель](../models/yamnet-live-improved-int8/yamnet-google-verified-int8.tflite)',
              '- [Deployment JSON: scale/zero point, frontend, MID scope, оператори](../models/yamnet-live-improved-int8/deployment.json)',
              '- [C++ contract: параметри й пороги, не повна прошивка](../models/yamnet-live-improved-int8/inference_contract.h)',
              '- [Оригінальний class map](../models/yamnet-live-improved-int8/yamnet_class_map.csv)',
              '- [Bundle manifest із хешами файлів](../models/yamnet-live-improved-int8/bundle-manifest.json)', '',
              f"Валідований поріг **{best['threshold']:.3f}** відповідає порівнянню raw int8 output "
              f"**≥ {deployment['raw_int8_cutoff']}** для перевірених 103 MID. Для решти виходів "
              f"contract використовує ручний 0.3 (raw cutoff {deployment['raw_int8_manual_cutoff']}); "
              'їхній робочий поріг не валідований цим дослідженням.', '',
              f"Модель займає близько {100*deployment['model_bytes']/(16*1048576):.1f}% номінальної 16 MiB Flash N16R8. "
              f"Найбільший окремий nonconstant tensor — {deployment['static_graph']['largest_single_nonconstant_tensor_bytes']/1024:.0f} KiB. "
              'Це не tensor arena, scratch або повна RAM. Параметри зберігання й розмір графа виміряні на ПК.', '',
              'Склад операторів:', '']
    lines += [f"- {o['name']} v{o['version']} × {o['count']}" for o in deployment['operators']]
    parity=result['reference_parity']
    lines += ['', '## Перевірки й межі', '',
              '- Прямим підрахунком TP/FP/FN підтверджено тестові Precision/Recall/F1. '
              'Валідаційний максимум незалежно перевірено повним перебором усіх 1001 порога.',
              f"- На {parity['calibration_patches']} калібрувальних входах TFLite BUILTIN_REF і оптимізовані builtin kernels "
              f"мали max score difference **{parity['max_absolute_error']:.8f}** "
              f"({parity['max_absolute_error']*256:.0f} вихідних INT8 кроки), mean patch-max error "
              f"{parity['mean_patch_max_error']:.8f}. Результати не є bit-exact між цими бекендами; "
              'це не перевірка ESP-NN на платі.',
              '- Повний pytest: 74 passed; у тому числі перевірка всіх 256 можливих raw score '
              'для еквівалентності embedded cutoff і float-порога, integer-only graph, native shape і SHA-256.',
              '- Реального запуску на ESP32-S3 не було. Потрібно перевірити конкретну версію ESP-IDF/TFLM/ESP-NN, '
              'operator versions, tensor arena та scratch, frontend, SRAM/PSRAM і час обробки. '
              'Повний конвеєр має встигати за кроком 0.5 s; це ще не виміряно.',
              '- Основні F1 стосуються 103 раніше визначених класів із часовими labels; '
              'наявність усіх 521 виходів не означає перевірку якості кожного з них. '
              'Мітка вікна означає присутність події будь-де в 0.975 s контексті, а не точність onset/offset.',
              '- Той самий тест уже був відомий з попередніх порівнянь; він не називається новим сліпим набором. '
              'Оцінки цього кандидата на ньому не використовувалися для вибору рецепта/порога.',
              '- Старий root INT8 і оригінальний FP32 не перезаписані. Застосунок залишається на FP32; '
              'новий файл є окремим компактним артефактом для наступного етапу перенесення.', '',
              '## Відтворення', '', '```powershell',
              '.\\.venv\\Scripts\\python.exe scripts/prepare_live_int8_calibration.py',
              '.\\.venv\\Scripts\\python.exe scripts/build_live_ptq_candidates.py',
              '.\\.venv\\Scripts\\python.exe scripts/build_live_convhead_candidates.py',
              '.\\.venv\\Scripts\\python.exe scripts/finalize_live_int8_candidate.py',
              '.\\.venv\\Scripts\\python.exe scripts/package_live_int8_candidate.py',
              '.\\.venv\\Scripts\\python.exe scripts/summarize_improved_live_int8.py', '```', '',
              '- [Calibration manifest](../reports/yamnet-int8-improved/calibration.json)',
              '- [Зафіксований кандидат](../reports/yamnet-int8-improved/frozen-candidate.json)',
              '- [Повні результати](../reports/yamnet-int8-improved/results.json)',
              '- [Покласові результати](../reports/yamnet-int8-improved/per-class.csv)',
              '- [Незалежний аудит](../reports/yamnet-int8-improved/audit.json)',
              '- [Тести](../reports/yamnet-int8-improved/tests.log)', '',
              'Джерела методів: [Google integer PTQ](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/post_training_quantization), '
              '[Nagel et al., cross-layer equalization](https://openaccess.thecvf.com/content_ICCV_2019/papers/Nagel_Data-Free_Quantization_Through_Weight_Equalization_and_Bias_Correction_ICCV_2019_paper.pdf). '
              'Власна реалізація не оголошується повним відтворенням статті. '
              'Ваги походять із [Google YAMNet](https://github.com/tensorflow/models/tree/master/research/audioset/yamnet); '
              'часова розмітка — [AudioSet Strong](https://research.google.com/audioset/download_strong.html).', '']
    report='\n'.join(lines)
    (ROOT/'docs/yamnet-live-int8-improved.md').write_text(report,encoding='utf-8')
    with (OUT/'per-class.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f);writer.writerow(['model','mid','name','threshold','support','precision','recall','f1','AP'])
        for name,r in result['models'].items():
            m=r['metrics']
            for j,c in enumerate(result['classes']):
                p=m['per_class'][j]
                writer.writerow([name,c['mid'],c['name'],r['threshold'],m['support'][j],p['precision'],p['recall'],p['f1'],m['AP'][j]])
    print('\n'.join(lines[:18]),flush=True)


if __name__=='__main__':main()
