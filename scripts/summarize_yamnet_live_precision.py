"""Audit validation thresholds and report the quality/storage tradeoff for N16R8."""
import csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from src.models.manager import sha256

OUT=ROOT/'reports/yamnet-int8-fp32-live'
SOURCE=ROOT/'reports/live-thresholds'


def main():
    plan=json.loads((OUT/'plan.json').read_text(encoding='utf-8'))
    frozen=json.loads((OUT/'frozen-thresholds.json').read_text())
    result=json.loads((OUT/'results.json').read_text())
    storage=json.loads((OUT/'storage.json').read_text())
    assert frozen['plan_sha256']==sha256(OUT/'plan.json')
    assert result['frozen_sha256']==sha256(OUT/'frozen-thresholds.json')
    original=json.loads((SOURCE/'plan.json').read_text(encoding='utf-8'))
    native=json.loads((SOURCE/'native-labels.json').read_text())[0]
    mapping={c['mid']:c['index'] for c in native}
    ix=[mapping[c['mid']] for c in plan['classes']]
    scope=original['calibrated_indices']
    truth=np.load(SOURCE/'validation-truth.npy')[:,scope]
    audit={}
    paths={'INT8':OUT/'validation-int8-scores.npy','FP32':SOURCE/'validation-scores-0.npy'}
    for name,path in paths.items():
        scores=np.load(path,mmap_mode='r')[:,ix]
        f1=[]
        positives=int(truth.sum())
        for j in range(1001):
            predicted=scores>=j/1000
            tp=np.count_nonzero(predicted&truth)
            f1.append(2*tp/(int(predicted.sum())+positives))
        best=max(j for j in range(1001) if f1[j]==max(f1))
        assert best/1000==frozen['models'][name]['threshold']
        np.testing.assert_allclose(f1[best],frozen['models'][name]['validation_f1'],rtol=0,atol=1e-12)
        audit[name]=dict(validation_grid_optimum_verified=True,threshold=best/1000)
    assert sha256(OUT/'test-int8-scores.npy')==result['int8_test_scores_sha256']
    assert sha256(ROOT/'models/yamnet-google-verified-int8.tflite')==plan['int8_weights_sha256']
    assert sha256(ROOT/'models/yamnet-reference.h5')==plan['fp32_weights_sha256']
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    pct=lambda v:f'{100*v:.2f}%'
    mib=lambda b:f'{b/1048576:.3f} MiB'
    delta=result['f1_delta_fp32_minus_int8']
    ci=result['paired_bootstrap']['ci95']
    lines=['# YAMNet INT8 vs FP32: якість live і ціна для ESP32-S3 N16R8', '',
           f"Той самий розмічений live-набір: **{plan['validation_files']} відео / {plan['window_counts']['validation']} вікон val**, "
           f"**{plan['test_files']} відео / {plan['window_counts']['test']} вікон test**, **{len(plan['classes'])} класів**. "
           'Контекст 0.975 s, крок 0.5 s, source PCM 48 kHz, той самий `WindowBuffer` і ресемплінг. '
           'Вікна та аудіо збігаються з попереднім temporal study; FP32 оцінки повторно використано без змін.', '',
           '## Основне порівняння', '',
           'Кожна модель отримала власний глобальний поріг за максимумом micro-F1 на тій самій окремій валідації. '
           'Сітка 0..1 з кроком 0.001; при однаковому F1 — вищий поріг. '
           'INT8 поріг зафіксовано до інференсу INT8 на тесті. FP32 поріг повторно перевірено як той самий валідаційний максимум.', '',
           '| Модель | Поріг | Precision micro | Recall micro | F1 micro | F1 macro | mAP |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in result['models'].items():
        p=r['primary'];m=p['micro']
        lines.append(f"| {name} | {r['threshold']:.3f} | {pct(m['precision'])} | {pct(m['recall'])} | {pct(m['f1'])} | {pct(p['macro']['f1'])} | {pct(p['mAP'])} |")
    lines += ['', f"Різниця micro-F1 **FP32 − INT8: {100*delta:+.2f} в.п.** "
              f"95% paired bootstrap CI: **[{100*ci[0]:+.2f}; {100*ci[1]:+.2f}] в.п.** "
              'Bootstrap: 2000 парних вибірок цілих тестових відео, seed 20261211; '
              'усі корельовані вікна залишаються разом зі своїм відео. Інтервал умовний на вже зафіксованих порогах.', '',
              '## Однакові пороги як контроль', '',
              '| Модель | Поріг | Precision micro | Recall micro | F1 micro |', '|---|---:|---:|---:|---:|']
    for name,r in result['models'].items():
        for t in (.3,.049):
            m=r['thresholds'][str(t)]['micro']
            lines.append(f"| {name} | {t:.3f} | {pct(m['precision'])} | {pct(m['recall'])} | {pct(m['f1'])} |")
    lines += ['', '## Speech окремо', '',
              'Пороги тут глобальні, вибрані для всіх 103 класів; окремого підбору Speech за тестом немає.', '',
              '| Модель | Precision | Recall | F1 | AP | Позитивних вікон |', '|---|---:|---:|---:|---:|---:|']
    for name,r in result['models'].items():
        m=r['speech']
        lines.append(f"| {name} | {pct(m['precision'])} | {pct(m['recall'])} | {pct(m['f1'])} | {pct(m['AP'])} | {m['support']} |")
    lines += ['', '## Розмір: однаковий формат і mel-вхід', '',
              '| Файл | Байти | Розмір | Частка 16 MiB Flash |', '|---|---:|---:|---:|']
    for name,k in [('INT8 TFLite','INT8'),('FP32 TFLite, без квантування','FP32_TFLite'),('FP32 HDF5, файл застосунку','FP32_HDF5')]:
        size=storage[k]['bytes']
        lines.append(f"| {name} | {size:,} | {mib(size)} | {pct(size/(16*1048576))} |")
    saved=storage['FP32_TFLite']['bytes']-storage['INT8']['bytes']
    h5_saved=storage['FP32_HDF5']['bytes']-storage['INT8']['bytes']
    lines += ['', f"Плата за FP32 замість INT8: **{mib(saved)}** у порівнюваному TFLite форматі "
              f"({saved/1e6:.3f} MB у десяткових одиницях). Для поточного HDF5-файла різниця **{mib(h5_saved)}**.", '',
              'HDF5 не є виконуваною моделлю для TFLite Micro. Тому для чесного порівняння файлів '
              'додатково експортовано оригінальний FP32 mel-core у TFLite без quantization/FP16. '
              f"На 5 валідаційних аудіо максимальна розбіжність експортованого FP32 з оригіналом — "
              f"{storage['fp32_export_validation']['max_absolute_error']:.8f}. "
              'Основні метрики належать оригінальному FP32; повний тест TFLite float повторно не проганявся.', '',
              '| Статичний показник графа | INT8 | FP32 TFLite |', '|---|---:|---:|',
              f"| Constant buffers | {mib(storage['INT8']['constant_buffer_bytes'])} | {mib(storage['FP32_TFLite']['constant_buffer_bytes'])} |",
              f"| Найбільший один nonconstant tensor | {storage['INT8']['largest_single_nonconstant_tensor_bytes']/1024:.0f} KiB | {storage['FP32_TFLite']['largest_single_nonconstant_tensor_bytes']/1024:.0f} KiB |", '',
              'Ці тензори — **не** вимір tensor arena, scratch buffers чи загального RAM. '
              'На ESP32-S3 не виконувалися прошивання, планування пам’яті TFLM або заміри часу.', '',
              '## Висновок для N16R8', '',
              f"На цьому тесті FP32 {'підвищує' if delta>0 else 'не підвищує'} micro-F1 відносно цього INT8 "
              f"на {abs(100*delta):.2f} в.п. "
              + ('Інтервал різниці перетинає нуль: переконливої переваги за цим тестом не встановлено.' if ci[0]<=0<=ci[1] else
                 'Інтервал різниці не перетинає нуль за використаним paired video bootstrap.'), '',
              'Для цільової **ESP32-S3 N16R8** пріоритет — компактний integer deployment. '
              'FP32 доцільно залишати як контрольну модель для перевірки якості, '
              'а не автоматично вважати його збільшення Flash прийнятною кінцевою архітектурою. '
              f"FP32 TFLite залишає лише {mib(16*1048576-storage['FP32_TFLite']['bytes'])} "
              'від номінальної Flash для всіх інших розділів і прошивки; дублювання повної такої моделі для OTA у 16 MiB не вміщується.', '',
              'Ваги можуть залишатися у memory-mapped Flash: порівняння розміру файла з 8 MB PSRAM '
              'саме по собі не доводить неможливість запуску. Але Flash, робоча RAM і швидкість — різні обмеження. '
              'Потрібна окрема перевірка ESP-IDF/TFLite Micro/ESP-NN: підтримка операторів і quantization, '
              'tensor arena та scratch, вільні SRAM/PSRAM, Mel frontend, I2S і фактичний час на вікно. '
              'Для кроку 0.5 s конвеєр повинен у середньому встигати за цим бюджетом; тут це не виміряно.', '',
              'Цей висновок стосується конкретного INT8 v2, не INT8 взагалі: він отриманий старою synthetic PTQ-калібровкою. '
              'Нова real-audio PTQ або QAT/менша модель потребує окремого calibration/train набору, '
              'валідації та наступної незалежної перевірки. Поточне порівняння ваги не змінювало.', '',
              '## Межі та перевірки', '',
              '- Класи, аудіо, часові мітки та порядок вікон збігаються з попереднім live-study. '
              'Область 103 класів вибрана раніше лише за позитивною підтримкою у val; '
              'це не повна оцінка всіх 521 виходів і не новий сліпий тест.',
              '- INT8 — перевірений локальний `yamnet-google-verified-int8.tflite`, '
              'без XNNPACK/delegates, з integer tensors; непідтверджений Hugging Face артефакт не використано. '
              'FP32 — оригінальні ваги Google, з яких походить цей INT8.',
              '- Штатні frontend-и обох адаптерів перевірені попередніми тестами; '
              'їхні дрібні числові відмінності не відокремлювалися від повного production-конвеєра.',
              '- Валідаційний максимум перевірено незалежним прямим перебором усіх 1001 порога. '
              'Тестові Precision/Recall/F1 звірено з прямим TP/FP/FN. '
              'Хеші FP32 оцінок та обох моделей перевірено до і після; інтерфейс не перемикався на INT8.', '',
              '## Відтворення та артефакти', '', '```powershell',
              '.\\.venv\\Scripts\\python.exe scripts/compare_yamnet_live_precision.py',
              '.\\.venv\\Scripts\\python.exe scripts/profile_yamnet_storage.py',
              '.\\.venv\\Scripts\\python.exe scripts/summarize_yamnet_live_precision.py', '```', '',
              '- [План, модельні хеші та джерела](../reports/yamnet-int8-fp32-live/plan.json)',
              '- [Зафіксовані пороги](../reports/yamnet-int8-fp32-live/frozen-thresholds.json)',
              '- [Метрики, counts і CI](../reports/yamnet-int8-fp32-live/results.json)',
              '- [Розміри моделей і перевірка FP32 експорту](../reports/yamnet-int8-fp32-live/storage.json)',
              '- [Незалежний аудит порогів](../reports/yamnet-int8-fp32-live/audit.json)',
              '- [Покласові метрики](../reports/yamnet-int8-fp32-live/per-class.csv)', '',
              'Джерела щодо пристрою: [Espressif, ESP32-S3-WROOM-1 datasheet](https://www.espressif.com/sites/default/files/documentation/esp32-s3-wroom-1_wroom-1u_datasheet_en.pdf), '
              '[ESP-NN](https://github.com/espressif/esp-nn). '
              'Розмітка: [AudioSet Strong](https://research.google.com/audioset/download_strong.html).', '']
    (ROOT/'docs/yamnet-int8-fp32-live.md').write_text('\n'.join(lines),encoding='utf-8')
    with (OUT/'per-class.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['model','mid','class','threshold','support','precision','recall','f1','AP'])
        for name,r in result['models'].items():
            p=r['primary']
            for j,c in enumerate(plan['classes']):
                m=p['per_class'][j]
                w.writerow([name,c['mid'],c['name'],r['threshold'],p['support'][j],m['precision'],m['recall'],m['f1'],p['AP'][j]])
    print('\n'.join(lines[:20]),flush=True)


if __name__=='__main__':main()
