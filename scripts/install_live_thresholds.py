"""Audit frozen live thresholds, install the successful profile, and write a report."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from src.models.manager import sha256
from src.live_thresholds import LiveThresholdPolicy
from src.models.base import ClassLabel
from src.audio import AudioWindow
from src.config import Settings
from types import SimpleNamespace
from scripts.select_fsd50k_thresholds import threshold_curve
from scripts.evaluate_fsd50k_thresholds import independent_binary_metrics

OUT=ROOT/'reports/live-thresholds'


def main():
    plan=json.loads((OUT/'plan.json').read_text(encoding='utf-8'))
    frozen=json.loads((OUT/'frozen-thresholds.json').read_text())
    result=json.loads((OUT/'results.json').read_text())
    assert result['plan_sha256']==frozen['plan_sha256']==sha256(OUT/'plan.json')
    assert result['frozen_sha256']==sha256(OUT/'frozen-thresholds.json')
    scope=plan['calibrated_indices']
    native=json.loads((OUT/'native-labels.json').read_text())
    valtruth=np.load(OUT/'validation-truth.npy')[:,scope]
    testtruth=np.load(OUT/'test-truth.npy')[:,scope]
    profile=dict(version=1,capture_rate=plan['capture_rate'],window_seconds=plan['window_seconds'],
                 hop_seconds=plan['hop_seconds'],classes=[plan['classes'][j]['mid'] for j in scope],
                 source='AudioSet Strong temporal annotations; video-disjoint validation/test shard samples',
                 scope_rule=plan['scope_rule'],plan_sha256=sha256(OUT/'plan.json'),
                 results_sha256=sha256(OUT/'results.json'),frozen_sha256=sha256(OUT/'frozen-thresholds.json'),models={})
    audit={}
    for i,name in enumerate(plan['models']):
        weights=('yamnet-reference.h5','mn04_as_mAP_432.pt')[i]
        expected=plan['model_weights_sha256'][weights]
        assert sha256(ROOT/'models'/weights)==expected
        assert sha256(OUT/f'validation-scores-{i}.npy')==frozen['models'][name]['validation_scores_sha256']
        assert sha256(OUT/f'test-scores-{i}.npy')==result['models'][name]['test_scores_sha256']
        mapping={c['mid']:c['index'] for c in native[i]}
        ix=[mapping[plan['classes'][j]['mid']] for j in scope]
        val=np.load(OUT/f'validation-scores-{i}.npy',mmap_mode='r')[:,ix]
        test=np.load(OUT/f'test-scores-{i}.npy',mmap_mode='r')[:,ix]
        # Independent direct-count checks of the selected threshold and its grid neighbors.
        threshold=frozen['models'][name]['threshold']
        grid=np.arange(1001)/1000
        f1=[]
        positives=int(valtruth.sum())
        for t in grid:
            predicted=val>=t
            f1.append(2*np.count_nonzero(predicted&valtruth)/(int(predicted.sum())+positives))
        best=max(j for j in range(len(grid)) if f1[j]==max(f1))
        assert grid[best]==threshold
        direct=independent_binary_metrics(testtruth,test,threshold)
        for key in ('precision','recall','f1'):
            np.testing.assert_allclose(direct['micro'][key],result['models'][name]['metrics']['live']['micro'][key],rtol=0,atol=1e-12)
        metrics=result['models'][name]['metrics']
        all_ix=[mapping[c['mid']] for c in plan['classes']]
        all_scores=np.load(OUT/f'test-scores-{i}.npy',mmap_mode='r')[:,all_ix]
        all_truth=np.load(OUT/'test-truth.npy')
        mixed=np.full(len(all_ix),.3,dtype=np.float32);mixed[scope]=threshold
        deployed=independent_binary_metrics(all_truth,all_scores,mixed)
        unchanged=independent_binary_metrics(all_truth,all_scores,.3)
        improved=(metrics['live']['micro']['f1']>metrics['baseline_0.3']['micro']['f1']
                  and deployed['micro']['f1']>=unchanged['micro']['f1'])
        audit[name]=dict(threshold=threshold,validation_grid_verified=True,test_counts=direct,
                         holdout_improved=improved,all_annotated_classes_policy=deployed,
                         all_annotated_classes_baseline=unchanged)
        if improved:
            profile['models'][name]=dict(threshold=threshold,weights_sha256=expected,
                                         holdout_improved=True,holdout_f1=metrics['live']['micro']['f1'],
                                         baseline_f1=metrics['baseline_0.3']['micro']['f1'])
    if not profile['models']:raise ValueError('No threshold improved holdout F1; no profile installed')
    target=ROOT/'profiles/live-thresholds.json'
    target.parent.mkdir(exist_ok=True)
    temp=target.with_suffix('.tmp')
    temp.write_text(json.dumps(profile,indent=2),encoding='utf-8')
    temp.replace(target)
    # Verify that the application policy applies exactly the evaluated decisions.
    settings=Settings()
    policy=LiveThresholdPolicy(settings,target)
    window=AudioWindow(np.zeros(round(plan['window_seconds']*plan['capture_rate']),dtype=np.float32),
                       plan['capture_rate'],0,plan['window_seconds'])
    for i,name in enumerate(plan['models']):
        labels=[ClassLabel(**c) for c in native[i]]
        adapter=SimpleNamespace(name=name,labels=labels)
        decision=policy.decide(adapter,window)
        calibrated={c.mid for c,active in zip(labels,decision.calibrated) if active}
        if name in profile['models']:
            assert decision.profile_active and calibrated==set(profile['classes'])
            np.testing.assert_allclose(decision.thresholds[decision.calibrated],profile['models'][name]['threshold'],atol=1e-7)
        np.testing.assert_allclose(decision.thresholds[~decision.calibrated],.3,atol=1e-7)
        audit[name]['application_policy_verified']=True
    (OUT/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    write_report(plan,frozen,result,audit)
    print('Installed '+str(target),flush=True)
    print(json.dumps(audit,indent=2),flush=True)


def write_report(plan,frozen,result,audit):
    pct=lambda x:f'{100*x:.2f}%'
    n=len(plan['calibrated_indices'])
    lines=['# Пороги для коротких live-вікон', '',
           f"Протокол застосунку: **{plan['window_seconds']} с**, крок **{plan['hop_seconds']} с**, "
           f"capture PCM **{plan['capture_rate']} Hz**. Моно та ресемплінг виконано штатним DSP застосунку. "
           'Використано той самий `WindowBuffer` та незмінені адаптери FP32.', '',
           f"Валідація: **{plan['file_counts']['validation']} записів / {plan['window_counts']['validation']} вікон**. "
           f"Тест: **{plan['file_counts']['test']} записів / {plan['window_counts']['test']} вікон**. "
           f"Калібрована область: **{n} класів**, вибраних лише за підтримкою на валідації. "
           'Немає спільних YouTube ID або однакових SHA-256 аудіо між частинами.', '',
           '## Незалежний тест', '',
           'Precision/Recall/F1 — micro по каліброваних класах і всіх тестових вікнах. '
           'Один глобальний поріг на модель, максимум валідаційного micro-F1 на сітці 0..1 з кроком 0.001; '
           'при однаковому F1 вибирається вищий поріг. Пороги зафіксовано до інференсу тесту.', '',
           '| Модель | Режим порога | Поріг | Precision | Recall | F1 |', '|---|---|---:|---:|---:|---:|']
    for name,r in result['models'].items():
        for key,title in [('baseline_0.3','Ручний baseline'),('whole_clip','Раніше підібраний для повних кліпів'),('live','Live, вибраний на val')]:
            m=r['metrics'][key];v=m['micro']
            lines.append(f"| {name} | {title} | {m['threshold']:.3f} | {pct(v['precision'])} | {pct(v['recall'])} | {pct(v['f1'])} |")
    lines += ['', '| Модель | F1 macro baseline 0.3 | F1 macro live | mAP | Встановлено |', '|---|---:|---:|---:|---|']
    for name,r in result['models'].items():
        m=r['metrics']
        lines.append(f"| {name} | {pct(m['baseline_0.3']['macro']['f1'])} | {pct(m['live']['macro']['f1'])} | {pct(m['live']['mAP'])} | {'Так' if audit[name]['holdout_improved'] else 'Ні: немає покращення на holdout'} |")
    lines += ['', 'Обидва встановлені пороги покращують F1 відносно ручного 0.3. '
              'Перевага над раніше підібраними повнокліповими порогами не підтвердилася: '
              'на цьому holdout YAMNet при 0.09 має трохи вищий F1, ніж при валідаційному live-порозі; '
              'EfficientAT при 0.072 і live-порозі має майже однаковий F1. '
              'У профілі залишені значення, вибрані на незалежній live-валідації, '
              'без повторного підбору за тестом. Вони не оголошуються оптимальними для всіх джерел звуку.', '',
              'mAP не залежить від порога. Це вибір робочої точки Precision/Recall, а не калібрування ймовірностей.', '',
              'Для змішаної політики застосунку (новий поріг на перевірених MID, 0.3 на інших) '
              'також перевірено відсутність регресії micro-F1 на всій області часової розмітки:', '']
    for name,a in audit.items():
        lines.append(f"- {name}, усі {len(plan['classes'])} розмічених класів: "
                     f"{pct(a['all_annotated_classes_baseline']['micro']['f1'])} → "
                     f"{pct(a['all_annotated_classes_policy']['micro']['f1'])}.")
    lines += ['',
              '## Часова розмітка і область дії', '',
              '- Використано оригінальні Google AudioSet Strong TSV, не слабкі clip-level мітки дзеркала. '
              'Для кожного аудіо звірено унікальний original segment ID та всі часові межі подій із метаданими дзеркала.',
              '- Мітка вікна позитивна, якщо подія має ненульовий часовий перетин із його реальним PCM-контекстом. '
              'Мітки поширено на предків онтології. Це вимірювання присутності звуку в контексті, не точності моменту onset/offset.',
              f"- Початкова область — {len(plan['classes'])} спільних класів із повної train-розмітки та їхніх предків. "
              'Музичні деталі виключено: автори Strong не розмічали їх окремо. '
              f"Для встановлених {n} класів потрібно ≥3 різних валідаційних відео і ≥10 позитивних вікон. "
              'Область вибрано до перегляду оцінок і не підлаштовували за тестовою якістю.',
              '- Неповні хвостові вікна файлів виключено, оскільки вони не відповідають live-протоколу. '
              'У застосунку для них застосовується ручний поріг.',
              '- Використано всі рядки заздалегідь вибраного shard 00000 кожної частини дзеркала. '
              'Це відтворювана вибірка, не весь офіційний AudioSet test. '
              'Валідаційний train-пул міг входити в попереднє навчання моделей; він використаний лише для порога. '
              'Тест взято з оригінального evaluation-пулу. Вікна одного відео не перетинають val/test; '
              'вікна всередині запису корельовані, довірчі інтервали не оцінювалися.', '',
              '## Застосовано в програмі', '',
              f'- Профіль `profiles/live-thresholds.json`: {n} перевірених MID, окремий поріг для кожної моделі, '
              'SHA-256 ваг, протокол і хеші доказових результатів.',
              '- Для інших класів залишається окремий ручний поріг кожної моделі (за замовчуванням 0.3). '
              'Вони не називаються каліброваними. Якщо частота, контекст, крок або ваги не відповідають профілю, '
              'використовується ручний поріг для всіх класів.',
              '- Live Analysis за замовчуванням показує тільки результати вище відповідного порога. '
              'Якщо таких немає, написано `No event above threshold`. '
              '`Show below-threshold scores` відкриває сирі оцінки зі статусом; у Classes вони також збережені. '
              'Sigmoid-оцінки не змінюються й не обрізаються.',
              '- Settings → Audio вмикає live-профіль; вкладки YAMNet/EfficientAT дають окремі ручні пороги. '
              'Поріг офлайн Evaluation залишається окремим.', '',
              '## Перевірки та відтворення', '',
              '- SHA-256 Parquet відповідають LFS-ідентифікаторам зафіксованої ревізії; '
              'збережено хеші оригінальних TSV, онтології, аудіо, ваг і всіх оцінок.',
              '- Валідаційний максимум незалежно звірено прямим перебором усіх 1001 порога. '
              'Тестовий F1 перевірено прямим підрахунком TP/FP/FN. '
              'Реальний `LiveThresholdPolicy` звірено з установленими порогами та областю MID.', '',
              '```powershell', '.\\.venv\\Scripts\\python.exe -m pip install -r requirements-research.txt',
              '.\\.venv\\Scripts\\python.exe scripts/prepare_live_threshold_data.py',
              '.\\.venv\\Scripts\\python.exe scripts/live_threshold_study.py',
              '.\\.venv\\Scripts\\python.exe scripts/install_live_thresholds.py', '```', '',
              '- [План і MID](../reports/live-thresholds/plan.json)',
              '- [Часові події та аудіоманіфест](../reports/live-thresholds/dataset.json)',
              '- [Зафіксовані пороги](../reports/live-thresholds/frozen-thresholds.json)',
              '- [Тестові метрики](../reports/live-thresholds/results.json)',
              '- [Незалежна перевірка](../reports/live-thresholds/audit.json)',
              '- [Установлений профіль](../profiles/live-thresholds.json)', '',
              'Джерела: [оригінальний AudioSet Strong](https://research.google.com/audioset/download_strong.html), '
              '[незмінна ревізія аудіодзеркала](https://huggingface.co/datasets/enyoukai/AudioSet-Strong/tree/e73e1318430f2ce3fce12cfd26229b0be203642e).', '']
    (ROOT/'docs/live-thresholds.md').write_text('\n'.join(lines),encoding='utf-8')


if __name__=='__main__':main()
