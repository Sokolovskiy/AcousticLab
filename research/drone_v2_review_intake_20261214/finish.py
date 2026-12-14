"""Verify unchanged parents and publish the separate Ukrainian intake report."""
import json
import sys
from pathlib import Path
from xml.etree import ElementTree

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from research.drone_v2_review_intake_20261214.intake import GUI, PARENT, read, save, sha


def main():
    if (HERE/'REPORT.uk.md').exists():
        raise FileExistsError('Completed report must not be overwritten')
    initial = read(HERE/'initial-state.json')
    parent_hashes = read(PARENT/'SHA256.json')
    differences = [name for name,value in parent_hashes.items() if sha(PARENT/name)!=value]
    protected_changes = [name for name,value in initial['protected'].items() if sha(ROOT/name)!=value]
    if differences or protected_changes:
        raise ValueError('Previous experiment or production assets changed')
    if sha(GUI/'local-review/default/development-reviews.json') != initial['source_review_sha256']:
        raise ValueError('Live human decisions changed after the intake snapshot')
    suite = ElementTree.parse(HERE/'tests.xml').getroot().find('testsuite').attrib
    if any(int(suite[key]) for key in ('failures','errors','skipped')):
        raise ValueError('All relevant checks must pass without skips')
    overlay = read(HERE/'human-overlay.json')['records']
    summary = read(HERE/'review-summary.json')
    video = next(r for r in overlay if r['record_id']=='youtube:QO91wfmHPMo')
    intervals = '\n'.join(f"| {i['start']:g} | {i['end']:g} | Positive |" for i in video['intervals'])
    save(HERE/'verification.json',dict(parent_files_checked=len(parent_hashes),parent_differences=differences,
        protected_differences=protected_changes,source_snapshot_matches_live=True,
        tests=int(suite['tests']),failures=0,errors=0,skipped=0,
        training_performed=False,production_changed=False,existing_final_holdout_accessed=False))
    text = f'''# Приймання людської розмітки Drone v2

Початковий HEAD: `{initial['head']}`; робоче дерево було чистим.
Прийнято **4/4 reviewed**: три Negative та один Positive для `custom:drone`, індекс 521.
Це окремий overlay і development-доповнення. Завершений корпус v2, його splits,
пороги, кандидати та висновок `not_accepted` не змінено. Навчання й інференс моделей
не виконувалися; робочу модель не замінено. Final Holdout не використовувався.

## Перевірена людська розмітка

Перевірено manifest/class-map hashes, відповідність усій черзі, ідентичність
вихідного й прослуханого аудіо за SHA-256, 522 стани, scope `[521]`, статус,
наявність автора, часової мітки із часовим поясом, декларацію повного прослуховування,
межі подій і відсутність перекриття. Це перевірка збережених рішень людини,
а не незалежне прослуховування агентом.

Три Negative: `fsd50k-dev:423606`, `fsd50k-dev:241756`, `fsd50k-dev:332850`.
Сумарний підтверджений clip-wide Negative — **{summary['negative_seconds']:.6f} с**.
Для третього запису окремий Negative-інтервал закінчується на 10,509 с, тоді як
кліп триває 17,52 с. Повний негативний інтервал випливає з явного clip-wide
Negative разом із `full_clip_listened=true`, як визначено чинним протоколом GUI;
первинне рішення збережено побітово в приватному snapshot.

Оцінка фонового сімейства в усіх трьох — **Unknown**. Наявність дизеля в назві
чи первинному описі не є людським підтвердженням чутності дизеля. Усі інші
521 категорія залишаються Unknown; support сімейства diesel не оголошується перевіреним.

## Повний DJI-ролик

Людські підтверджені Drone-інтервали, разом **{summary['positive_seconds']:.3f} с**:

| Початок, с | Кінець, с | Стан |
|---|---|---|
{intervals}

Решта **{69.07936507936508-summary['positive_seconds']:.6f} с** лишається Unknown,
зокрема проміжки між подіями та хвіст. Нерозмічений час не стає Negative.
Окремих мовленнєвих інтервалів або коментарів немає, тому стан мовлення — Unknown;
відсутність мовлення не встановлюється. Розмітка стосується Drone, а не перевірки
конкретної моделі апарата. Попередні візуальні підписи зберігаються в незмінному
`research/drone_multicopter_v2_20261214/videos.json`.

Увесь ролик залишається однією development-групою `youtube:QO91wfmHPMo`.
Перші 30 с використовувалися в baseline; чотири часові інтервали не утворюють
чотири незалежні сесії. Права на навчання не встановлено: **карантин збережено**,
до навчання й незалежного test запис не допущено. Людська чутність не надає ліцензії.

## Development-доповнення та ліцензії

`development-delta.json` містить три негативи зі схемою чинного pipeline,
SHA-256, інтервалами, джерельними URLs, атрибуцією, попереднім використанням
та префіксами джерела. Два записи ElGeorgia об’єднано за спільним автором:
усього **дві консервативні групи**, а не три доведені незалежні сесії.
Вони мають `split=review`, `prospective_split=development_only`; до чинного
навчального manifest не додані й незалежним test бути не можуть.
Перед наступним навчанням потрібні загальна перевірка дублікатів/походження та новий split freeze.

Для 423606 збережено розбіжність: архівна ліцензія FSD50K BY 3.0, первинна
перевірка сторінки — BY-NC 4.0. У доповненні застосовано **CC BY-NC 4.0**,
лише внутрішнє некомерційне дослідження; архівна атрибуція збережена.
Ім’я автора в старих метаданих і на перевіреній сторінці може відрізнятися;
це не вважається доказом зміни правовласника. 241756 і 332850 — CC0.
Права й обмеження успадковано з окремої перевірки
`research/drone_multicopter_v2_20261214/source-decisions.json`; нового правового дозволу не припускаємо.

## Артефакти та перевірки

- `human-overlay.json` — знеособлений scope `[521]`, стани й інтервали;
- `video-development-annotation.json` — один development master із часовою розміткою;
- `development-delta.json` — майбутнє development-доповнення, без автоматичного навчання;
- `private/source-review.json` — точні приватні рішення з автором; до Git не входять;
- `excluded-artifacts.json` — аудіо/приватні snapshot, SHA-256, відновлення та статус backup;
- `environment.json`, `input-lock.json`, `SHA256.json` — версії залежностей, вхідний lock і хеші.

**{suite['tests']} тестів пройшли**, failures=0, errors=0, skipped=0.
Перевірено неповні черги, scope, часові межі й timezone, Unknown, карантин,
clip-wide Negative, збереження обмежень ліцензії, development-only, групування,
чинний GUI та Windows-кеш. Журнали — `tests.txt`, `tests.xml`.
Перевірено незмінність **{len(parent_hashes)} файлів** попереднього пакета,
робочого registry/FP32 та завершених manifest/results: розбіжностей немає.
Початкова помилка збору тестів через однакові назви модулів збережена в
`tests-attempt-01.*`; новий тест отримав унікальну назву, перевірки не обходилися.
Незалежна резервна копія виключених артефактів **не підтверджена**.

Наступний етап — ліцензійно підтверджені FPV та нові незалежні сесії з обома мітками,
з резервуванням нового закритого test до вибору моделей. Цей intake сам по собі
не змінює негативного висновку FP32-пілота й не є підставою переходити до INT8.
'''
    with (HERE/'REPORT.uk.md').open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(text)
    save(HERE/'input-lock.json',dict(source_review_sha256=initial['source_review_sha256'],
        source_manifest_sha256=sha(GUI/'development-manifest.json'),
        class_map_sha256=sha(GUI/'class-mapping.json'),parent_sha_manifest_sha256=sha(PARENT/'SHA256.json'),
        code_sha256={p.name:sha(p) for p in HERE.glob('*.py')},
        imported_code_sha256={name:sha(ROOT/name) for name in (
            'research/drone_review_intake_20261213/intake.py','research/drone_manual_review_20261213/review.py',
            'research/drone_multicopter_v2_20261214/prepare.py','research/drone_only_v3/prepare_public_data.py')}))
    assets=read(HERE/'excluded-artifacts.json')
    for path in (HERE/'private').glob('*'):
        if path.name!='source-review.json':
            assets.append(dict(path=path.relative_to(ROOT).as_posix(),bytes=path.stat().st_size,sha256=sha(path),
                purpose='Intermediate intake identity normalization evidence',
                restore='Retain exact local bytes; final canonical identities are in development-delta.json',
                backup_status='Independent backup not confirmed'))
    # This inventory is completed before the intake is committed or published.
    with (HERE/'excluded-artifacts.json').open('w',encoding='utf-8',newline='\n') as stream:
        json.dump(assets,stream,indent=2,ensure_ascii=False)
        stream.write('\n')
    save(HERE/'SHA256.json',{p.relative_to(HERE).as_posix():sha(p) for p in HERE.rglob('*')
        if p.is_file() and 'private' not in p.parts and '__pycache__' not in p.parts and p.name!='SHA256.json'})


if __name__ == '__main__':
    main()
