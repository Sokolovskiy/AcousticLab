"""Verify protected bytes and publish compact evidence for the completed pilot."""
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.drone_multicopter_20261213.core import CONFIG, LAB, digest, save, validate, windows


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main(name):
    run = LAB / "runs" / name
    result = read(run / "results.json")
    records = read(LAB / "manifest.json")
    validate(records)
    before = read(LAB / "protected-before.json")
    changed = [p for p, checksum in before.items() if not (ROOT / p).is_file() or digest(ROOT / p) != checksum]
    save(LAB / "preservation-verification.json", dict(checked=len(before), changed=changed, passed=not changed))
    if changed:
        raise RuntimeError(f"Protected files changed: {changed}")
    inventory = []
    for path in sorted(LAB.rglob("*")):
        if not path.is_file() or any(part in ("__pycache__", ".pytest_cache", "ranges") for part in path.parts):
            continue
        if path.suffix in (".wav", ".zip", ".npz", ".npy", ".tflite", ".parquet"):
            inventory.append(dict(path=path.relative_to(ROOT).as_posix(), bytes=path.stat().st_size,
                                  sha256=digest(path), backup_status="not_confirmed",
                                  purpose="Quarantined review material" if "review" in path.parts else "Research audio/model/features evidence",
                                  restoration="Pinned acquisition URL/archive member and SHA256 in source/manifest; derived artifacts require exact inputs, environment and code; byte-identical model rebuild not guaranteed"))
    save(LAB / "excluded-artifacts.json", inventory)
    audit = read(LAB / "data-audit.json")
    candidates = read(run / "candidates.json")
    baseline = read(run / "baseline.json")["validation"]
    queue = read(LAB / "fpv-review-queue.json")
    failures = read(LAB / "acquisition-progress.json")["failures"]
    counts = Counter((r["split"], w["label"]) for r in records for w in windows(r))
    def percent(value):
        return f"{100*value:.2f}%" if value is not None else "не визначено"
    def number(value):
        return f"{value:.3f}" if value is not None else "не визначено"
    lines = ["# Drone: пілот покращення для електричних мультикоптерів", "",
        "## Статус", "",
        f"Початковий HEAD: `{read(LAB / 'initial-state.json')['head']}`. Робоче дерево на початку було чистим.",
        f"Результат: **{result['status']}**. Робочі моделі, конфігурації застосунку та реєстр не змінено. "
        "Наявний Final Holdout не використовувався. Попередні дослідження не перезаписувалися.", "",
        "Причини неприймання / обмеження:", ""]
    translations = {
        "No new independent closed test with both labels; pilot only": "Немає нового незалежного закритого test з обома мітками; результат лише пілотний.",
        "FPV coverage is not verified": "Покриття FPV ще не підтверджено; архів із неповним походженням і ліцензіями залишено в карантині.",
        "No FP32 candidate improved validation recall under the false-alarm constraints": "Жоден FP32-кандидат не підвищив validation recall у межах обмежень на хибні тривоги.",
    }
    for reason in result["reasons"]:
        if reason.startswith("Verified negative-family coverage missing: "):
            reason = "Не підтверджено покриття потрібних типів негативів: " + reason.split(": ", 1)[1] + "."
        lines.append("- " + translations.get(reason, reason))
    lines += ["", "## Корпус і походження", "",
        f"Фактично: **{audit['recordings']} записів, {audit['groups']} груп, {audit['seconds']/60:.2f} хв**. "
        f"Повторно використано {audit['old_records_audited']} перевірених за джерельним протоколом записів попереднього пілота. "
        "Вони позначені previously_reviewed і не допускаються до test.", "",
        "Нові джерела: [16-channel DJI Flip corpus](https://zenodo.org/records/23613504), CC BY 4.0; "
        "базове джерело позитивів — [DDL](https://zenodo.org/records/6459183), CC BY 4.0. "
        "Для нового корпусу використано лише канал 0 і перші 30 с реальних WAV; це один мікрофон, не усереднення 16 каналів. "
        "Контрольовані фізичні перезаписи через гучномовець відображено окремим джерелом; штучні мікси не створювалися.", "",
        "Вибір зафіксовано в acquisition-selection.json до інференсу: польові негативи, найближчий/найдальший позитив на acquisition batch "
        "і один контрольований перезапис на категорію. Метадані WAV і SHA-256 публікатора перевірено. "
        f"Невдалих завантажень: {len(failures)}; вони перелічені в acquisition-progress.json і не оголошені використаними.", "",
        "Джерельна мітка/контрольований протокол не є незалежним експертним підтвердженням чутності. "
        "Самостійного людського прослуховування не виконано. Невизначені мітки не перетворюються на негативи. "
        "Збережено старі ліцензійні обмеження DADS: mixed-source research-only, індивідуальна атрибуція не відновлена; "
        "право комерційного розповсюдження кандидата не встановлене.", "",
        "| Split | Записів | Груп | Позитивних вікон | Негативних вікон |",
        "|---|---:|---:|---:|---:|"]
    for split in ("train", "validation", "test"):
        lines.append(f"| {split} | {audit['splits'].get(split,0)} | {audit['split_groups'][split]} | {counts[split,1]} | {counts[split,0]} |")
    lines += ["", "Групи об’єднано до нарізання за сесіями, master recordings, SHA-256 файлів і decoded PCM. "
        "Невідомі DADS-негативи об’єднані; недатовані історичні сесії нового корпусу не вважаються незалежним test. "
        "Схожі невідомі перевикладення не виключені з абсолютною певністю. Ціль 70/15/15 не виправдовує розрив груп.", "",
        "Підтверджені за джерельним протоколом сімейства негативів: " + ", ".join(audit["verified_negative_families"]) + ".",
        "Прогалини: " + ", ".join(audit["missing_negative_families"]) + ". "
        "Загальна no-drone мітка DADS не використана для вигаданого покриття цих сімейств.", "",
        "Для перевірки відсутніх негативів підготовлено negative-review-queue.json: лише вже оцінені Development/Validation, "
        "невідомі мітки Drone, без автоматичного включення до навчання. Підтип Diesel у цій черзі не знайдено. "
        "Відсутність мультикоптера має бути явно перевірена прослуховуванням.", "",
        f"FPV-кандидат: revision `{queue.get('revision','unavailable')}`, "
        f"{queue.get('source_groups','невідомо')} вихідних груп, {len(queue.get('members',[]))} фрагментів. "
        "Кількість фрагментів не є кількістю незалежних польотів. README містить незаповнені поля й застереження про сторонні права. "
        "Приклади для прослуховування та SHA-256 — fpv-review-queue.json; навчання й оцінювання їх не використовують.", "",
        "## Навчання та оцінювання", "",
        "Заморожено backbone, BatchNorm і перші 521 колонку. Навчено лише 1024 ваги й bias Drone, індекс 521 / custom:drone. "
        "LogisticRegression: L2, balanced, lbfgs, max_iter=2000, tol=1e-8, seed=20261213, C=0.01/0.1/1. "
        "Ваги вирівнюють сумарний внесок груп, а всередині груп — записів. Аугментації відсутні.", "",
        "Window 0,975 с; hop 0,5 с; незмінний production frontend 16 kHz / 96×64 / internal hop48. "
        "За native 44,1 kHz production створює два mel-патчі: інференс усереднює sigmoid-score патчів. "
        "Для навчання усереднюються embeddings вікна; це явно зафіксоване наближення, не зміна production preprocessing.", "",
        "Поріг обирається лише на validation: найбільший window recall за false alarms/hour і частки негативних вікон "
        "не вище baseline. Додаткова умова на частку негативних вікон захищає від виродженого рішення з однією довгою тривогою. "
        "Перебираються всі унікальні score; кількість подій не є монотонною функцією порога. "
        "Нічиї: менше хибних тривог, менший C, вищий поріг усередині кандидата.", "",
        "| FP32 | Поріг | Recall вікон | Precision | Хибних подій | FA/год | Частка негативних вікон | Max error старих 521 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| Baseline | {baseline['threshold']:.6f} | {percent(baseline['recall'])} | {percent(baseline['precision'])} | {baseline['false_alarms']} | {number(baseline['false_alarms_per_hour'])} | {percent(baseline['negative_window_rate'])} | — |"]
    for item in candidates:
        stats = item["validation"]
        if stats:
            lines.append(f"| C={item['C']} | {stats['threshold']:.6f} | {percent(stats['recall'])} | {percent(stats['precision'])} | {stats['false_alarms']} | {number(stats['false_alarms_per_hour'])} | {percent(stats['negative_window_rate'])} | {item['old_outputs_max_abs_error']:.3g} |")
    lines += ["", f"Негативна exposure validation: {baseline['negative_seconds']:.3f} с. "
        "FA/год нормовано на об’єднання повних оцінених вікон; невідомі ділянки й неоцінені хвости не додають часу. "
        "Тривога — послідовні позитивні рішення з кроком 0,5 с всередині одного підтвердженого інтервалу. Згладжування не застосовано.", "",
        "Затримка — кінець першого позитивного вікна мінус початок позитивного анотованого інтервалу. "
        "Для обрізаних фрагментів це затримка від початку доступної ділянки, а не виміряна затримка від фізичної появи дрона. "
        "Пропуски обліковано окремо, не як нульову затримку.", ""]
    if (run / "validation.json").exists():
        summary = read(run / "validation.json")
        uncertainty = summary["paired_group_uncertainty"]
        lines += [f"Вибрано C={result['selected_C']}. Вибір і поріг зафіксовані у frozen.json перед будь-яким test access. "
                  "Результати за старим порогом, групами й сімействами, PR-крива та 2000 парних bootstrap-реплік — у run-пакеті.", "",
                  f"95% bootstrap CI різниць за {uncertainty['groups']} validation-групами: " +
                  "; ".join(f"{k}: {v['ci95']} ({v['valid_replicates']} визначених реплік)" for k,v in uncertainty['intervals'].items()) + ". "
                  "Це опис невизначеності на вибірці відбору, не незалежне підтвердження покращення; мало груп і короткі негативи обмежують висновки.", ""]
        lines += [f"Validation AP: baseline {baseline['average_precision']:.6f}, кандидат {summary['candidate']['average_precision']:.6f}. "
                  "Поріг також змінився: порівняння робочих точок відображає разом нові ваги й validation-вибір порога; "
                  "воно не ізолює внесок лише доданих даних.", ""]
    lines += ["За незмінного старого порога 0,781:", "",
              "| Кандидат | Recall вікон | Хибних подій | FA/год |", "|---|---:|---:|---:|"]
    for item in candidates:
        stats = item["old_threshold_validation"]
        lines.append(f"| C={item['C']} | {percent(stats['recall'])} | {stats['false_alarms']} | {number(stats['false_alarms_per_hour'])} |")
    lines += ["", "Абсолютна повнота вибраного кандидата все ще низька, а частота хибних тривог висока. "
              "Зростання recall на validation не є доказом готового детектора.", ""]
    lines += ["## Формати та відтворення", "",
        "FP16, PTQ INT8, INT16×8 та QAT-trained INT8 для цього кандидата не перевірялися: "
        "перехід до них за планом залежить від успішного FP32 та незалежного test. Попередні INT8-регресії не вважаються виправленими. "
        "Жоден кандидат не підключено до застосунку; offline research evaluator працює окремо від desktop registry.", "",
        "Для нового запуску використати нове ім’я:", "", "```powershell",
        ".venv/Scripts/python.exe -X utf8 research/drone_multicopter_20261213/verify_reserved.py",
        f".venv/Scripts/python.exe -X utf8 research/drone_multicopter_20261213/run.py --run-name another-run",
        ".venv/Scripts/python.exe -m pytest tests research/drone_multicopter_20261213/test_drone_multicopter.py -q",
        "```", "",
        "Завершені/frozen runs не перезаписуються. Повторне навчання потребує точних інвентаризованих локальних assets. "
        "prepare.py призначений для первинного acquisition і відмовляється перезаписувати готовий manifest; для нового корпусу потрібен окремий експеримент. "
        "Початкові невдалі network/test спроби залишені в логах; перевірки не обходилися.", "",
        f"Перевірено незмінність **{len(before)} захищених файлів**, розбіжностей **0**. "
        "Залежності — initial-state.json; exact model/data/code locks — runs/.../input-lock.json. "
        "Великі аудіо, моделі, кеші й масиви виключені з Git; їхні шляхи, SHA-256, призначення та відновлення — excluded-artifacts.json. "
        "Незалежна резервна копія не підтверджена.", "",
        "Точні навчальні версії семи Python-файлів з input-lock.json збережено у runs/pilot-01/source-snapshot/*.py.txt "
        "з незмінними SHA-256. Поточний finalize.py доповнює звіт після навчання й не впливає на отримані кандидати.", "",
        "Окремий reserved-exclusion-check.json підтверджує відсутність відомого збігу file SHA-256 і FSD50K replay ancestry "
        "із зарезервованим корпусом. Для цього використано лише ідентифікаційні метадані; аудіо Holdout і його мітки не використовувалися. "
        "Анонімні джерела та невідомі неточні дублікати залишаються обмеженням. Апаратного вимірювання ESP32-S3 не виконано.", "",
        "Наступний необхідний крок: завершити перевірку прав і міток FPV, додати відсутні складні негативи та "
        "нові простежувані незалежні сесії з обома мітками. Без цього позитивна validation-різниця не доводить узагальнення.", ""]
    import xml.etree.ElementTree as ET
    tests = ET.parse(LAB / "tests-final.xml").getroot().find("testsuite")
    lines += ["## Перевірки", "",
              f"pytest: **{tests.attrib['tests']} tests**, failures={tests.attrib['failures']}, errors={tests.attrib['errors']}, "
              f"skipped={tests.attrib['skipped']}. Повний журнал — regression-tests-final.txt; JUnit — tests-final.xml. "
              "Перевірено source-group isolation, unknown/unverified intervals, часові події, union exposure, "
              "latency/censored misses, вичерпний threshold sweep, paired bootstrap, production preprocessing "
              "для 16/44,1/48/96 kHz і відмову HTTP reader від повного архіву замість Range. "
              "pip check — dependency-check.txt.", ""]
    (LAB / "REPORT.uk.md").write_text("\n".join(lines), encoding="utf-8")
    hashes = {p.relative_to(LAB).as_posix(): digest(p) for p in sorted(LAB.rglob("*"))
              if p.is_file() and p.name != "SHA256.json" and not any(part in ("data", "__pycache__", ".pytest_cache") for part in p.relative_to(LAB).parts)
              and p.suffix not in (".npz", ".npy", ".tflite", ".h5", ".log")}
    save(LAB / "SHA256.json", hashes)
    print("Protected files unchanged:", len(before), "inventoried artifacts:", len(inventory))


if __name__ == "__main__":
    main(sys.argv[1])
