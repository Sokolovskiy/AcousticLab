"""Render measured training results in Ukrainian without inventing missing validation or test evidence."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from research.drone_only_v3.protocol import LAB, digest, write_json


def number(value):
    return "немає даних" if value is None else f"{value:.6f}"


def report(run_name):
    directory = LAB / "runs" / run_name
    result = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    records = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    prefix = directory.relative_to(ROOT).as_posix()
    lines = ["# Перенавчання лише колонки Drone — публічні дані", "",
        "Дата: 12 грудня 2026 року. Ізольований експеримент `" + run_name + "`.", "",
        "## Результат", "",
        ("Кандидат пройшов визначені перевірки." if result["accepted"] else
         "**Нову модель не прийнято й не підключено до застосунку.** Навчання виконано; створено окремі кандидати. Проходження навчання не прирівнюється до підтвердженого поліпшення."), ""]
    for reason in result["reasons"]:
        translated = {
            "No candidate passed both old-class preservation and validation eligibility":
                "Жоден кандидат не пройшов одночасно перевірки збереження інших категорій і придатності на validation.",
            "No verified session-independent final test with both labels is available":
                "Немає підтвердженого незалежного за сесіями фінального тесту з обома мітками.",
            "Application regression test suite failed": "Регресійні перевірки застосунку не пройдено."
        }.get(reason, reason)
        if reason.startswith("Required negative families not independently annotated: "):
            translated = "Немає окремо підтвердженої розмітки потрібних підтипів негативів: " + ", ".join(result["missing_negative_families"]) + "."
        lines.append("- " + translated)
    lines.append("")
    for precision in ("fp32", "int8"):
        baseline = result["baseline_metrics"][precision].get("validation")
        values = [c["metrics"][precision]["validation"]["fp"] for c in result["candidates"]
                  if "validation" in c.get("metrics", {}).get(precision, {})]
        if baseline and values:
            lines.append(f"На {baseline['negatives']} негативних validation-вікнах {precision.upper()} має "
                         f"{baseline['fp']} перевищення робочого порога в чинній моделі та {min(values)}–{max(values)} у кандидатів.")
    lines += ["", "Зменшення частки негативних score ≥0,5 саме по собі не означає зменшення помилок за незмінним робочим порогом. Цей експеримент проблему false positive не усунув."]
    lines += ["", "## Дані й розмітка", "",
        f"Підготовлено **{len(records)} записів / {sum(r['duration'] for r in records):.3f} с**. "
        f"Груп джерел після консервативного об’єднання: **{result['split']['groups']}**.", "",
        "| Джерело | Split | Записів |", "|---|---|---:|"]
    for (source, split), count in sorted(Counter((r["source"], r["split"]) for r in records).items()):
        lines.append(f"| {source} | {split} | {count} |")
    lines += ["",
        "- DDL: реальні польові MINI/PRO4, висота й відстань щонайменше 10 м за метаданими автора; по 50 послідовних 100-мс кадрів. Початкові 8 каналів збережені; mono/resample виконує чинний preprocessing. Усі польоти одного дня об’єднано, щоб не рознести можливий спільний вміст між split.",
        "- DroneAudioSet: три контрольовані source-only записи з room1, перші 30 с; відсутність працюючого дрона випливає з протоколу збирання. Канали збережені. Усі три залишаються в одній групі.",
        "- DADS: усі придатні рядки з явною міткою `0 = no drone` першої row group зафіксованого parquet, максимум 30 с кожного. Це опублікована бінарна мітка, а не висновок із відсутності категорії. Оригінальні сесії та конкретні підтипи звуків за анонімними іменами не відновлено; весь піднабір залишається однією development-групою.",
        "- Самостійне експертне прослуховування не проводилося. Достовірність міток обмежена протоколом/анотацією публікаторів; невизначені авторські мітки не видаються за незалежну перевірку.",
        "- Подкасти, дизель та інші запитані підтипи не оголошуються покритими лише на підставі загальної мітки no-drone. Відсутні перевірені підтипи наведено у results.json.",
        "- Один DDL-фрагмент із невідповідною довжиною кадру виключено; точний запис і причина — у `sources/ddl_exclusions.json`.", "",
        "Наявні старі пілотні записи, ESC-50 та попередньо переглянуті AudioSet-приклади використовуються лише як контроль збереження старих виходів. Їхні мітки не додаються до навчання.", "",
        "Через чотири великі групи й невідновлені сесії не створювався штучний незалежний test із випадкових фрагментів. Пропорцію 70/15/15 не заявлено досягнутою: фактичні train/validation наведені вище, test відсутній. Це свідоме обмеження оцінювання, а не підтвердження якості на нових сесіях.", "",
        "## Навчання", "",
        "Навчено лише 1024 коефіцієнти й один intercept logistic regression для індексу 521 / `custom:drone`. Backbone, BatchNorm, kernel/bias початкових 521 колонок побітово збережені в FP32-моделі до експорту. Новий sigmoid Dense має ті самі 522 виходи й ту саму архітектуру. Оптимізатор Keras не використовувався.", "",
        "Вікно 0,975 с / крок 0,5 с, лише повні вікна всередині підтверджених інтервалів. Embedding — 1024 ознаки. L2, `balanced`, `lbfgs`, max_iter=2000, tol=1e-8, seed=20261211. Вага вікна обернена кількості вікон його запису й нормована до середнього 1; тому тривалі записи не домінують лише кількістю вікон.", "",
        "Пороги незмінні: FP32=0,781; INT8=0,768. Жодного постфактум масштабування score, повторного sigmoid або пригнічення Drone немає. Score залишається некаліброваною оцінкою.", "",
        "## Порівняння на validation", "",
        "Наведено короткі вікна; вони перекриваються й не є незалежними подіями. Validation використовується для development-відбору. Це не фінальний test і не оцінка false alarms/hour.", "",
        "| Модель | Precision | TP / FN | FP / TN | Recall | Частка негативів ≥ порога | Частка негативів ≥0,5 | AP |",
        "|---|---|---|---|---:|---:|---:|---:|"]
    def metric_row(name, precision, value):
        lines.append(f"| {name} | {precision.upper()} | {value['tp']} / {value['fn']} | {value['fp']} / {value['tn']} | "
            f"{number(value['recall'])} | {number(value['negative_rate'])} | {number(value['negative_rate_ge_05'])} | {number(value['ap'])} |")
    for p, splits in result["baseline_metrics"].items():
        if "validation" in splits:
            metric_row("Чинна", p, splits["validation"])
    for candidate in result["candidates"]:
        for p, splits in candidate.get("metrics", {}).items():
            if "validation" in splits:
                metric_row(f"C={candidate['C']:g}", p, splits["validation"])
    lines += ["", "## Збереження інших 521 категорій", "",
        "| C | FP32 max abs error | INT8 різних старих оцінок | Статичний INT8 аудит | Пройдено всі перевірки збереження |",
        "|---:|---:|---:|---|---|"]
    for candidate in result["candidates"]:
        if "preservation" not in candidate:
            lines.append(f"| {candidate['C']:g} | експорт не завершено | — | — | ні |")
            continue
        p = candidate["preservation"]
        lines.append(f"| {candidate['C']:g} | {p['fp32_old_outputs_max_abs_error']:.9g} | {p['int8_old_output_mismatches']} | "
                     f"{'так' if p['integer_graph']['passed'] else 'ні'} | {'так' if candidate['preservation_passed'] else 'ні'} |")
    lines += ["",
        "Перевірка включає навчальні/валідаційні вікна й контрольний корпус усіх патчів вибраних наявних лабораторних записів (точний список у controls.json). FP32 допуск — 1e-5; INT8 вимагає точного збігу старих оцінок. Додатково порівнюються квантизовані константи, початкові 521 рядок FC, bias, scales, zero points і оператори. Відхилений INT8 не виправляється підміною тензорів або зміною recipe.", "",
        "Наявний CLE/PTQ-рецепт викликається без змін; representative dataset і observer отримують лише train-вікна. CLE залежить і від нової колонки, а PTQ — від representative dataset. Тому заморожені початкові FP32-ваги не гарантують незмінних початкових INT8-виходів; саме для цього застосовується окрема заборона приймання.", "",
        f"Захищених початкових файлів перевірено: **{result['protected_files']}**, змінених: **{len(result['protected_files_changed'])}**. Чинний bundle, default застосунку, preprocessing та pipeline не змінені.", "",
        "## Артефакти й відтворення", "",
        f"- [Результат і причини неприймання]({prefix}/results.json).",
        f"- [Manifest із часовими інтервалами, SHA256 та split]({prefix}/manifest.json).",
        f"- [Вікна]({prefix}/windows.json), [sample weights]({prefix}/training_sample_weights.npy), [контрольний корпус]({prefix}/controls.json).",
        f"- [Оцінки baseline]({prefix}/baseline_metrics.json), [усі кандидати]({prefix}/candidates.json).",
        f"- Кандидатні bundles: `{prefix}/candidates/C-0.01`, `C-0.1`, `C-1`; FP32/INT8, незмінна карта522, колонка Drone й метадані.",
        f"- [Регресійні тести]({prefix}/regression-tests.log), [JUnit]({prefix}/regression-tests.xml).", "",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe -B research/drone_only_v3/prepare_public_data.py",
        ".\\.venv\\Scripts\\python.exe -B research/drone_only_v3/train.py --run-name another-new-run",
        ".\\.venv\\Scripts\\python.exe -B research/drone_only_v3/write_report.py --run-name another-new-run",
        "```", "",
        "Ім’я запуску має бути новим; наявні runs не перезаписуються. Програма не просуває кандидата в застосунок автоматично. Приймання потребує проходження обох precision, збереження 521 виходу, незалежного test, покриття негативних підтипів і регресійних тестів. Після вибору за validation конфігурація фіксується до інференсу test; якщо вибору немає, test не відкривається.", "",
        "Поточний результат не підтверджує виконання всіх критеріїв приймання. Для продовження потрібні незалежні сесії з обома мітками й простежувані складні негативи; за чинних обмежень відхилений INT8 не можна підключати навіть за поліпшення Drone.", "",
        "## Публічні джерела", "",
        "- [DDL, Zenodo 6459183, CC-BY-4.0](https://zenodo.org/records/6459183): використано лише реальні польові кадри; локально збережено опис та список витягнутих archive members із CRC32. Весь 12,6 GB архів не завантажувався.",
        "- [DroneAudioSet](https://huggingface.co/datasets/ahlab-drone-project/DroneAudioSet), revision `e794007062e2d2ad29262a5795b60d09f2b345c4`; [первинна стаття, Table 2](https://proceedings.neurips.cc/paper_files/paper/2025/file/adececbc73a58724db0f3c0d5c77f338-Paper-Datasets_and_Benchmarks_Track.pdf).",
        "- [DADS](https://huggingface.co/datasets/geronimobasso/drone-audio-detection-samples), revision `981b832c35b45a57518c989f0f79101adb4ae91f`: використано лише явні негативи, без позитивів із інших обмежувальних корпусів. Ліцензії оригінальних джерел змішані; цей експеримент не надає дозволу на комерційне розповсюдження даних або кандидата.",
        "- Точні provenance, dataset cards, обмеження джерел і SHA256 — у `research/drone_only_v3/sources/`.", ""]
    text = "\n".join(lines)
    (directory / "REPORT.md").write_text(text.replace(prefix + "/", ""), encoding="utf-8")
    (ROOT / "DRONE_RETRAINING_REPORT.md").write_text(text, encoding="utf-8")
    write_json(directory / "implementation_hashes_after_run.json", {
        p.name: digest(p) for p in LAB.glob("*.py")})
    print("Written DRONE_RETRAINING_REPORT.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    if Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        parser.error("Run name must be one safe directory component")
    report(args.run_name)
