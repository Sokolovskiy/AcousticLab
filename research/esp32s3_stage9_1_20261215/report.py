"""Render measured comparison rows and local listening links in Ukrainian."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    rows = json.loads((HERE/'results/comparison.json').read_text())
    text = '''# Stage 9.1 — цифрове підсилення та Limiter

Дата: 2026-12-15. Початковий HEAD: `bf87cc914ecac27a6538a31c16c47212687f7064`.
Робоче дерево на початку було чистим. Усе виконано локально на ПК.

## Висновки

Для наявного запису мовлення **Fixed ×8** є початковим кандидатом для
прослуховування: peak −1,70 dBFS, RMS −31,37 dBFS, clipping 0, фактичний gain ×8.
Це найбільший перевірений fixed gain без цифрового кліпінгу саме на цьому записі;
запас 1,70 dB не гарантує захисту від сильніших майбутніх звуків.
Fixed ×16 уже насичує 45 відліків (0,028125%); ×64 — 875 (0,546875%).

**Gain + Limiter ×16** для мовлення: peak −18,06 dBFS, RMS −31,82 dBFS,
clipping 0, фактичний RMS gain ×7,60; limiter активний 57,8% часу.
Він пригнічує сильний імпульс біля 1,46 с, дозволяючи підсилити тихіші ділянки.
×32 і ×64 дають побайтово однакові WAV для мовлення: RMS −31,00 dBFS,
фактичний gain ×8,35, активність 100%. Для цього запису ×64 користі понад ×32
не дає. Те саме спостерігається для automatic-10s; для інших записів — ні.

У всіх 28 варіантах з limiter saturation відсутня; peak не перевищує поріг
−18,0618 dBFS. Такий поріг успадкований від STM32-принципу й суттєво нижчий
за full scale. Його не підбирали під максимальну гучність. Вищий gain піднімає
також фоновий шум; limiter не покращує співвідношення сигнал/шум сам по собі.

Суб'єктивне комфортне прослуховування, розбірливість та артефакти release
користувачем ще не оцінені. RMS у dBFS не є SPL або LUFS, а рівень навушників
залежить від тракту відтворення. Для порівняння використовуйте сталий рівень
плеєра та вимкнену автоматичну нормалізацію; починайте з помірної гучності.

## Вхідні дані й обмеження

Використані всі чотири наявні захоплення Stage 9: automatic-10s (10 с),
automatic-30s (30 с), automatic-stop (1,76 с, штатно зупинений частковий запис)
і speech-10s (10 с). Це 51,76 с сирого аудіо; акустичні умови не контрольовані.
Назва speech відображає призначення попереднього запису, а не нову розмітку.
Правий слот відкинуто; PCM24 лівого INMP441 декодовано з bits 31:8.
Підтверджено CRC/transport, raw/UART SHA-256, відповідність повторного decode.

Оригінали, прошивка ESP32, моделі, їхні конфігурації й попередні етапи
не змінювалися. Нового фізичного вимірювання не було. Нейромережі, шумозаглушення
та Final Holdout не використовувалися. Результати — обчислені похідні від
фактичних записів, а не нові вимірювання мікрофона.

Докладна [методика та формули](ALGORITHM.uk.md). Джерело принципу — погоджена
користувачем реалізація `C:/Projects/ESP_FiberDroneAudio_TX`, задокументована
як перенесення STM32 TX. Оригінальний STM32 source незалежно не звірений.
У results/reference-sha256.json — hashes локальних reference-файлів;
у config.json — reference commit, точні параметри та початковий HEAD.

## Порівняльні таблиці

Peak/RMS — dBFS; clip — відліки, які потребували цифрової saturation,
та їхня частка. «Активний» включає attack і release. Gain RMS — відношення
RMS виходу до входу; gain min/mean/max — керувальні коефіцієнти.
Повна точність і rail_samples: [CSV](results/comparison.csv), [JSON](results/comparison.json).
У таблицях значення округлені; «0,00000%» не підміняє число clipped samples.
'''
    for name in dict.fromkeys(row['recording'] for row in rows):
        text += f'\n### {name}\n\n'
        text += '| Режим | × | Peak | RMS | Clip n | Clip % | Активний % | Gain RMS | Gain min/mean/max |\n'
        text += '|---|---:|---:|---:|---:|---:|---:|---:|---|\n'
        for row in (r for r in rows if r['recording'] == name):
            mode = {'original': 'Оригінал', 'fixed': 'Fixed', 'limiter': 'Limiter'}[row['mode']]
            text += (f"| {mode} | {row['requested_gain']} | {row['peak_dbfs']:.2f} | {row['rms_dbfs']:.2f} | "
                     f"{row['clipped_samples']} | {row['clipping_pct']:.5f} | {row['limiter_active_pct']:.2f} | "
                     f"{row['actual_rms_gain']:.3f} | {row['gain_min']:.3f}/{row['gain_mean']:.3f}/{row['gain_max']:.3f} |\n")
        text += f'\n[Оригінал WAV](results/{name}/original.wav). Варіанти:\n\n'
        text += '| × | Fixed WAV | Limiter WAV | Графіки до/після | Gain у часі |\n|---:|---|---|---|---|\n'
        for gain in (1, 2, 4, 8, 16, 32, 64):
            base = f'results/{name}'
            text += (f'| {gain} | [WAV]({base}/fixed-x{gain:02d}.wav) | [WAV]({base}/limiter-x{gain:02d}.wav) | '
                     f'[PNG]({base}/x{gain:02d}.png) | [PNG]({base}/x{gain:02d}-gain.png) |\n')
    text += '''
## Графіки

![Мовлення ×16: до, fixed і limiter](results/speech-10s/x16.png)

На збільшеному waveform Fixed ×16 видно зрізані піки; limiter зберігає їх
нижче 0,125 FS. На спільній PSD-шкалі підсилення піднімає і корисні компоненти,
і фон. На gain-графіку видно негайне зниження після піка та повільне відновлення.
Ці графіки не встановлюють походження імпульсу або суб'єктивну якість звуку.
Збережено 28 порівняльних PNG та 28 графіків applied gain.

## Перевірки й відтворюваність

- Нові автоматичні тести: 9/9 PASS, [лог](results/tests-stage9-1.txt).
  Незалежний scalar reference для всіх gain, attack/release, неповний блок,
  межі signed PCM24, saturation, ×1 identity, тиша, пошкоджений input,
  roundtrip PCM24 WAV та перевірка всіх 60 файлів/метрик.
- Регресійні тести Stage 9: 14/14 PASS, [лог](results/tests-stage9.txt).
- Попередній sealed Stage 9: hashes перевірені, [лог](results/integrity-stage9.txt).
- Окремий запис мовлення: старий manifest та точний raw/WAV match перевірені,
  [лог](results/integrity-speech.txt).
- Усі 12 вхідних raw/UART/metadata hashes повторно звірені після обробки.
- `git diff --check` перевіряється перед commit; до staging додається лише Stage 9.1.

Код: evaluate.py, test_evaluate.py, validate.py, report.py. Версії залежностей:
results/pip-lock.txt; Python/platform: results/environment.json.
Команди повторення наведені в методиці. validate.py зберігає нові логи один раз;
для повторного запуску тестів без зміни evidence використовуйте unittest напряму.
Після завершення `evaluate.py --seal` створює results/manifest.json з розмірами
та SHA-256 коду, звіту, тестів, метрик, графіків і локальних WAV.
Перевірка: `evaluate.py --verify`. Manifest не хешує сам себе.
Згенерований текст нормалізовано до LF для Git; точні початкові CRLF-байти
та попередній draft manifest збережено локально як .raw із SHA-256 у manifest.

## Зберігання аудіо

60 WAV (mono PCM24, 16 kHz) залишені локально й виключені з Git правилами *.wav.
Дозвіл на публікацію голосу або окрема ліцензія на поширення не надані.
До Git входять код, звіт, компактні метрики, lock, manifests і графіки.
results/manifest.json містить точні шляхи WAV, розміри, hashes, призначення
та спосіб відновлення. results/inputs.json містить hashes точних джерел.
Для raw/UART незалежний backup не підтверджений; потрібні точні локальні байти
з попередніх Stage 9 manifests. Новий запис їх не відтворить. WAV відновлюються
з цих raw, коду й pinned залежностей. Зовнішню резервну копію не створювали.
Автоматичного push не виконували.
'''
    with (HERE/'REPORT.uk.md').open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)


if __name__ == '__main__':
    main()
