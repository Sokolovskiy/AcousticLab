"""Render a Ukrainian report solely from recorded hardware evidence."""
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/name).read_text())


def main():
    state = read('final-device-state.json')
    checks = read('regressions/checks.json')
    rows = []
    summary = {}
    for name in ['automatic-10s-01', 'automatic-30s-01', 'automatic-stop-01']:
        metrics = read(f'{name}/analysis/metrics.json')
        summary[name] = metrics
        left = metrics['left_pcm24']
        transport = metrics['transport']
        rows.append(f"| {name} | {left['samples']} | {left['samples']/16000:.3f} | {left['peak']:.9f} | {left['rms']:.9f} | {left['dc_offset']:.9f} | {100*left['zero_fraction']:.6f}% | {100*left['clipping_fraction']:.6f}% | {transport['stop_reason']} |")
    count = 0
    for item in checks:
        text = (HERE/'regressions'/f"{item['suite']}.txt").read_text()
        found = re.search(r'(\d+) passed', text) or re.search(r'Ran (\d+) tests', text)
        if found:
            count += int(found[1])
    final_text = (HERE/'stage9-final-tests.txt').read_text()
    own = int(re.search(r'Ran (\d+) tests', final_text)[1])
    assert all(item['exit_code'] == 0 for item in checks)
    text = f'''# Stage 9 — INMP441 Audio Capture Validation

## Результат і межі висновку

На фізичній ESP32-S3 N16R8 реалізовано окремий I²S recorder INMP441. Штатний
ESP-IDF driver, master RX, Philips, 16 kHz, два 32-бітні слоти. Захоплення й
передавання реального сигналу працюють: повні сесії 10 і 30 с та окрема
дострокова зупинка STOP завершилися з цілісними CRC і без виявлених втрат.
На платі залишено тестову прошивку Stage 9, у стані очікування START.

За відповіддю користувача виконано лише автоматичні записи з неконтрольованим
звуковим оточенням. Тиша, контрольована мова, плескання та тон 1 кГц **ще не
перевірені**. Немає вимірювання BCLK/WS логічним аналізатором, калібрування SPL,
власного шуму мікрофона або незалежної перевірки точності sample clock.
Отже підтверджено роботу стенда запису; повне акустичне приймання залишається відкритим.

## Відтворюваність та Stage 8

Початковий чистий HEAD: `dd42cd7bdcf8f927821d948e3943ce28377c05fa`, фінальний
Stage 8. Його integrity verification підтвердив 196 файлів; Stage 7 — 1367
файлів, без inference або holdout access. Старі Stage 1–8 не змінювалися.
ESP-IDF: `fff9895c82d744c7237be8847347bdd1b07c6643` (6.1); tracked checkout
без змін, наявний untracked `tools/requirements/requirements.merged.txt` не змінювали.
Python capture 3.14.6, analysis 3.11.9; повні locks, sdkconfig, source hashes
і wiring зафіксовані. Збірка успішна, compiler checks не вимикалися.

## Реальні записи

Метрики нижче обчислені з корисного PCM24 лівого каналу без фільтрів,
підсилення або видалення DC. Peak/RMS/DC — частки full scale, не SPL.
Тривалість — кількість відліків / номінальні 16000 Гц.

| Запис | Відліки mono | Тривалість, с | Peak FS | RMS FS | DC FS | Нульові | Крайні коди | Причина завершення |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(rows)}

Stop reason 0 — задана кількість відліків, 1 — команда STOP. У STOP-сесії
`transport_ok=true`, `capture_ok=false`: цілісність підтверджена, але запитані
10 секунд навмисно не записані. Всі сесії: CRC errors=0, missing blocks=0,
sequence errors=0, framing errors=0, queue overflows=0, I²S read errors=0.
Ці counters виявляють спостережувані помилки, не доводять відсутність усіх
можливих фізичних дефектів або спотворення сигналу до DMA.

Для повних сесій terminal timestamps: 10.010432 і 30.010433 с від device start.
Вони включають UART завершення останнього блока, тому не є прямим виміром
частоти дискретизації. BCLK=1.024 MHz, WS=16 kHz — конфігураційні значення.
DMA має 32×256 frames (~512 мс), UART — 2 Mbaud, 8N1, CH343 COM42.

## Фактичний формат і PCM16

Документований INMP441 формат — 24-bit two's complement, MSB first, 32 SCK
на слот, 64 SCK на stereo frame. Pinned driver macro Philips задає one-bit delay,
left alignment, little-endian DMA words. Корисні біти оброблено як bits 31:8:
спочатку unsigned division на 256 і явне розширення знака PCM24; потім
floor division на 256 до PCM16. Це відкидання нижчих бітів без довільного gain.
Повний оригінальний L32/R32 збережено, включно з невикористаними бітами.

У реальному 10-секундному записі нижній байт **не завжди нульовий**:
zero-byte fraction={summary['automatic-10s-01']['left_low_byte_zero_fraction']:.7f}.
Bits 0:6 нульові у {summary['automatic-10s-01']['left_low_seven_bits_zero_fraction']:.6f} відліків;
bit 7 дорівнює bit 8 у {summary['automatic-10s-01']['left_bit7_equals_bit8_fraction']:.6f} відліків.
Bit 7 поза корисним PCM24; його відкинуто разом з іншими сімома нижніми бітами.
SD після передачі корисного слова стає high impedance; ці біти не можна
інтерпретувати як додаткову розрядність або вимагати їхнього нуля.
Правий канал у всіх поточних записах нульовий. Лівий має додатні й від'ємні
відліки, ненульову амплітуду та структуру waveform/spectrogram. Це узгоджується
з L/R=GND та обраним форматом; bit timing на фізичних лініях незалежним
приладом не перевірено. Контрольний тон потрібен для подальшої частотної перевірки.

WAV: PCM16, mono, 16000 Гц. Збережені окремі PCM24 та PCM16 метрики:
частка нульових кодів після відкидання 8 бітів закономірно зростає.
FFT використовує Hann із поправкою coherent gain та відніманням DC лише для
побудови спектра; waveform, WAV і метрики залишені без обробки.
Spectrogram — PSD із окремою шкалою. Графіки — `analysis/audio.png` у кожній сесії.
Попередня версія першого графіка з FFT без поправки coherent gain збережена
окремо в `analysis-attempt1`; висновки спираються на остаточний `analysis`.

## Тести та зафіксоване відхилення

Остаточні Stage 9 автоматичні тести: **{own}**, успішні. Серед них CRC corruption,
всі обрізання packet stream, missing/duplicate/reordered blocks, overflow/read
flags, STOP, знакові межі й усі 65536 кодів PCM16, відповідність WAV сирим словам,
повторне обчислення метрик, цілісність Flash. Уточнені регресії: **{count}** тестів,
усі exit codes=0, плюс integrity scripts. Повний repository inference suite
не запускався: selected model-free tests відповідають обмеженню Stage 9.

**Відхилення від інструкції:** початковий успадкований runner помилково
встиг виконати Stage 6 `test_no_passive_boundary_loses_fp64` з desktop network
forward. Обмеження «не запускати нейромережу» цим порушено. Спроба припинення
не встигла зупинити дочірню suite; її шість успішних тестів і журнал залишено
окремо в корені Stage 9, вони не входять до остаточного model-free набору.
Runner виправлено; подальші регресії не запускають Stage 6. Production-моделі,
їхні конфігурації й контракти не змінені. Final Holdout не використовувався.
Про це користувача повідомлено під час роботи.

Перші build attempts в Windows PowerShell 5 зупинилися на Unicode/stderr
handling (зокрема Kconfig note з ESP-IDF). Успішна збірка виконана PowerShell 7
із PYTHONUTF8=1; перевірки компілятора не обходили. Первинний наявний log збережено.

## Flash та зберігання

Перед будь-яким записом Flash збережено повні 16777216 байтів і перевірено
`verify-flash`, включно з повторною перевіркою безпосередньо перед flash write.
Backup SHA-256: `{state['backup']['sha256']}`.
Це збігається з відновленим Flash після Stage 8.

Після записів збережено повний 16 MiB readback і перевірено `verify-flash`.
SHA-256: `{state['flash']['sha256']}`.
Усі прошиті bootloader/partition table/application sections byte-exact
відповідають збірці. Попередню прошивку не відновлювали згідно з завданням:
після останнього reset на платі idle Stage 9. Фінальний стан — `final-device-state.json`.

Сирий UART, original slots, WAV та Flash залишені локально поза Git; paths,
sizes, SHA-256, purpose, recovery і backup status — `excluded-artifacts.json`.
Незалежної зовнішньої резервної копії не підтверджено. Код, звіт, компактні
метрики, графіки, locks, конфігурації й journals збережені у Git. Push не виконується.

## Наступні ручні дії

Докладні команди — [README.uk.md](README.uk.md): окремі нові сесії room,
speech, claps, tone. Для тону відтворити 1000 Гц на помірній гучності,
зафіксувати джерело й відстань та перевірити FFT peak/період. До цих тестів
не оголошувати повну фізичну валідацію завершеною. Інструкція повернення
повного попереднього Flash з перевіркою SHA-256 також у README.

Джерела: [INMP441 datasheet](https://invensense.tdk.com/wp-content/uploads/2015/02/INMP441.pdf),
[ESP-IDF I²S](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-reference/peripherals/i2s.html).
'''
    with (HERE/'summary.json').open('x', encoding='utf-8') as stream:
        stream.write(json.dumps(dict(runs=summary, stage9_tests=own, regression_tests=count,
                                    controlled_tests_complete=False), indent=2)+'\n')
    with (HERE/'REPORT.uk.md').open('x', encoding='utf-8') as stream:
        stream.write(text)


if __name__ == '__main__':
    main()
