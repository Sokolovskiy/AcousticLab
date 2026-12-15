# Stage 9 — окремий INMP441 recorder

Плата ESP32-S3 N16R8; VDD→3V3, GND→GND, SCK→GPIO4, WS→GPIO5,
SD→GPIO6, L/R→GND. Не підключати до 5 V. Firmware лише захоплює I²S;
немає моделей, Stage 8 frontend, LoRa, AGC, фільтрів або підсилення.

## Інструменти

- ESP-IDF `C:/esp/v6.1/esp-idf`, commit у `provenance.json`.
- Capture/Flash Python: `C:/Espressif/tools/python/v6.1/venv/Scripts/python.exe`.
- Analysis/tests Python: `C:/Projects/AcousticLab/.venv/Scripts/python.exe`.
- Версії всіх пакетів: `idf-pip-lock.txt`, `analysis-pip-lock.txt`.
- Запускати PowerShell 7 (`pwsh`), робочий каталог `C:/Projects/AcousticLab`.
- COM42, CH343; один процес має володіти портом. UART0: 8N1, без flow control,
  boot 115200, застосунок 2000000 baud. Відкриття capture виконує reset через RTS/EN.

## Ручні записи після цього дослідження

Плата залишена зі Stage 9. Для кожного запуску вказати **новий** каталог:

```powershell
$stage = 'research/esp32s3_stage9_20261215'
$capturePython = 'C:/Espressif/tools/python/v6.1/venv/Scripts/python.exe'
& $capturePython "$stage/capture.py" --port COM42 --seconds 10 --output "$stage/manual-room-01"
.venv/Scripts/python.exe "$stage/analyze.py" "$stage/manual-room-01"
```

1. `manual-room-01`, 10 с: не говорити й не торкатися столу. Записати стан
   вікон, вентилятора, комп'ютера, відстані до джерел. Це фоновий шум приміщення,
   а не власний шум мікрофона.
2. `manual-speech-01`, 10 с: через приблизно 3 с після запуску команди вимовити
   кілька звичайних речень з відстані близько 0,5 м, записати фактичну відстань.
3. `manual-claps-01`, 10 с: через 3 с зробити 3–5 окремих плескань із паузами
   близько секунди на відстані близько 1 м; уникати дотику до плати.
4. `manual-tone-01`, 10 с: до старту відтворити сталий синус 1000 Гц через
   зовнішню колонку на помірній гучності; записати джерело, гучність і відстань.
   FFT має показати максимум поблизу 1000 Гц, waveform — період близько 16 відліків.
   Частотна точність залежить також від джерела тону. Без калібратора це не SPL.

Для іншої тривалості змінити `--seconds` (до 600 с). Звичайне завершення
автоматичне за кількістю відліків. **Ctrl+C** надсилає STOP, дочитує термінальний
пакет, зберігає частковий запис; `capture_ok=false`, бо задана тривалість не досягнута.
Після кожного запису перевірити `capture.json`: `transport_ok=true`, відсутність
CRC/sequence/overflow/read errors; для повної тривалості також `capture_ok=true`.

Зберігаються `stream.uart` (точні байти протоколу), `stereo.s32le` (обидва
оригінальні DMA-слоти), `capture.json`; аналіз створює `analysis/mono.pcm16.wav`,
`analysis/audio.png`, `analysis/metrics.json`. Кожен каталог аналізу одноразовий.
Для повторного аналізу зберегти попередній результат окремо й працювати з копією.
Нові ручні записи не входять до sealed evidence поточного завершеного дослідження.

## Протокол і формат

Команда ASCII `START <frames>\n`, діапазон 1..9600000 stereo frames.
STOP — один байт `S` під час запису. Перші 4096 startup frames (256 мс)
відкидаються до початку запису. I²S працює лише під час сесії.

Пакет: 7 little-endian uint32 (`magic=0x394d5049`, sequence від 0, frames
0..256, накопичені RX queue overflows, read errors, elapsed_us від початку,
stop_reason), далі `frames*8` байтів L32/R32, потім CRC32 IEEE як у `zlib.crc32`
від header+payload. Нуль frames означає кінець; stop_reason 0=задана тривалість,
1=STOP, 2=I²S read failure. CRC охоплює також sequence і counters.
Загублений terminal packet, додаткові байти, порушення sequence і CRC відхиляються.
Пошкоджені payload не додаються до декодованого PCM; сирий UART зберігається.
Кожен пакет займає максимум 2080 байтів; ~130000 B/s проти UART capacity 200000 B/s.
DMA: 32 descriptors × 256 frames, ~512 мс. Переповнення лічиться callback driver.
Лічильник не відновлює загублене аудіо: будь-яке переповнення робить transport invalid.

Philips I²S: 16 kHz, master RX, stereo 32-bit data/slots, WS low=left,
MSB first, one BCLK delay, left alignment, little-endian memory.
INMP441 передає two's complement PCM24 у bits 31:8; bits 7:0 та неактивний
правий слот поза корисними даними (SD high impedance). Тому нуль нижнього байта
і тиша правого каналу не є самодостатнім доказом справності.
`pcm24`: unsigned word /256 з явним sign extension; `pcm16`: floor(pcm24/256).
Жодного gain, DC removal, resampling, dither або нормалізації запису.
Вікно Hann і віднімання DC застосовуються лише до графіка FFT, не до WAV.
Метрики — без видалення DC, у частках full scale; clipping — точні крайні коди,
це не гарантує відсутності акустичного або аналогового перевантаження.
Спектрограма — PSD; її шкала відрізняється від амплітудного FFT.
BCLK=16000×2×32=1024000 Гц — конфігураційний розрахунок, не вимір логічним аналізатором.

## Відтворення прошивки

Для нового експерименту скопіювати source/config у новий каталог, зберегти
точний ESP-IDF commit і locks. Не запускати build/backup/flash поверх завершеного
дослідження. У новому каталозі: `pwsh -File <NEW_STAGE>/build.ps1`,
`hardware.py backup`, `hardware.py flash`; backup обов'язково до flash.
`hardware.py final-read` фіксує повний Flash і звіряє всі прошиті секції.

## Відновлення попереднього Flash

Поточний повний образ: `post-stage9-flash.bin`; попередній: `pre-stage9-flash.bin`.
Перевірити SHA-256 за `backup-manifest.json` (16 MiB) перед відновленням.
Нижче виконувати лише коли потрібно повернути попередню прошивку, із COM42
без відкритих monitor/capture. Створити новий каталог recovery для readback/logs.

```powershell
& $capturePython -m esptool --chip esp32s3 --port COM42 --baud 921600 write-flash --flash-mode dio --flash-size 16MB --flash-freq 80m 0 "$stage/pre-stage9-flash.bin"
& $capturePython -m esptool --chip esp32s3 --port COM42 --baud 921600 verify-flash 0 "$stage/pre-stage9-flash.bin"
& $capturePython -m esptool --chip esp32s3 --port COM42 --baud 921600 read-flash 0 0x1000000 <NEW_RECOVERY_DIR>/readback.bin
Get-FileHash <NEW_RECOVERY_DIR>/readback.bin -Algorithm SHA256
```

Readback має повністю збігтися з backup SHA-256. Незалежна зовнішня резервна
копія не підтверджена; Git не містить Flash та сире аудіо. Не втрачати локальні
файли: нове фізичне вимірювання не відновлює ті самі байти. Перелік та hashes —
`excluded-artifacts.json`. Перевірка завершених даних: `seal.py --verify`.
`normalize.py` перед seal зберігає точні початкові байти generated text у `.raw`,
а версії для Git переводить у UTF-8/LF без кінцевих пробілів. Binary audio та
Flash не змінюються. `.raw` також інвентаризовані з SHA-256.

## Джерела

- [INMP441 datasheet, serial interface](https://invensense.tdk.com/wp-content/uploads/2015/02/INMP441.pdf), стор. 11.
- [ESP-IDF I²S standard mode](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-reference/peripherals/i2s.html).
  Версія stable може змінюватися; фактична збірка використовує локальний pinned
  ESP-IDF, hashes driver headers зафіксовані у provenance.
