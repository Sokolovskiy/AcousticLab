# Ручний вибір експериментальних Extended-форматів

Після офлайн-досліду від 12 грудня 2026 користувач попросив показати нові моделі
у звичайному застосунку. Model Manager тепер містить:

- YAMNet Extended FP16 [EXPERIMENTAL].
- YAMNet Extended INT16×8 [EXPERIMENTAL].
- YAMNet Extended QAT-trained INT8 [EXPERIMENTAL].

Оберіть формат і натисніть **Initialize local model**. Після цього доступні
звичайні Classes, Input Mels, Benchmark, Evaluation та ручний Start для
Microphone, Windows Loopback або Audio File. Захоплення звуку автоматично
не запускається. Compare offline models також показує ці три формати.

За замовчуванням залишається `extended_fp32` зі статусом BASELINE. Моделі
EXPERIMENTAL не можуть бути default; backend потребує явного параметра
`manual_selection=True` та окремого дозволу в конкретному записі реєстру.
Інші експерименти й усі REJECTED V3 залишаються заблокованими.

Завантажуються ті самі три файли завершеного `extended-04`, без повторної
конвертації чи зміни ваг. Перевіряються SHA256 моделі, pinned manifest, карта
522 класів, первинні 521 назва/MID/індекс і Drone 521, I/O shapes/dtypes та
додатні integer scales. QAT запис додатково вимагає performed training і
ненульову кількість optimizer steps. Ненавчений контроль не внесений у каталог.

INT16×8 використовує той самий frontend, із quantize/dequantize для INT16 I/O.
FP16 має FLOAT32 I/O, QAT — INT8. Пороги успадковані без нового підбору:
0,3 для початкових 521 категорії, Drone 0,781 для FP16/INT16×8 та 0,768 для
QAT INT8. Налаштування Window/Hop та користувацький settings.json не змінені.
Ці пороги не отримали окремої валідації нових форматів у live-умовах.

[Порівняльний звіт](../research/extended_formats_20261212/REPORT.uk.md) та
артефакти попереднього досліду збережені без змін: його згадки про відсутність
реєстрації описують стан на момент офлайн-експерименту. Поточний запит дозволив
саме ручний доступ у GUI, а не автоматичне просування в baseline. QAT має
відомі регресії, оцінка загальної якості обмежена, ESP32-S3 N16R8 не перевірено.

Перевірка інтеграції:

```powershell
.venv/Scripts/python.exe -m pytest -q tests/test_extended_formats_app.py tests/test_baseline_recovery.py
```

Результат: **20 passed**. Перевірено завантаження кожного формату через GUI,
522 рядки Classes, точний replay збережених scores, frontend і успадковані
пороги, незмінні числові результати baseline, блокування experimental default,
невідомих/REJECTED моделей та підміни manifest.

[JUnit](../reports/extended-formats-ui-20261212/pytest.xml),
[журнал тестів](../reports/extended-formats-ui-20261212/pytest.log),
[стан до інтеграції](../reports/extended-formats-ui-20261212/before).
