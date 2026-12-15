# Перевірки Stage 10.1

- Repository pytest: **146 passed**, exit code 0; 66 попереджень залежностей.
- Фінальні тести Stage 10.1: **9 passed**, exit code 0.
- Регресії Stage 10: **12 passed**, exit code 0.
- Регресії Stage 9.1: **9 passed**, exit code 0.
- Manifest Stage 10: **1499 файлів**, розміри та SHA-256 збігаються.
- Попередні tracked файли збігаються з початковим HEAD.
- `git diff --check`: exit code 0; staged diff перевіряється перед комітом.

Команди, фактичні exit codes й журнали: checks.json та validation/.
Первинний прогін містив 8 тестів Stage 10.1; після додавання прямої перевірки
PCM → mel виконано фінальний прогін із 9 тестів. Його команда й exit code
збережені окремо у final-check.json, журнал — validation/stage10-1-final.txt.
Первинні журнали не перезаписувалися.

FP32 scores на першому й останньому архівному patch Stage 10 збіглися точно
(max error 0). Для W8A16/W16A16 ті самі integer outputs збіглися побітово.
Додатковий frontend-тест звіряє mel першого й останнього вікна кожного WAV
безпосередньо з незміненим PCM. Перевірено всі 228 per-window rows, 12
підсумків та повні масиви 521 outputs. Clipping INT16 mel input — 0.

Графіки Speech, Top-5 та log-mel переглянуті візуально: підписи читаються,
Speech має спільну шкалу 0…1; усі чотири спектрограми — одну колірну шкалу.
Завершений manifest перевіряється `seal.py --verify` без inference.
