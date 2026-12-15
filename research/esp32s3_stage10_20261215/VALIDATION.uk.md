# Перевірки Stage 10

Repository pytest: 146 passed. Окремі unittest Stage 1–10: 111 passed.

48 послідовних FP64 reference probes збігаються побітово з архівним baseline та виходами на межах shards. Попередні tracked файли збігаються з початковим HEAD; архівні manifests перевірено за розмірами та SHA-256.

| Перевірка | Exit code |
| --- | ---: |
| repository | 0 |
| integrity-stage7 | 0 |
| stage1 | 0 |
| stage2 | 0 |
| stage3 | 0 |
| stage4 | 0 |
| stage5 | 0 |
| stage6 | 0 |
| stage7 | 0 |
| stage8 | 0 |
| stage9 | 0 |
| stage9-1 | 0 |
| stage9-2 | 0 |
| integrity-stage8 | 0 |
| integrity-stage9 | 0 |
| integrity-stage9-2 | 0 |
| reference-probes | 0 |
| stage10 | 0 |
| previous-tracked-unchanged | 0 |
| diff-check | 0 |

Точні команди та логи збережено у `checks.json` і `validation/`. Після цього `seal.py --verify` перевіряє локальний manifest. Фінальні Git diff, staged diff та commit перевіряються окремо.
