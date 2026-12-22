# Boundary and acknowledgement checks

The forecast-to-delivery implementation includes focused tests for event,
acknowledgement, and alarm timing at scheduling boundaries. Run them from the
repository root with:

```sh
PAPER3_CODE_ROOT="$PWD/review_20261213/support/frozen_r61/support/paper3_reference" \
  python -m pytest -q \
  review_20261213/support/frozen_r61/tests/test_r59_expected_delivery.py \
  review_20261213/support/frozen_r61/tests/test_r59_phase1_engine.py \
  review_20261213/support/frozen_r61/tests/test_r60_reservation_scheduler.py
```

The tests cover completion exactly at a planned finish, a full acknowledgement
at a forecast-bin boundary, partial acknowledgement followed by an alarm,
alarms during residual service, and contact unavailability before replanning.
These are software boundary checks for the stated simulator conventions; they
are not operational validation.
