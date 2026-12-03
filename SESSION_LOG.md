# Session log

Append-only. One entry per work session, newest at the bottom.

---
## 2026-12-02

Engineering loop run by Claude (standard depth: baseline tests, UI and backend start check, ruff bug-class lint, passive secrets scan).

- Tests: **PASS** `pytest` - 51 passed, 2 skipped, 1 warning in 56.32s
- UI/backend: PASS: starts through the launcher and renders (ZERO spec)
- Changed: none
- Nothing committed. Report: `C:\Projects\engineering\projects\aircraft-doppler-geolocation.md`

---

## 2026-12-03 (Phase D remediation)

Fix by Claude, approved by the user.

- Defect (Low) fixed: Non-numeric or NaN snr_db -> 400 with a clear message.
- Files: `ui.py` (+9 / -1). Patch: `engineering/evidence/phaseD/remediation/`.
- Regression test `tests/unit/test_ui_input_validation.py`: fails on the old code (AssertionError: ({'snr_db': 'loud'}, 500, ...)), passes on the fix.
- Suite `python -m pytest -q`: 51 passed, 2 skipped -> 52 passed, 2 skipped. Phase D: FAIL (5/6 scenarios) -> PASS (6/6 scenarios).
- Earlier uncommitted work preserved. Nothing committed.
- Report: `C:\Projects\engineering\PHASE_D_REMEDIATION.md`

---
