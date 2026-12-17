# Patches for files the review branch did not edit

The December 2026 review left these files alone because they had uncommitted work in
another checkout. The guards they need are already enforced where the data is applied
(`kalos/normalize/unit_grounding.py`), so nothing is unsafe without them; they make the
refusal happen earlier and read better.

- `validators.patch`: `kalos/normalize/harmonize_llm.py` and `kalos/normalize/llm.py`
  refuse, at validation time, a unit or time value from the model that the sheet does not support.
- `harmonize_router.patch`: `kalos/api/routers/harmonize.py` passes the detailed refusal
  text to the client, where today it becomes the generic `invalid_spec` message.

Apply with `git apply docs/owner-patches/<name>.patch` once your own edits to those files
are committed, then delete this folder.
