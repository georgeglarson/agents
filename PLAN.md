# PLAN — fix livekit/agents #5990 (handoff follow-up turn drop)

Execution contract for this branch (`fix-5990-handoff-turn-drop`, off upstream `main`).
Describes the current build only. Rationale + decision history live in the vault:
`~/vault/projects/job-search/livekit-5990-build-plan.md`. This contribution is George Larson's
job application to LiveKit; the bar is a permanent, deterministic regression test the maintainer
can run, plus a correct fix at the *confirmed* seam.

## The issue
`livekit/agents` #5990 (OPEN/REOPENED, CLEAR — no PR, no assignee). After an Agent handoff, a
follow-up tool-call turn intermittently hangs: `generate_reply` created, ~8–10 identical tiny
outputs, no `function_tools_executed`, nothing commits, agent stuck until disconnect. Reporter:
regression 1.5.8 → 1.5.17; reverting the SDK bump alone fixes it. Maintainer (longcw) could not
reproduce.

## Verified facts (read against main @ a9124ae0c)
- **The silent drop is real & TODO-acknowledged.** `voice/agent_activity.py:2117-2136`
  (`on_end_of_turn`): when `_scheduling_paused or _new_turns_blocked` and the session is NOT
  closing, the end-of-turn `info` is discarded (`return True`), under
  `# TODO(theomonnom): should we "forward" this new turn to the next agent/activity?`.
- **`_new_turns_blocked` is set on the OLD activity at handoff** (`agent_session.py:1376`, inside
  `update_agent()`).
- **AudioRecognition is recreated per-activity**; only the STT pipeline + turn-detector stream
  (+ rt session) are detached and reused (`_detach_reusable_resources` @ `agent_activity.py:672`,
  rewired in `_start_session` @ 786). The drop window = `update_agent()` → drain detaches the
  streams from the old AR.

## Two corrections to the selection dossier (load-bearing)
1. **The drop mechanism is NOT the 1.5.8→1.5.17 regressor.** `_new_turns_blocked` + the guard were
   added by **#5396** (`caadae276`), which shipped in **1.5.3** (`git merge-base --is-ancestor … 1.5.8`
   = YES). So the drop exists in 1.5.8 too. It's a latent gap; a 1.5.9–1.5.17 *timing* change
   (candidates #5806 `claim_user_turn`, #5858) started exercising it. Pinpointing the exact PR =
   git-bisect gated on a repro (build-time, not claimed in the PR unless proven).
2. **The reporter's symptom doesn't cleanly match a pure drop.** The hang is on a *later* follow-up
   turn after handoff settled (when the flag should be clear), and the 8–10 `generate_reply` loop
   *persisted with `preemptive_generation` disabled* — yet a dropped EOT yields *no* `generate_reply`
   at all. So implementing the TODO is the **leading hypothesis, not a confirmed diagnosis**.
   Committing blind = the #6050 wrong-seam trap.

## Locked decisions (George, 2026-06-30)
1. **Repro-first / diagnostic.** Confirm the true chokepoint with the repro before fixing.
2. **Hermetic + live gate.** Deterministic hermetic test first; live OpenAI+Deepgram+LiveKit
   confirmation after the fix (Phase 3).
3. **Pipeline-only scope.** Fix `on_end_of_turn:2117`. The realtime TODO at `:1775` is noted, not built.

## Phases
- **Phase 0 — DONE.** Fork `georgeglarson/agents`; worktree off `main`; `uv sync --all-extras --dev`
  green; baseline `uv run pytest --unit` to confirm.
- **Phase 1 — deterministic repro + diagnosis (gates Phase 2).** `tests/test_handoff_turn_drop_5990.py`:
  - (a) Mechanism test — force `activity._new_turns_blocked = True`, drive `on_end_of_turn(info)`,
    show the turn is dropped (current behavior) and reachable. Pattern from
    `test_user_turn_exceeded.py::test_skipped_when_new_turns_blocked`.
  - (b) Behavioral repro — RootAgent→SpecialistAgent handoff + follow-up tool turn via
    `fake_session.py` (virtual_time, `FakeActions`, `FakeLLM` tool_calls). Instrument
    (`caplog` for "skipping user input") to confirm whether the EOT-drop IS the symptom or
    something downstream loops (Correction 2).
  - **Gate:** Phase 1 names the confirmed chokepoint. If it isn't the drop, revise this PLAN and
    re-sign-off before fixing (no improvising — `rules/plan-as-source`).
- **Phase 2 — fix at the confirmed seam (TDD).** Leading hypothesis = implement the TODO: buffer the
  dropped `_EndOfTurnInfo`, replay into the NEW activity after `_resume_scheduling_task` clears the
  flag, consume-once guard against double-fire. Exact code finalized against Phase 1's mechanism.
  `uv run pytest --unit` + `make check` (ruff + mypy strict) clean.
- **Phase 3 — live confirmation + PR.** Live mic/SIP run reproducing the reporter's topology. PR to
  `livekit/agents`: reference the TODO; lead with the deterministic repro (what longcw lacked);
  honest regression framing (latent gap since 1.5.3, timing-exposed); the fix; the CI regression test.
  No Co-Authored-By. George approves PR text before posting.

## Constraints
- TDD per the repo (red → green → refactor on green); `pytest.mark.unit` (or `audio_eot`) marker on
  the new module. Line length 100; Google docstrings; mypy strict.
- Build off `main`, never the PII branch. Push to fork; PR upstream.
