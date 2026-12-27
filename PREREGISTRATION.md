# Preregistration

Written before any model was run. Later changes go into the log at the bottom, with a reason.

## Difficulty gate (Phase 1)

- **Tasks:** `shelf-detector`, `leaf-doctor` and `trap-cameras`, version 0.1.0.
- **Models:** the two strongest models we can use for free on the day. Names are added here before the run.
- **Attempts:** 3 per task and model, so 18 in total.
- **Solved task:** at least 2 of 3 attempts get reward 1.
- **Too easy:** one of the models solves all 3 tasks. We then make the tasks harder and repeat the gate
  before building more.
- **Not counted as attempts:** runs that end because of an API limit or a Docker error. They are repeated,
  and we report how many there were. A model that runs out of turns or time has failed.

## Main evaluation (Phase 3)

To be written after the gate and before the evaluation.

## Changes

None.
