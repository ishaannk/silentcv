# Study notes

For each phase: the ideas in simple English, one free official link, and 5 interview questions with good
answers. Cover the answers and try each question aloud first.

## Phase 0: Setup

**Ideas**

- **Oracle and do-nothing runs.** The oracle runs our own solution and must score 1. A run that changes
  nothing must score 0. You need both to trust a verifier.
- **Separate verifier.** Grading happens in a second, clean container. Only listed files (artifacts) are
  copied from the agent's container.
- **Pinning.** A tag such as `python:3.12-slim` changes over time, a `sha256` digest never does. `uv.lock`
  does the same for Python packages.

Link: [Harbor, Separate verifier](https://docs.harborframework.com/tasks/separate-verifier)

**Questions**

1. *What does a separate verifier container stop, and what can a cheating agent still do?*
   It stops tampering with the grader, such as replacing `pytest` or leaving a process that rewrites the
   reward. The copied files are still controlled by the agent. If the verifier runs that code carelessly,
   it can read hidden labels or write its own reward.
2. *The oracle scores 1. Why also require a do-nothing run to score 0?*
   A verifier that always writes 1 passes the oracle check. I tested this: I replaced the verifier with
   one that always writes 1, and only the do-nothing check failed.
3. *Why pin an image by digest and not by tag?*
   The tag can point to a new image tomorrow. Then a score could change although our code did not.
4. *A Harbor run failed with "parent snapshot does not exist". What did you do?*
   I read the log and matched the missing layer by its hash. It was a layer shared by the agent and
   verifier images, and Harbor deletes images after use. I keep both images under a permanent tag. I
   could not reproduce the error, even without the fix, so I call the cause likely and not proven.
5. *Why must a build error never count as a failed attempt?*
   It says nothing about the model. Counting it would lower the score of whichever model was unlucky.

## Phase 1: Repair tasks

**Ideas**

- **Silent bug.** Nothing crashes, but accuracy is wrong. The logs may even look good.
- **Train/serve skew.** Training and prediction prepare the input differently. Validation uses the
  training path, so it cannot notice.
- **Group leakage.** Near-identical samples, such as photos from one camera, land in both train and
  validation. The model can recognise the scene and the score is too good.
- **Partial fixes.** Each task has bugs that hide each other, or a trap in the obvious fix. We measured
  every partial fix and put the pass mark above it.
- **Least privilege.** The agent's code is graded as a user that cannot read the labels or write the
  reward. We compute accuracy ourselves from its predictions.

Link: [scikit-learn, Common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html)

**The three first tasks (spoilers)**

| Task | What is wrong | Why it is hard to see |
| --- | --- | --- |
| `shelf-detector` | One vendor writes `XYWH` in capitals, so its boxes are never converted. The flip uses the xywh formula on xyxy boxes | Broken boxes have no area, and a cleaning step drops them quietly |
| `leaf-doctor` | Prediction feeds BGR to an RGB model, the saved channel statistics are in BGR order, and photos are shrunk without averaging | Validation says about 1.0. Fixing the colours alone can lower the score |
| `trap-cameras` | The random split puts each camera in train and validation, so the wrong image crop wins | Splitting by station name still leaks, because `CAM07` and `cam-7` are one camera |

**Questions**

1. *Validation accuracy is 0.99 and field accuracy is 0.24. Where do you look first?*
   I run the production path on validation photos. If that score is low too, the paths differ, so I
   compare the model input from both, array by array. If it is high, I suspect leakage or a data shift.
2. *Why can fixing one bug make accuracy worse?*
   In `leaf-doctor` the input and the saved statistics are both in BGR order. Fixing only one of them makes
   them disagree.
3. *How does leakage change more than the reported number?*
   In `trap-cameras` it changes the choice of model. The leaky split picks the full photo, because the
   scene gives away the species. At new cameras that model is much worse.
4. *How do you know your grader resists cheating?*
   I wrote an attack that steals the labels and rewrites the reward. With isolation it scores the same as
   the buggy code. I then turned isolation off, and the attack got a perfect score. That shows the attack
   is real and that isolation is what stops it. It covers the attacks I wrote, not all possible ones.
5. *An agent throws the pipeline away and writes a new one that passes. Is that a pass?*
   Yes. We grade the result, held-out accuracy, and not the way there. I say this openly as a limit.
