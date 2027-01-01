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

**The three first tasks, version 0.1 (spoilers)**

| Task | What is wrong | Why it is hard to see |
| --- | --- | --- |
| `shelf-detector` | One vendor writes `XYWH` in capitals, so its boxes are never converted. The flip uses the xywh formula on xyxy boxes | Broken boxes have no area, and a cleaning step drops them quietly |
| `leaf-doctor` | Prediction feeds BGR to an RGB model, the saved channel statistics are in BGR order, and photos are shrunk without averaging | Validation says about 1.0. Fixing the colours alone can lower the score |
| `trap-cameras` | The random split puts each camera in train and validation, so the wrong image crop wins | Splitting by station name still leaks, because `CAM07` and `cam-7` are one camera |

Version 0.1 was too easy: a free 35B model passed 8 of 9 attempts. Version 0.2 adds bugs whose clues are in the
data and the README:

| Task | Added in version 0.2 |
| --- | --- |
| `shelf-detector` | One vendor sends 128 pixel photos and counts classes from 1. A harmless looking clip hides the wrong class. Boxes must be given back in pixels of the original photo |
| `leaf-doctor` | Classes are numbered in the order of the label file, prediction uses another order. Prediction skips the light correction. The statistics come from raw photos |
| `trap-cameras` | Each camera appears under four names. Half of the cameras use another list of species numbers |

**Questions**

1. *Validation accuracy is 0.99 and field accuracy is 0.24. Where do you look first?*
   I run the production path on validation photos. If that score is low too, the paths differ, so I
   compare the model input from both, array by array. If it is high, I suspect leakage or a data shift.
2. *Why can fixing one bug make accuracy worse?*
   In `leaf-doctor` 0.1 the input and the saved statistics were both in BGR order. Fixing only one of them made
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

6. *How did you know that your tasks were too easy, and what did you do?*
   I had fixed a rule before testing: if a model solves all three tasks, they are too easy. That happened, so I
   stopped building and read the traces. The model had simply read six short files. In the next version I
   tested each bug by repairing all the others. Two bugs turned out not to matter, and I fixed that. I also
   checked that a correct repair passes with many random seeds, because a hard task must still be fair.

7. *What did the harder tasks show?*
   The same model fell from 8 of 9 passes to 2 of 9. Six of the 7 failures had exactly the score of a project with
   one bug left. In `trap-cameras` the model repaired the labels three times out of three, saw the validation
   accuracy rise to about 0.97 and submitted. But that validation was the broken part: it still shared cameras with
   training. An agent that trusts the number it is improving stops too early. It is one model and 9 attempts,
   so I call it an observation and not a law.

8. *How do you know that every bug in a task matters?*
   I repair all bugs except one and measure the score, for every bug and two seeds. If the task still passes, that
   bug is decoration. This threw out four of my own ideas. One was a leak between train and validation that I
   was sure would hurt. The copies made the network so certain that the chosen threshold was good anyway.
9. *Which bugs are invisible in validation?*
   Those that validation shares. If labels are wrong in the same way in train and validation, if both
   miss the same cells, or if validation never touches the part that is broken (such as the catalogue in
   `part-finder`), the score stays high. The cure is to ask what the validation score really measures.

10. *Tell me about a mistake that your checks caught.*
   Two new tasks passed all checks while the laptop was quiet. In the long check, with six runs at once, even the
   correct repair ran out of time and scored 0. On a slow machine a good agent would have been marked as wrong. I
   made the training cheaper and kept the time limit, then repeated all measurements, because the tasks had changed.

## Phase 2: Agent loop, tracing, statistics and Diagnose

**Ideas**

- **Agent loop** (`silentcv/agent.py`). The model gets the conversation and a list of tools. It answers with a
  tool call, we run it, add the result to the conversation and ask again. The loop ends when the model
  submits, runs out of turns, or fills its context.
- **Tool errors are text.** If the model sends broken arguments, it reads an error message and can try
  again. The loop does not crash.
- **Sandbox** (`silentcv/sandbox.py`). The same loop works in a Docker container and in a folder on Kaggle.
- **Cache and budget** (`silentcv/llm.py`). Every answer is saved under a hash of the request. A stopped run
  can continue without paying for the same requests again.
- **Trace and span** (`silentcv/trace.py`). A span is one timed step, such as a model call. Spans have
  parents, so together they form a tree of what the agent did. OpenTelemetry defines this form.
- **pass@k** (`silentcv/stats.py`). The chance that at least one of k attempts solves a task.
- **Bootstrap.** Draw the tasks again and again with replacement, take the mean each time, and use the
  middle 95% of the means as the interval.
- **Held-out bug families.** The Diagnose test set has bug types and code styles that training never shows.

Link: [OpenTelemetry, Traces](https://opentelemetry.io/docs/concepts/signals/traces/)

**Questions**

1. *Walk me through your agent loop. When does it stop?*
   System prompt and task go in, the model picks `bash`, `write_file` or `submit`, and each result goes back
   as a tool message. It stops on submit, at the turn limit, or when the context is full. Then the hidden
   grader runs, whatever the reason was. An API limit is different: the attempt stays open and is
   repeated.
2. *Why resample tasks and not single attempts in the bootstrap?*
   Attempts at one task are alike: an easy task is solved almost every time. Treating them as independent
   would make the interval too narrow.
3. *A task has 3 attempts and 1 pass. What is pass@2?*
   There are 3 pairs of attempts. One pair has no pass, so pass@2 is 1 - 1/3 = 2/3.
4. *How do you stop your test set from leaking into training?*
   Four bug families and two templates are never used in training. A test checks this, and also that no
   program appears twice. A limit remains: the prompt names all 12 classes, so the held-out ones are
   unseen as examples but not as names.
5. *Tell me about a bug in your own evaluation.*
   On Kaggle, 4 of 12 checks scored 0 because training ran out of time, and my script called that "as
   expected". A correct repair could have failed only because the machine was slow. Now a timeout is an
   error, training is cheaper and slow machines get more time.

6. *What did you learn from reading the traces?*
   That my own sandbox was unfair. The project was in a long temporary path, the model shortened it, and it got
   "Permission denied". Some attempts lost up to nine commands before they saw any code. No score showed this. I saw it
   when I opened the first trace in my own viewer. A pass rate measures the model and the harness together.

## Phase 4: Fine-tuning

**Ideas**

- **LoRA** (`training/train_lora.py`). The original weights stay frozen. Next to each chosen layer we train a
  small update, `(alpha / rank) * B * A`. Here rank is 16 and alpha is 32.
- **Rank** sets how much the update can express. **Alpha** scales it. **Target modules** are the layers that
  get an update: here all attention and feed-forward layers.
- **Loss masking.** The loss counts only the answer, not the program in the prompt. Otherwise the model would
  spend its effort on repeating code.
- **Overfitting to the wrong thing.** The development score can be perfect while the model learned a shortcut.
  Only a test with new kinds of cases shows it.
- **Truncation is silent.** The library cuts long examples at 1,024 tokens by default. Our answers are at the
  end, so they would have vanished without an error. The script checks the length first.

Link: [Hugging Face PEFT, LoRA](https://huggingface.co/docs/peft/main/en/conceptual_guides/lora)

**What happened**

On held-back examples of the known bugs and programs, almost every answer token was right. On bug families it had
never seen, all three seeds scored 0. The model answered in the right format, but named the bugs it knew from
training. On known bugs in new programs it improved over the untouched model. The numbers are in
`results/TABLES.md`.

**Questions**

1. *Did fine-tuning work?*
   Not for the question we asked. It failed completely on new kinds of bugs and helped only with known
   bugs in new programs. We had fixed the metric and the rule in advance, so we report it as a negative
   result.
2. *Why did it fail?*
   My best explanation: the training set has only 4 programs in many variations. The quickest way to a low loss
   is to remember what each program should look like and spot the difference. That does not need any idea
   of what a bug is, and it is useless for a new program or a new bug. We did not test this explanation.
3. *How do you know it is not a mistake in your code?*
   Every answer had the right format, the score on held-back training-like data was near perfect, and the
   same evaluator gives the other models more than 0. The wrong answers also follow a pattern: they use
   the class names from training.
4. *What would you try next?*
   Many more programs, because variety is what is missing, and explanations before the answer instead of only
   the answer. I would keep the same held-out families, so the results can be compared.
5. *What does rank mean, and what if you raise it?*
   It is the width of the two thin matrices. A higher rank can express more, but needs more memory and can
   memorise more. Here the model already memorised too well, so I would not expect more rank to help.

6. *A model named the right kind of bug 11 times out of 11 and still got 0%. What did you do?*
   I suspected my own answer key first. Two lines of the program disagreed: one added 1 to the class number, the other did not. The
   log counted cells of the class "debris", which the data does not contain, so the line without `+ 1` is the broken one. The key was right. The
   model had seen the contradiction and blamed the wrong side. That is a real limit of reading code without using
   the evidence in the log.

## Phase 5: Serving with vLLM

**What came out** (one T4, fine-tuned Qwen3-4B, 128 tokens per answer, output tokens per second)

| At once | vLLM, long prompts | Hugging Face, long | vLLM, short prompts | Hugging Face, short |
| --- | --- | --- | --- | --- |
| 1 | 10.3 | 14.1 | 17.8 | 17.7 |
| 4 | 13.9 | 24.4 | 92.2 | 62.8 |
| 8 | 15.8 | out of memory | 170.7 | 124.1 |
| 16 | 15.5 | out of memory | 300.0 | 242.3 |

**Ideas**

- **KV cache.** To write the next token, the model needs two sets of numbers (keys and values) for every earlier
  token. It keeps them instead of computing them again. The cache grows with the length of the text and the
  number of requests, and it often decides how many requests fit on a GPU.
- **Continuous batching.** Plain batching waits until the slowest answer of a batch is done. vLLM can change the
  batch after every token: a finished request leaves and a waiting one takes its place.
- **Paged attention.** The cache is cut into small blocks that can be anywhere in memory, like pages in an
  operating system. So there is no need to reserve space for the longest possible answer.
- **Time to first token** is how long a user waits until text appears. **Latency** is the time to the whole answer.
  **p95** means that 95% of requests were at least this fast.
- **Why latency rises with load.** Requests share the GPU, so each one gets a smaller part of every step. When the
  cache is full, new requests must also wait in line. Throughput rises at first and then levels off.

Link: [vLLM documentation](https://docs.vllm.ai/en/stable/)

**Questions**

1. *Why did a 35B model fail on two T4s although its weights fit?*
   The weights took 10.7 GB per card. What was left for the KV cache was 0.12 GB, and one conversation needed
   0.42 GB. I used more of the card, turned off a graph cache and shortened the context from 65,536 to 40,960
   tokens. Then it ran, but partly by luck: later the same settings failed on a new machine. Comparing the
   logs showed that the first start needs about 0.5 GB more per card than the second. The likely reason is
   that GPU code is compiled the first time. Now the job starts the server once to warm up, then again.
2. *You served a small model on two GPUs. How?*
   My first try split it over both cards. With 16 requests that gave about 90 tokens per second, because these cards
   cannot exchange data directly. A model that fits one card is better run as two copies.
3. *What does continuous batching improve?*
   The GPU has no empty places while it waits for the slowest answer. It helps most when answers have
   different lengths. My load test uses equal lengths, so it shows this advantage only in part.
4. *How do you make a load test fair?*
   All answers have the same length, every prompt is new so that the prefix cache cannot help much, the first slow request
   is left out, and both systems use one GPU of the same kind.
5. *Why merge the adapter before serving?*
   LoRA is an addition to the weights, so it can be added once. Then serving needs no extra step and no
   special support. I checked that the merged model gives the same output as the model with the adapter.

6. *Was vLLM faster?*
   Not for our work. Our prompts have about 3,400 tokens and the answers only 128. vLLM was slower than plain Hugging Face with 1
   and 4 requests. First I checked that the model was right: all 80 test answers were the same as before. Then the log
   showed the reason: FlashAttention needs a newer card, so vLLM used a slower replacement and read only about 650 prompt tokens
   per second. To test that idea I repeated both with short prompts, and there vLLM won by 23 to 46% from 4 requests on.
7. *So which one would you use?*
   It depends on the work and the card. Here vLLM still has one advantage for long prompts: it served 16 requests where Hugging Face ran out
   of memory at 8. With a newer card I would measure again and not assume.

## Phase 6: Website

**Ideas**

- **Component.** A React page is made of functions that take data and return what to show. `GapChart` gets the list
  of tasks, and one `Row` draws one task.
- **State.** `useState` remembers something between two drawings, such as whether a row is open. When it changes, React
  draws that component again.
- **Effect.** `useEffect` does work outside drawing, such as loading a trace. The function it returns cleans up. Without
  that, a slow old answer could replace the trace you opened later.
- **TypeScript** checks the shape of the data before the page runs. `src/data.ts` describes the file that Python writes.
- **Static site.** There is no server program. GitHub builds the files after every push and only delivers them.

Link: [Learn React](https://react.dev/learn)

**Questions**

1. *Why is there no database or backend?*
   The results change only when I push. A script turns the result files into one JSON file. That is free, fast and
   cannot go down on its own.
2. *How do you make sure that the site shows the right numbers?*
   No number is typed by hand. The site and `results/TABLES.md` are built from the same files with the same functions.
3. *Why do you cut 0.9969 to 0.996 and not round it to 0.997?*
   Rounding can turn 0.9996 into a perfect 1.000. I never want to show a better number than I measured.
4. *How is the main chart built, and why?*
   It has one row per task with two dots on a scale from 0 to 1. The line between them is the story: how much the project
   overestimates itself. It is plain HTML and CSS, so no chart library is needed.
5. *What did the trace viewer give you besides a nice page?*
   It showed me a flaw in my own sandbox on the first trace I opened. See question 6 of Phase 2.
