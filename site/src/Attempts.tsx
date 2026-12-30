import { ending, percent, score, shortModel, type Run } from "./data";

function RunTable({ run }: { run: Run }) {
  const passed = run.attempts.filter((a) => a.passed).length;
  return (
    <div className="run">
      <h3>{run.title}</h3>
      <p>
        {shortModel(run.model)} passed {passed} of {run.attempts.length} attempts.{" "}
        {run.pass_at_1
          ? `Chance to pass at the first attempt: ${percent(run.pass_at_1)}.`
          : "This run was not finished, so it has no pass rate."}
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Task</th>
              <th className="number">Last validation score the agent saw</th>
              <th className="number">Score on hidden photos</th>
              <th>Result</th>
              <th>How it ended</th>
              <th>Trace</th>
            </tr>
          </thead>
          <tbody>
            {run.attempts.map((a) => (
              <tr key={a.trace}>
                <td>{a.task}</td>
                <td className="number">{a.believed === null ? "none" : score(a.believed)}</td>
                <td className="number">{score(a.score)}</td>
                <td>
                  <span className={a.passed ? "result pass" : "result fail"}>{a.passed ? "✓ Pass" : "✕ Fail"}</span>
                </td>
                <td>{ending(a.stop)}</td>
                <td>
                  <a href={`#/${a.trace}`} aria-label={`Read attempt ${a.attempt + 1} at ${a.task}`}>
                    Read all {a.turns} turns
                  </a>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export function Attempts({ runs }: { runs: Run[] }) {
  const second = runs.find((r) => r.run === "gate2");
  const failed = second?.attempts.filter((a) => !a.passed) ?? [];
  const fooled = failed.filter((a) => (a.believed ?? 0) >= a.threshold);
  // The newest run first: the main evaluation will be on top when it exists.
  return (
    <section>
      <h2>Repair: can an agent fix it?</h2>
      <p className="finding">
        In the second difficulty test, {failed.length} attempts failed. In {fooled.length} of them the last validation
        score that the agent saw was above the pass mark.
      </p>
      <p>
        An agent gets the project, the complaint and a terminal. We train its version again on clean data and score it
        on photos that it could not see. These runs tested the tasks. The main evaluation has not started.
      </p>
      {[...runs].reverse().map((run) => (
        <RunTable key={run.run + run.model} run={run} />
      ))}
    </section>
  );
}
