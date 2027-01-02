import type { Data } from "./data";

const NAMES: Record<string, string> = {
  "gpt-oss-120b": "gpt-oss-120b, direct question, a much larger model",
  "gpt-oss-20b": "gpt-oss-20b, direct question",
  "qwen3-4b_direct": "Qwen3-4B, direct question",
  "qwen3-4b_thinking": "Qwen3-4B, with thinking",
  "qwen3-4b_3shot": "Qwen3-4B, with 3 solved examples",
  "qwen3-4b fine-tuned (3 seeds)": "Qwen3-4B, fine-tuned (3 seeds)",
};

export function Diagnose({ rows, verdict }: Data["diagnose"]) {
  return (
    <section>
      <h2>Diagnose: can a model name the bug?</h2>
      <p>
        The model reads one program and its log. It must name the kind of bug, the file, and the line to within 2 lines. We
        fine-tuned a small model on 440 examples and then asked about kinds of bugs that it had never seen.
      </p>
      <p className="finding">{verdict}</p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Model</th>
              <th className="number">New kinds of bugs</th>
              <th className="number">Known kinds, new programs</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.name}>
                <td>{NAMES[row.name] ?? row.name}</td>
                {row.unseen && row.known ? (
                  <>
                    <td className="number">{row.unseen}</td>
                    <td className="number">{row.known}</td>
                  </>
                ) : (
                  <td colSpan={2} className="number quiet">
                    {row.answered} of {row.of} questions answered, no score yet
                  </td>
                )}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">
        Correct answers with 95% intervals. The examples come from few templates, so the intervals are probably too narrow.
        gpt-oss-120b had to stop at 3,500 tokens. 25 of its 240 answers were cut off and count as wrong.
      </p>
    </section>
  );
}
