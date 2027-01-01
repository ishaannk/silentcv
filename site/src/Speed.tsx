import type { SpeedRow } from "./data";

const cut = (value: number) => (Math.floor(value * 10) / 10).toFixed(1);

export function Speed({ rows }: { rows: SpeedRow[] }) {
  return (
    <section>
      <h2>Serving: is vLLM faster?</h2>
      <p className="finding">Not with our long prompts on this old card. With short prompts it is.</p>
      <p>
        We served the fine-tuned model on one T4. vLLM cannot use its fast attention code there and reads long prompts
        slowly. It can still answer 16 long requests at once, where plain Hugging Face runs out of memory at 8.
      </p>
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Prompts</th>
              <th className="number">Requests at once</th>
              <th className="number">vLLM, tokens per second</th>
              <th className="number">Hugging Face, tokens per second</th>
              <th className="number">vLLM, typical wait for the first word</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.prompts + row.at_once}>
                <td>{row.prompts === "long" ? "Long, about 3,400 tokens" : "Short, about 30 tokens"}</td>
                <td className="number">{row.at_once}</td>
                <td className="number">{cut(row.vllm)}</td>
                <td className="number">{row.plain === null ? "out of memory" : cut(row.plain)}</td>
                <td className="number">{row.first_token.toFixed(1)} s</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="note">Every answer has 128 tokens. The test with short prompts was added after we saw the first result.</p>
    </section>
  );
}
