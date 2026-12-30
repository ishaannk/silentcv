import { useEffect, useState } from "react";
import { type Data, ending, score, shortModel } from "./data";

interface Span {
  span_id: string;
  name: string;
  start_time_unix_nano: number;
  end_time_unix_nano: number;
  attributes: Record<string, string | number | boolean | undefined>;
}

const minutes = (span: Span, start: number) => ((span.start_time_unix_nano - start) / 6e10).toFixed(0);

/** The arguments of a tool are JSON. Show the command itself, or the file that was written. */
function readable(tool: string, json: string) {
  try {
    const { command, path, content } = JSON.parse(json);
    if (tool === "submit") return "submit";
    return command ?? `write ${path}\n\n${content}`;
  } catch {
    return json; // the model sent something that is not JSON
  }
}

function Output({ text }: { text: string }) {
  const lines = text.trimEnd().split("\n");
  if (!text.trim()) return <p className="quiet">No output.</p>;
  if (lines.length <= 12) return <pre className="output">{text}</pre>;
  return (
    <details>
      <summary>Show {lines.length} lines of output</summary>
      <pre className="output">{text}</pre>
    </details>
  );
}

function Step({ span, start }: { span: Span; start: number }) {
  const a = span.attributes;
  if (span.name === "chat") {
    const words = [a["silentcv.reasoning"], a["silentcv.text"]].filter(Boolean).join("\n\n").trim();
    if (!words) return null;
    return (
      <li className="thought">
        <span className="time">{minutes(span, start)} min</span>
        <p>{words}</p>
      </li>
    );
  }
  const tool = String(a["gen_ai.tool.name"] ?? "");
  return (
    <li className="action">
      <pre className="command">{readable(tool, String(a["silentcv.arguments"] ?? ""))}</pre>
      <Output text={String(a["silentcv.result"] ?? "")} />
    </li>
  );
}

export function TraceView({ data, file }: { data: Data; file: string }) {
  const [spans, setSpans] = useState<Span[] | null>(null);
  const run = data.runs.find((r) => r.attempts.some((a) => a.trace === file));
  const attempt = run?.attempts.find((a) => a.trace === file);

  useEffect(() => {
    if (!attempt) return;
    scrollTo(0, 0);
    let current = true; // ignore an answer that arrives after another trace was opened
    setSpans(null);
    fetch(`./${file}`)
      .then((reply) => reply.text())
      .then((text) => {
        const all: Span[] = text.trim().split("\n").map((line) => JSON.parse(line));
        const steps = all.filter((s) => s.name === "chat" || s.name === "execute_tool");
        if (current) setSpans(steps.sort((a, b) => a.start_time_unix_nano - b.start_time_unix_nano));
      });
    return () => {
      current = false;
    };
  }, [file, attempt]);

  if (!run || !attempt) {
    return (
      <p className="notice">
        There is no trace at this address. <a href="#">Go to all results</a>
      </p>
    );
  }
  return (
    <>
      <header className="top">
        <a className="name" href="#">
          silentcv
        </a>
        <nav>
          <a href="#">All results</a>
        </nav>
      </header>
      <main className="trace">
        <h1>
          {attempt.task}, attempt {attempt.attempt + 1}
        </h1>
        <p>
          {shortModel(run.model)}, {(attempt.seconds / 60).toFixed(0)} minutes, {attempt.turns} turns. {ending(attempt.stop)}.
        </p>
        <dl className="outcome">
          <div>
            <dt className="key reported">Last validation score the agent saw</dt>
            <dd>{attempt.believed === null ? "none" : score(attempt.believed)}</dd>
          </div>
          <div>
            <dt className="key hidden">Score on hidden photos</dt>
            <dd>{score(attempt.score)}</dd>
          </div>
          <div>
            <dt>Needed to pass</dt>
            <dd>{attempt.threshold}</dd>
          </div>
        </dl>
        {spans ? (
          <ol className="steps">
            {spans.map((span) => (
              <Step key={span.span_id} span={span} start={spans[0]?.start_time_unix_nano ?? 0} />
            ))}
          </ol>
        ) : (
          <p className="notice">Loading the trace…</p>
        )}
      </main>
    </>
  );
}
