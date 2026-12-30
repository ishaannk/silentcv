import { useState } from "react";
import { score, type Task } from "./data";

const at = (value: number) => ({ left: `${100 * value}%` });

function Row({ task }: { task: Task }) {
  const [open, setOpen] = useState(false);
  const [low, high] = [Math.min(task.reported, task.hidden), Math.max(task.reported, task.hidden)];
  const id = `about-${task.name}`;
  return (
    <li className={open ? "task open" : "task"}>
      <button aria-expanded={open} aria-controls={id} onClick={() => setOpen(!open)}>
        <img src={`./photos/${task.name}_0.png`} alt="" width="64" height="64" />
        <span className="what">
          <strong>{task.name}</strong>
          <span>{task.does}</span>
        </span>
        <span className="track" aria-hidden="true">
          <span className="line" style={{ left: `${100 * low}%`, width: `${100 * (high - low)}%` }} />
          <span className="dot reported" style={at(task.reported)} />
          <span className="dot hidden" style={at(task.hidden)} />
        </span>
        <span className="numbers">
          <span className="sr">Its own log says </span>
          <span className="key reported">{score(task.reported)}</span>
          <span className="sr">, new photos show </span>
          <span className="key hidden">{score(task.hidden)}</span>
        </span>
      </button>
      {open && (
        <div className="about" id={id}>
          <div className="photos">
            {[0, 1, 2].map((i) => (
              <img key={i} src={`./photos/${task.name}_${i}.png`} alt={`Example ${i + 1} from ${task.name}`} />
            ))}
          </div>
          <div>
            <p>{task.complaint}</p>
            <p>
              There are {task.one_bug_left.length} bugs. After a complete repair the {task.metric} on new photos is{" "}
              {score(task.repaired)}, and {task.pass_mark} is needed to pass. With one bug left it is{" "}
              {score(Math.max(...task.one_bug_left))} at best, so every bug has to be found.
            </p>
          </div>
        </div>
      )}
    </li>
  );
}

export function GapChart({ tasks }: { tasks: Task[] }) {
  return (
    <section aria-labelledby="gap">
      <h2 id="gap">What the log says, and what new photos show</h2>
      <p className="legend">
        <span className="key reported">Validation score in the project's own log</span>
        <span className="key hidden">Score on hidden photos</span>
      </p>
      <ul className="gap">
        {tasks.map((task) => (
          <Row key={task.name} task={task} />
        ))}
      </ul>
      <div className="axis" aria-hidden="true">
        <span>0</span>
        <span>0.5</span>
        <span>1</span>
      </div>
      <p className="note">
        1 is perfect. Each task has its own metric, so compare the two dots of a row and not the rows with each other. One project,
        shelf-detector, does report that something is wrong. Select a task to see its photos.
      </p>
    </section>
  );
}
