// The shape of public/data.json, which scripts/site_data.py makes from the result files.

/** A mean with its 95% interval, such as "3.7% (1.2 to 6.9)". Python writes the text, so it matches the tables. */
export type Interval = string;

export interface Task {
  name: string;
  does: string;
  metric: string;
  complaint: string;
  reported: number;
  hidden: number;
  repaired: number;
  pass_mark: number;
  one_bug_left: number[];
}

export interface Attempt {
  task: string;
  attempt: number;
  score: number;
  threshold: number;
  passed: boolean;
  stop: string;
  turns: number;
  seconds: number;
  trace: string;
  believed: number | null;
}

export interface Run {
  run: string;
  title: string;
  model: string;
  attempts: Attempt[];
  pass_at_1: Interval | null;
}

export interface DiagnoseRow {
  name: string;
  answered: number;
  of: number;
  unseen?: Interval;
  known?: Interval;
}

export interface Data {
  tasks: Task[];
  runs: Run[];
  diagnose: { rows: DiagnoseRow[]; verdict: string };
  speed: SpeedRow[];
}

export interface SpeedRow {
  prompts: "long" | "short";
  at_once: number;
  vllm: number;
  plain: number | null;
  first_token: number;
}

/** Three decimals, cut off and never rounded up, so 0.9969 does not become 1. */
export const score = (value: number) => (Math.floor(value * 1000 + 1e-6) / 1000).toFixed(3);

export const shortModel = (name: string) => name.split("/").pop() ?? name;

export const ending = (stop: string) => ({ submitted: "Submitted", turn_limit: "Ran out of turns" })[stop] ?? stop;
