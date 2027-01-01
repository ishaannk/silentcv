// The shape of public/data.json, which scripts/site_data.py makes from the result files.

export interface Interval {
  mean: number;
  low: number;
  high: number;
}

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

export const percent = ({ mean, low, high }: Interval) =>
  `${(100 * mean).toFixed(1)}% (${(100 * low).toFixed(1)} to ${(100 * high).toFixed(1)})`;

export const shortModel = (name: string) => name.split("/").pop() ?? name;

export const ending = (stop: string) => ({ submitted: "Submitted", turn_limit: "Ran out of turns" })[stop] ?? stop;
