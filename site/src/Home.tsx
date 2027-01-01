import type { Data } from "./data";
import { Diagnose } from "./Diagnose";
import { GapChart } from "./GapChart";
import { Attempts } from "./Attempts";
import { Speed } from "./Speed";

const REPO = "https://github.com/ishaannk/silentcv";

export function Home({ data }: { data: Data }) {
  return (
    <>
      <header className="top">
        <a className="name" href="#">
          silentcv
        </a>
        <nav>
          <a href={REPO}>Code on GitHub</a>
        </nav>
      </header>
      <main>
        <section className="lead">
          <h1>Vision code that is wrong and does not know it</h1>
          <p>
            Each of these projects trains without an error and prints a validation score. Then we show it photos that
            it has never seen. silentcv measures whether an AI agent can find out why the two numbers differ, and
            repair the code.
          </p>
        </section>
        <GapChart tasks={data.tasks} />
        <Attempts runs={data.runs} />
        <Diagnose {...data.diagnose} />
        <Speed rows={data.speed} />
        <section>
          <h2>What these numbers cannot tell you</h2>
          <ul className="limits">
            <li>All photos are synthetic and all bugs were written for this benchmark.</li>
            <li>Only 3 of the 8 repair tasks have been tried by a model so far, and only in the difficulty tests.</li>
            <li>The difficulty tests chose the tasks, so their pass rates are not a fair ranking of a model.</li>
            <li>
              In both difficulty tests the project had a long path that the model often got wrong. Some attempts lost up to
              nine commands before they saw any code. This is repaired for the main evaluation.
            </li>
            <li>With few tasks and three attempts at each, the uncertainty is large. The intervals show it.</li>
          </ul>
          <p>
            The rules were written down before each run, in{" "}
            <a href={`${REPO}/blob/main/PREREGISTRATION.md`}>the preregistration</a>. Every number on this page is
            computed from <a href={`${REPO}/tree/main/results`}>the result files</a>.
          </p>
        </section>
      </main>
    </>
  );
}
