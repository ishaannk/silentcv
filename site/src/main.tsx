import "@fontsource-variable/atkinson-hyperlegible-next";
import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import type { Data } from "./data";
import { Home } from "./Home";
import "./style.css";
import { TraceView } from "./TraceView";

/** The part of the address after "#". Traces have addresses like #/traces/gate2/MODEL/trap-cameras_0.jsonl */
function useHash() {
  const [hash, setHash] = useState(location.hash);
  useEffect(() => {
    const update = () => setHash(location.hash);
    addEventListener("hashchange", update);
    return () => removeEventListener("hashchange", update);
  }, []);
  return hash;
}

function App() {
  const hash = useHash();
  const [data, setData] = useState<Data | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    fetch("./data.json")
      .then((reply) => (reply.ok ? reply.json() : Promise.reject(new Error(reply.statusText))))
      .then(setData)
      .catch(() => setFailed(true));
  }, []);

  if (failed) return <p className="notice">The results could not be loaded. Reload the page to try again.</p>;
  if (!data) return <p className="notice">Loading the results…</p>;
  if (hash.startsWith("#/traces/")) return <TraceView data={data} file={decodeURIComponent(hash.slice(2))} />;
  return <Home data={data} />;
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
