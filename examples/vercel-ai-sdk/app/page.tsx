"use client";

import { useState } from "react";

const CUSTOMERS = ["acme", "globex", "initech"];

export default function Page() {
  const [customerId, setCustomerId] = useState(CUSTOMERS[0]);
  const [prompt, setPrompt] = useState("Where is my order A-1001?");
  const [output, setOutput] = useState("");
  const [busy, setBusy] = useState(false);

  async function send(path: "/api/generate" | "/api/stream") {
    setBusy(true);
    setOutput("");
    const res = await fetch(path, { method: "POST", body: JSON.stringify({ customerId, prompt }) });
    if (path === "/api/generate") {
      const { text } = (await res.json()) as { text: string };
      setOutput(text);
    } else {
      const reader = res.body!.getReader();
      const decoder = new TextDecoder();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        setOutput((o) => o + decoder.decode(value, { stream: true }));
      }
    }
    setBusy(false);
  }

  return (
    <main>
      <h1>Cost per customer with Lancelot</h1>
      <p>Each call below is recorded in Lancelot under the customer you pick.</p>
      <label>
        Customer{" "}
        <select value={customerId} onChange={(e) => setCustomerId(e.target.value)}>
          {CUSTOMERS.map((c) => (
            <option key={c}>{c}</option>
          ))}
        </select>
      </label>
      <p>
        <textarea value={prompt} onChange={(e) => setPrompt(e.target.value)} rows={3} style={{ width: "100%" }} />
      </p>
      <button disabled={busy} onClick={() => send("/api/generate")}>generateText</button>{" "}
      <button disabled={busy} onClick={() => send("/api/stream")}>streamText</button>
      <pre style={{ whiteSpace: "pre-wrap" }}>{output}</pre>
    </main>
  );
}
