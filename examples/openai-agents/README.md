# OpenAI Agents SDK + Lancelot

A triage agent hands billing questions to a billing agent with one tool. Lancelot's tracing processor turns each trace into a run, so you see cost per run, per agent and per customer (`acme`, `globex`), and how many runs succeeded.

You need an OpenAI API key and a Lancelot API key (Settings → API keys; a `lc_test_` key keeps the data out of your live numbers).

## Python

```bash
cd python
pip install "lancelotwatch[openai-agents]"
OPENAI_API_KEY=sk-... LANCELOT_API_KEY=lc_test_... python support.py
```

## Node

```bash
cd node
npm install
OPENAI_API_KEY=sk-... LANCELOT_API_KEY=lc_test_... npm start
```

Then open Workflows in Lancelot: `support_reply` has two runs, each with a `triage` and a `billing` cost, and both confirmed as successes.

Setup guide: https://lancelot.watch/docs/openai-agents
