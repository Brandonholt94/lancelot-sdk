#!/usr/bin/env bash
# Four calls for two customers, one of them streamed, one tagged with a feature.
set -euo pipefail
URL="${LITELLM_URL:-http://localhost:4000}/v1/chat/completions"
KEY="${LITELLM_MASTER_KEY:-sk-local-demo}"

call() {
  curl -sS "$URL" -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" -d "$1" > /dev/null
  echo "sent: $1"
}

call '{"model": "demo-fast", "messages": [{"role": "user", "content": "Hi"}], "user": "cus_acme"}'
call '{"model": "demo-smart", "messages": [{"role": "user", "content": "Hi"}], "user": "cus_acme", "metadata": {"lancelot_feature": "search"}}'
call '{"model": "demo-smart", "messages": [{"role": "user", "content": "Hi"}], "user": "cus_globex"}'
call '{"model": "demo-fast", "messages": [{"role": "user", "content": "Hi"}], "user": "cus_globex", "stream": true, "stream_options": {"include_usage": true}}'
