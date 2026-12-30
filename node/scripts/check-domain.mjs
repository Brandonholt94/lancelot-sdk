// Refuse to publish while the SDK's default host isn't ours. The SDK sends
// customers' API keys to DEFAULT_BASE_URL, so publishing before
// lancelot.watch is bought and pointed at Vercel would hand those keys to
// whoever registers it.
import { lookup } from "node:dns/promises";

const host = "api.lancelot.watch";
try {
  await lookup(host);
  const res = await fetch(`https://${host}/api/health`, { signal: AbortSignal.timeout(10_000) });
  const body = await res.json().catch(() => ({}));
  if (!("status" in body)) throw new Error(`https://${host}/api/health didn't answer like Lancelot`);
  console.log(`✓ ${host} is Lancelot (health: ${body.status})`);
} catch (e) {
  console.error(`✗ Not publishing: ${host} isn't serving Lancelot yet (${e.message}). Attach api.lancelot.watch in Vercel and add its DNS record first.`);
  process.exit(1);
}
