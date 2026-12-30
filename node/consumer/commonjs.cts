// The same, for a CommonJS project (dist/index.d.cts).
import sdk = require("@lancelotwatch/node");

export const wrapped: { a: number } = sdk.lancelot().wrapAnthropic({ a: 1 }, { customerId: "u1" });
