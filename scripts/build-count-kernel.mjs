// Build src/wasm/count-kernel.wasm from src/engine/count-kernel.wat using
// wabt (the WebAssembly toolkit compiled to JS — the only devDependency).
//
//   npm run wasm:count
//
// The WAT source is the implementation of record; this script recompiles it
// and writes the binary that ships with the app. The A/B test
// (tests/kernel-ab.test.mjs) gates any change: the same battle must produce
// identical event streams with the wasm and with the JS grid path.

import { readFile, writeFile, mkdir } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import wabtInit from "wabt";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const watPath = resolve(root, "src/engine/count-kernel.wat");
const outPath = resolve(root, "src/wasm/count-kernel.wasm");

const wabt = await wabtInit();
const source = await readFile(watPath, "utf8");
const parsed = wabt.parseWat(watPath, source, {});
const { buffer } = parsed.toBinary({});
await mkdir(dirname(outPath), { recursive: true });
await writeFile(outPath, Buffer.from(buffer));
console.log(`count-kernel: ${buffer.length} bytes -> ${outPath}`);
