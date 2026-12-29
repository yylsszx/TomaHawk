// Build src/wasm/neural-kernel.wasm — the per-unit neural network inference
// kernel — from the Rust crate rust/neural-kernel when the Rust toolchain is
// available (`cargo build --target wasm32-unknown-unknown`), otherwise from
// the toolchain-free WAT twin src/engine/neural-kernel.wat with wabt.
//
//   npm run wasm:neural
//
// Both sources evaluate the same accumulations in the same order and are
// verified bit-identical to the JavaScript twin (and therefore to each
// other) by tests/neural.test.mjs.

import { readFile, writeFile, mkdir } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import wabtInit from "wabt";

const root = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const outPath = resolve(root, "src/wasm/neural-kernel.wasm");
await mkdir(dirname(outPath), { recursive: true });

const cargo = spawnSync("cargo", ["--version"], { encoding: "utf8" });
if (cargo.status === 0) {
  const build = spawnSync("cargo", [
    "build", "--release", "--target", "wasm32-unknown-unknown",
    "--manifest-path", resolve(root, "rust/neural-kernel/Cargo.toml")
  ], { encoding: "utf8", cwd: root, env: process.env });
  if (build.status === 0) {
    const bytes = await readFile(resolve(root, "rust/neural-kernel/target/wasm32-unknown-unknown/release/neural_kernel.wasm"));
    await writeFile(outPath, bytes);
    console.log(`neural-kernel (rust): ${bytes.length} bytes -> ${outPath}`);
    process.exit(0);
  }
  console.error("cargo build failed, falling back to the WAT twin:\n" + (build.stderr ?? ""));
}

const wabt = await wabtInit();
const source = await readFile(resolve(root, "src/engine/neural-kernel.wat"), "utf8");
let parsed;
try {
  parsed = wabt.parseWat("neural-kernel.wat", source, {});
} catch (error) {
  // wabt's exception carries the whole module text; only the location
  // diagnostic matters.
  const message = String(error?.message ?? error);
  const at = message.indexOf("neural-kernel.wat:");
  console.error(`neural-kernel.wat: parse error\n${at >= 0 ? message.slice(at) : message.slice(-400)}`);
  process.exit(1);
}
const { buffer } = parsed.toBinary({});
await writeFile(outPath, Buffer.from(buffer));
console.log(`neural-kernel (wat): ${buffer.length} bytes -> ${outPath}`);
