// Copies MediaPipe's WebAssembly runtime into public/mediapipe (served by Next, same origin) for the camera screen's
// live pose check. Runs before `next dev` and `next build`.
import { cpSync, existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const src = join(root, "node_modules", "@mediapipe", "tasks-vision", "wasm");
const dst = join(root, "public", "mediapipe");
if (!existsSync(src)) {
  console.warn("copy-mediapipe: @mediapipe/tasks-vision not installed; the live pose check will be unavailable");
} else {
  mkdirSync(dst, { recursive: true });
  cpSync(src, dst, { recursive: true });
}
