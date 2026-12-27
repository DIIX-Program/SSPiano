import { spawn, execSync } from "node:child_process";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const rootDir = path.resolve(__dirname, "..");
const frontendDir = path.join(rootDir, "studio", "frontend");
const pythonExe = path.join(rootDir, ".venv", "Scripts", "python.exe");
const isProd = process.argv.includes("--prod");

const uvicornArgs = [
  "-m",
  "uvicorn",
  "studio.backend.app:app",
  "--host",
  "127.0.0.1",
  "--port",
  "8000",
];
if (!isProd) {
  uvicornArgs.push("--reload");
}

console.log(`[studio] Starting FastAPI backend on http://127.0.0.1:8000 ...`);
const backend = spawn(pythonExe, uvicornArgs, {
  cwd: rootDir,
  stdio: "inherit",
});

console.log(
  `[studio] Starting Next.js frontend (${isProd ? "prod" : "dev"}) on http://localhost:3000 ...`
);
const frontend = spawn(
  process.platform === "win32" ? "npm.cmd" : "npm",
  ["run", isProd ? "start" : "dev"],
  {
    cwd: frontendDir,
    stdio: "inherit",
    shell: process.platform === "win32",
  }
);

let shuttingDown = false;
function shutdown(code = 0) {
  if (shuttingDown) return;
  shuttingDown = true;
  for (const child of [backend, frontend]) {
    if (child && child.pid) {
      try {
        if (process.platform === "win32") {
          execSync(`taskkill /pid ${child.pid} /T /F`, { stdio: "ignore" });
        } else {
          child.kill("SIGTERM");
        }
      } catch {
        // already exited
      }
    }
  }
  process.exit(code);
}

process.on("SIGINT", () => shutdown(0));
process.on("SIGTERM", () => shutdown(0));

backend.on("exit", (code) => {
  if (!shuttingDown) shutdown(code ?? 1);
});
frontend.on("exit", (code) => {
  if (!shuttingDown) shutdown(code ?? 1);
});
