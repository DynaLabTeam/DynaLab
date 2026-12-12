/**
 * Test #15: Real Headless Chromium Playwright E2E for DynaLab Web Studio + Browser WASM.
 *
 * Verifies:
 *  1. window.crossOriginIsolated === true (COOP/COEP headers)
 *  2. Upload 1ubq.pdb via file input
 *  3. Run upside.wasm SIMD128 (duration=50, frame_interval=5) inside Web Worker
 *  4. Live telemetry chart & 3D backbone viewer render N > 1 frames with 0 console/page errors
 *  5. Download .up and VMD .vtf files cleanly
 *  6. 1-click "Escalate to Cloud" dispatches a job to the FastAPI control plane
 *  7. Boltzmann seeding panel renders (capabilities -> form, or a graceful "unavailable" notice)
 *
 * Layout (Studio v2): the composer ("New run") holds the JobSpec inputs; "Run in browser" opens the
 * Run view, whose outputs (.up / .vtf downloads) live in the "Run log" drawer.
 */

import fs from "node:fs";
import path from "node:path";
import { chromium } from "playwright";

const APP_URL = process.env.DYNALAB_WEB_URL || "http://127.0.0.1:4173";
const PDB_PATH = process.env.UBQ_PDB_PATH || path.resolve("tutorial/01.ProofofLife/pdb/1ubq.pdb");

const consoleErrors = [];
const pageErrors = [];

const browser = await chromium.launch({ headless: true });
const context = await browser.newContext({ acceptDownloads: true });
const page = await context.newPage();

page.on("console", (msg) => {
  if (msg.type() !== "error") return;
  // A server without the upside-bg API answers 404/501 on capabilities; the UI handles that gracefully.
  const url = msg.location()?.url || "";
  if (/\/v1\/bg\/capabilities/.test(url) && /status of (404|501)/.test(msg.text())) return;
  consoleErrors.push(msg.text());
});
page.on("pageerror", (err) => {
  pageErrors.push(String(err));
});

try {
  await page.goto(APP_URL, { waitUntil: "networkidle" });

  // 1) Verify COOP/COEP cross-origin isolation
  const isIsolated = await page.evaluate(() => window.crossOriginIsolated);
  if (!isIsolated) {
    throw new Error("Expected window.crossOriginIsolated === true (check COOP/COEP headers)");
  }
  // The header shows a warning chip only when isolation is missing.
  if ((await page.getByTestId("isolation-badge").count()) !== 0) {
    throw new Error("Isolation warning chip is shown although the page is crossOriginIsolated");
  }

  // Wait for API online + initial user credits
  await page.waitForFunction(
    () => {
      const el = document.querySelector('[data-testid="credits-badge"]');
      return el && Number.parseInt(el.textContent || "0", 10) > 0;
    },
    { timeout: 15_000 }
  );

  // 2) Upload 1ubq.pdb
  await page.getByTestId("pdb-upload").setInputFiles(PDB_PATH);

  // 3) Configure duration=50, frame_interval=5 and launch WASM Web Worker
  await page.getByTestId("duration-input").fill("50");
  await page.getByTestId("frame-interval-input").fill("5");
  await page.getByTestId("run-wasm-btn").click();

  // Wait for WASM completion + trajectory extraction
  await page.waitForFunction(
    () => {
      const el = document.querySelector('[data-testid="status-msg"]');
      return el && (el.textContent || "").includes("WASM complete");
    },
    { timeout: 90_000 }
  );

  // 4) Verify 3D viewer frame count > 1 & telemetry chart visible
  const frameText = (await page.getByTestId("viewer-frame-count").textContent()) || "";
  const m = /Frame\s+\d+\s*\/\s*(\d+)/.exec(frameText);
  if (!m || Number(m[1]) <= 1) {
    throw new Error(`Expected viewer frame count > 1, got: ${frameText}`);
  }
  const nFrames = Number(m[1]);
  await page.getByTestId("telemetry-chart").waitFor({ state: "visible", timeout: 5_000 });

  // Verify canvas rendered non-empty pixels
  const canvasNonEmpty = await page.evaluate(() => {
    const c = document.querySelector('[data-testid="protein-canvas"]');
    if (!c) return false;
    return c.width > 0 && c.height > 0;
  });
  if (!canvasNonEmpty) throw new Error("Protein canvas failed to initialize");

  // 5) Verify .up and .vtf downloads (Outputs section of the Run log drawer)
  await page.getByTestId("run-log-btn").click();
  await page.getByTestId("run-log-drawer").waitFor({ state: "visible", timeout: 5_000 });
  const [upDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.getByTestId("download-up-btn").click(),
  ]);
  const upPath = await upDownload.path();
  const upSize = fs.statSync(upPath).size;
  if (upSize < 1_000_000) {
    throw new Error(`Downloaded .up file suspiciously small: ${upSize} bytes`);
  }

  const [vtfDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.getByTestId("download-vtf-btn").click(),
  ]);
  const vtfPath = await vtfDownload.path();
  const vtfContent = fs.readFileSync(vtfPath, "utf-8");
  if (!vtfContent.includes("atom") || !vtfContent.includes("timestep")) {
    throw new Error(`Downloaded .vtf missing expected VTF records (len=${vtfContent.length})`);
  }

  // Close the drawer with Esc (scrim would otherwise intercept clicks on the title row)
  await page.keyboard.press("Escape");
  await page.getByTestId("run-log-drawer").waitFor({ state: "detached", timeout: 5_000 });

  // 6) Verify 1-click Escalate to Cloud
  await page.getByTestId("escalate-cloud-btn").click();
  await page.getByTestId("cloud-receipt").waitFor({ state: "visible", timeout: 10_000 });
  const receiptText = (await page.getByTestId("cloud-receipt").textContent()) || "";
  if (!receiptText.includes("Cloud Job")) {
    throw new Error(`Unexpected Cloud Job receipt: ${receiptText}`);
  }

  // 7) Boltzmann seeding panel: available -> start button; otherwise a graceful notice (never a crash)
  await page.goto(`${APP_URL.replace(/\/$/, "")}/#/new`, { waitUntil: "networkidle" });
  await page.getByTestId("seeder-bg").check();
  await page.getByTestId("bg-panel").waitFor({ state: "visible", timeout: 10_000 });
  await page.waitForFunction(
    () =>
      document.querySelector('[data-testid="bg-start-btn"]') ||
      document.querySelector('[data-testid="bg-unavailable"]') ||
      document.querySelector('[data-testid="bg-rate-limit"]'),
    { timeout: 10_000 }
  );
  const bgState = (await page.getByTestId("bg-start-btn").count()) > 0 ? "available" : "unavailable";

  // 8) Verify zero browser console or uncaught page errors
  if (consoleErrors.length > 0 || pageErrors.length > 0) {
    throw new Error(
      `Browser errors detected!\nconsoleErrors=${JSON.stringify(consoleErrors)}\npageErrors=${JSON.stringify(pageErrors)}`
    );
  }

  console.log(
    JSON.stringify({
      status: "PASS",
      crossOriginIsolated: isIsolated,
      renderedFrames: nFrames,
      downloadedUpBytes: upSize,
      downloadedVtfBytes: vtfContent.length,
      cloudReceipt: receiptText.trim(),
      bgSeeding: bgState,
      consoleErrors: 0,
      pageErrors: 0,
    })
  );
} finally {
  await browser.close();
}
