/**
 * UI smoke check against the Vite dev server (browser mode, engine on 8765).
 *
 *   engine/.venv/bin/python -m lens.cli serve --port 8765 &
 *   npm run dev &
 *   node scripts/ui-check.mjs
 *
 * Screenshots land in $TMPDIR/lens-ui/. Uses the installed Chrome rather than
 * downloading a browser.
 */
import { chromium } from "playwright";
import { mkdir } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";

const out = join(tmpdir(), "lens-ui");
await mkdir(out, { recursive: true });

const browser = await chromium.launch({ channel: "chrome", headless: true });
const page = await browser.newPage({ viewport: { width: 1280, height: 860 } });

const problems = [];
page.on("console", (message) => {
  if (message.type() === "error") problems.push(`console: ${message.text()}`);
});
page.on("pageerror", (error) => problems.push(`pageerror: ${error.message}`));

await page.goto("http://localhost:1420/", { waitUntil: "networkidle" });
await page.waitForFunction(
  () =>
    document
      .querySelector("#engine-text")
      ?.textContent?.startsWith("Engine ready"),
  { timeout: 30_000 },
);
await page.screenshot({ path: join(out, "01-empty.png"), fullPage: true });

await page.getByRole("button", { name: "Science worksheet" }).click();
await page.waitForFunction(
  () => {
    const output = document.querySelector("#output");
    return output && output.value.includes("# Image context");
  },
  { timeout: 90_000 },
);
await page.screenshot({ path: join(out, "02-worksheet.png"), fullPage: true });

const chip = await page.locator("#type-chips .chip").first().textContent();
const uncertainties = await page.locator("#uncertainty-list li").allTextContents();
const stages = await page.locator("#stages li").evaluateAll((items) =>
  items.map((i) => `${i.dataset.state}:${i.textContent?.trim()}`),
);

await page.getByRole("radio", { name: "Concise" }).click();
const concise = await page.locator("#output").inputValue();

await page.getByRole("radio", { name: "Text only" }).click();
const textOnly = await page.locator("#output").inputValue();
await page.screenshot({ path: join(out, "03-text-only.png"), fullPage: true });

await page.getByRole("radio", { name: "Detailed" }).click();
await page.fill("#question", "Explain what happens in week 3");
await page.getByRole("button", { name: "Update" }).click();
await page.waitForFunction(
  () => document.querySelector("#output")?.value.includes("## User's question"),
  { timeout: 90_000 },
);
await page.screenshot({ path: join(out, "04-question.png"), fullPage: true });
const questionInOutput = (
  await page.locator("#output").inputValue()
).includes("Explain what happens in week 3");

const beforeRotate = await page.locator("#preview-meta").textContent();
await page.getByRole("button", { name: "Rotate" }).click();
await page.waitForFunction(
  (before) => {
    const meta = document.querySelector("#preview-meta")?.textContent;
    const cancel = document.querySelector("#cancel");
    return meta !== before && cancel?.hasAttribute("hidden");
  },
  beforeRotate,
  { timeout: 90_000 },
);
const afterRotate = await page.locator("#preview-meta").textContent();
await page.screenshot({ path: join(out, "05-rotated.png"), fullPage: true });

const gallery = [];
for (const [label, file] of [
  ["Biology diagram", "06-diagram"],
  ["Line chart", "07-chart"],
  ["Error screenshot", "08-screenshot"],
]) {
  await page.getByRole("button", { name: "Clear" }).click();
  await page.getByRole("button", { name: label }).click();
  await page.waitForFunction(
    () => {
      const output = document.querySelector("#output");
      const cancel = document.querySelector("#cancel");
      return (
        (output?.value.includes("# Image context") || false) &&
        cancel?.hasAttribute("hidden")
      );
    },
    { timeout: 90_000 },
  );
  await page.screenshot({ path: join(out, `${file}.png`), fullPage: true });
  gallery.push({
    sample: label,
    chips: await page.locator("#type-chips .chip").allTextContents(),
    uncertainties: await page.locator("#uncertainty-list li").allTextContents(),
  });
}

const report = {
  engineText: await page.locator("#engine-text").textContent(),
  chip,
  stages,
  uncertainties,
  detailedHasTable: concise.includes("Week"),
  conciseLength: concise.length,
  textOnlyStartsCorrectly: textOnly.trimStart().startsWith("# Extracted text"),
  questionInOutput,
  problems,
  rotated: { before: beforeRotate, after: afterRotate },
  gallery,
  screenshots: out,
};

console.log(JSON.stringify(report, null, 2));
await browser.close();
