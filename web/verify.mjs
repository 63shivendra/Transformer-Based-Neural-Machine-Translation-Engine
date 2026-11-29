import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { chromium } from "playwright";

const url = process.argv[2];
assert(url, "Pass the demo URL.");
const fixtures = JSON.parse(readFileSync(new URL("../.cache/web-model/smoke.json", import.meta.url), "utf8"));
const executablePath = process.env.NMT_BROWSER_EXECUTABLE || undefined;
const browser = await chromium.launch({ executablePath });
try {
  const page = await browser.newPage({ viewport: { width: 390, height: 844 } });
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("console", (message) => {
    if (message.type() === "error") errors.push(message.text());
  });
  const response = await page.goto(url);
  assert(response?.ok(), `Unexpected page status ${response?.status()}`);
  await page.locator("#stats").waitFor({ state: "visible" });
  assert.equal(await page.locator("#bleu").textContent() !== "", true, "Expected measured BLEU");
  assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), "Mobile page overflows");

  for (const [index, fixture] of fixtures.entries()) {
    assert(fixture.expected.trim(), "The trained model should generate text");
    await page.locator("#input").fill(fixture.text);
    await page.locator("#beam").selectOption(String(fixture.beam));
    if (index === 0) {
      await page.getByRole("button", { name: "Cyclist" }).click();
    } else {
      await page.locator("#input").press("Control+Enter");
    }
    await page.locator('#output[lang="de"], #output.error').waitFor({ timeout: 90_000 }).catch((error) => {
      throw new Error(`${error.message}\n${errors.join("\n")}`, { cause: error });
    });
    assert.deepEqual(errors, [], "Browser errors while running the model");
    assert.equal(await page.locator("#output").textContent(), fixture.expected);
    assert.match(await page.locator("#meta").textContent(), /\d+(\.\d+)? ms · \d+ tokens/);
    console.log(`Verified beam size ${fixture.beam} matches PyTorch.`);
  }
} finally {
  await browser.close();
}
