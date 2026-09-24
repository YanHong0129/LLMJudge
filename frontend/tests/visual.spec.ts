import { expect, test } from "@playwright/test";

/** The breakpoints the project cares about. */
const WIDTHS = [320, 768, 1024, 1440];

async function loadDashboard(page: import("@playwright/test").Page) {
  await page.goto("/");
  // Deterministic: wait for the verdict to be rendered from real API data,
  // rather than sleeping and hoping.
  await expect(page.locator(".verdict-word")).toBeVisible();
  await expect(page.locator(".case").first()).toBeVisible();
  // Fonts settle before screenshots, otherwise widths shift between runs.
  await page.evaluate(() => document.fonts.ready);
}

for (const width of WIDTHS) {
  test(`renders at ${width}px without horizontal overflow`, async ({ page }) => {
    await page.setViewportSize({ width, height: 1000 });
    await loadDashboard(page);

    await page.screenshot({
      path: `screenshots/dashboard-${width}.png`,
      fullPage: true,
    });

    const overflow = await page.evaluate(
      () => document.documentElement.scrollWidth - document.documentElement.clientWidth,
    );
    expect(overflow, "page must not scroll sideways").toBeLessThanOrEqual(0);
  });
}

test("the verdict and every case verdict are announced in the markup", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await loadDashboard(page);

  await expect(page.locator("h1")).toBeVisible();
  const cases = page.locator(".case");
  expect(await cases.count()).toBeGreaterThan(0);

  // Every tolerance band carries a text description for screen readers.
  const bands = page.locator("svg.band");
  const total = await bands.count();
  for (let index = 0; index < total; index += 1) {
    await expect(bands.nth(index)).toHaveAttribute("aria-label", /baseline .*candidate/);
  }
});

test("keyboard focus is visible on the run controls", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await loadDashboard(page);

  const button = page.locator(".run-button").first();
  await button.focus();
  await expect(button).toBeFocused();
  await page.screenshot({ path: "screenshots/focus-state.png" });
});

test("a prompt without {input} is refused with an explanation", async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await loadDashboard(page);

  await page.locator(".new-prompt-summary").click();
  await page.locator(".field-input").first().fill("no-placeholder");
  await page.locator(".field-textarea").fill("用一句話總結這篇股票新聞");
  await page.locator(".new-prompt button[type=submit]").click();

  // The API's own wording, which says what to change rather than just "invalid".
  const problem = page.locator(".field-problem");
  await expect(problem).toBeVisible();
  await expect(problem).toContainText("{input}");

  await page.screenshot({ path: "screenshots/new-prompt-error.png" });
});
