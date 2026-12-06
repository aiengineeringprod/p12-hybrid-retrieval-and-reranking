import { expect, test } from "@playwright/test";
import type { Page } from "@playwright/test";
import { fileURLToPath } from "node:url";
import { join } from "node:path";

const screenshotDirectory = process.env.P12_SCREENSHOT_DIR ||
  fileURLToPath(new URL("../../docs/screenshots", import.meta.url));

const FIXTURE_FILENAMES = [
  "leave-policy.md", "parental-leave.md", "remote-work.md", "expense-policy.md",
  "device-standard.md", "password-policy.md", "travel-policy.md", "security-incident.md",
];

async function openSearch(page: Page) {
  await page.getByRole("button", { name: "Hybrid Search", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Hybrid Search" })).toBeVisible();
}

test("loads the corpus, searches both ways, explains the evidence and documents the running application", async ({ page }) => {
  const key = process.env.P12_API_KEY;
  if (!key) throw new Error("P12_API_KEY is required for end-to-end testing");
  const failures: string[] = [];
  page.on("pageerror", (error) => failures.push(error.message));

  await page.goto("/");
  await page.getByLabel("API key", { exact: true }).fill(key);
  await page.getByRole("button", { name: "Connect", exact: true }).click();
  await expect(page.getByText("Connected workspace")).toBeVisible();

  // Corpus: load the eight-document fixture, then check that every document is listed with chunks.
  await page.getByRole("button", { name: "Corpus", exact: true }).click();
  await page.getByRole("button", { name: "Load fixture corpus (8 documents)", exact: true }).click();
  // Re-runs keep earlier documents, so check that each fixture document is listed rather than counting rows.
  for (const filename of FIXTURE_FILENAMES) {
    await expect(page.getByRole("button", { name: filename, exact: true })).toBeVisible({ timeout: 60000 });
  }
  await expect(page.locator(".stage-node")).toHaveCount(5);
  await page.screenshot({ path: join(screenshotDirectory, "corpus.png"), fullPage: true });

  // Hybrid search: the default query is a synonym query ("vacation" is not in the text).
  await openSearch(page);
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(page.getByTestId("search-outcome")).toContainText("reranked by fixture-coverage-v1", { timeout: 20000 });
  await expect(page.locator(".lanes .lane")).toHaveCount(4);
  await expect(page.locator('.lane[data-stage="dense"]')).toHaveAttribute("data-status", "completed");
  await expect(page.locator('.lane[data-stage="rerank"]')).toHaveAttribute("data-status", "completed");
  const hits = page.getByTestId("hit");
  await expect(hits.first()).toContainText("leave-policy.md");
  await expect(hits.first().getByTestId("final-score")).not.toBeEmpty();
  await page.screenshot({ path: join(screenshotDirectory, "hybrid-search.png"), fullPage: true });

  // Sparse-only mode skips the dense lane and says so.
  await page.getByLabel("Retrieval mode", { exact: true }).selectOption("sparse_only");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(page.locator('.lane[data-stage="dense"]')).toHaveAttribute("data-status", "skipped", { timeout: 20000 });
  await expect(page.locator('.lane[data-stage="sparse"]')).toHaveAttribute("data-status", "completed");

  // Evidence: the stored run is retrievable and records the hashed query, not the text.
  await page.getByLabel("Retrieval mode", { exact: true }).selectOption("hybrid");
  await page.getByRole("button", { name: "Search", exact: true }).click();
  await expect(page.getByTestId("search-outcome")).toBeVisible({ timeout: 20000 });
  await page.getByRole("button", { name: "Show stored evidence", exact: true }).click();
  await expect(page.getByTestId("evidence")).toContainText("query stored as hash");

  // Ingest a pasted note and confirm the second identical submission is recognised, not re-embedded.
  await page.getByRole("button", { name: "Corpus", exact: true }).click();
  await page.getByLabel("Filename").fill("travel-note.md");
  await page.getByLabel("Document text").fill("Hotel rates are capped at 180 dollars per night for business travel.");
  await page.getByRole("button", { name: "Start ingestion", exact: true }).click();
  await expect(page.locator(".outcome-line")).toContainText("Created", { timeout: 20000 });
  await page.getByRole("button", { name: "Start ingestion", exact: true }).click();
  await expect(page.locator(".outcome-line")).toContainText("Unchanged", { timeout: 20000 });

  await page.getByRole("button", { name: "Evaluation", exact: true }).click();
  await expect(page.locator('tr[data-mode="hybrid"]')).toBeVisible({ timeout: 20000 });
  await page.screenshot({ path: join(screenshotDirectory, "evaluation.png"), fullPage: true });

  await page.getByRole("button", { name: "About this Project", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Two retrievers disagree.", exact: false })).toBeVisible();
  await page.screenshot({ path: join(screenshotDirectory, "knowledge-base.png"), fullPage: true });
  await page.getByRole("button", { name: "Code Explained", exact: true }).click();
  await expect(page.locator(".source-code")).toContainText("class HybridSearch");
  await page.getByRole("button", { name: "Term Glossary", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Reciprocal rank fusion", exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Tools & Frameworks", exact: true }).click();
  await expect(page.getByRole("heading", { name: "pgvector (HNSW, cosine)", exact: true })).toBeVisible();

  await page.getByRole("button", { name: "API Explorer", exact: true }).click();
  await expect(page.locator(".api-list")).toContainText("/api/v1/search");
  await page.getByRole("button", { name: "Show interactive Swagger" }).click();
  await expect(page.frameLocator("iframe").locator(".swagger-ui")).toBeVisible();
  await page.screenshot({ path: join(screenshotDirectory, "api-explorer.png"), fullPage: true });

  await page.getByRole("button", { name: "Check My Understanding", exact: true }).click();
  for (const track of ["About this Project", "Hybrid Retrieval", "Fusion & Reranking", "Degradation & Evidence"]) {
    await page.locator(".tabs").getByRole("button", { name: track, exact: true }).click();
    await expect(page.locator(".question")).toHaveCount(7);
    const grade = page.getByRole("button", { name: "Check all 7 answers" });
    await expect(grade).toBeDisabled();
    for (let index = 0; index < 7; index += 1) {
      await page.locator("article.question").nth(index).getByRole("button").first().click();
    }
    await grade.click();
    await expect(page.getByRole("status")).toContainText("/ 7 correct");
  }
  await page.locator(".tabs").getByRole("button", { name: "About this Project", exact: true }).click();
  await page.screenshot({ path: join(screenshotDirectory, "understanding.png"), fullPage: true });

  await page.setViewportSize({ width: 390, height: 844 });
  await openSearch(page);
  expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
  await page.screenshot({ path: join(screenshotDirectory, "mobile.png"), fullPage: true });
  await page.setViewportSize({ width: 1440, height: 1100 });

  await page.getByRole("button", { name: "Disconnect", exact: true }).click();
  await expect(page.getByLabel("API key", { exact: true })).toBeVisible();
  expect(failures).toEqual([]);
});
