// Headless check of the built site at 1280x800: `npm run build && npm run check:ui`.
//
// Serves dist/ with `vite preview` (which applies public/_headers, CSP included), loads
// each of the five routes directly, and enforces the no-slop gates:
//   /               >= 6 key rows above the fold, <= 40 words of non-data copy
//   /:owner/:name   leads with `platoskey pull owner/name`; every copy box is hub-generated;
//                   the score is stated against its reference; evidence links load
//   every page      no console errors, no failed requests, no images, gradients or emoji,
//                   at most two font families
// Set CHECK_UI_SHOTS=<dir> to keep screenshots. Uses the installed Chrome.

import { spawn } from 'node:child_process';
import { mkdir, readFile } from 'node:fs/promises';
import { chromium } from 'playwright-core';

const port = Number(process.env.CHECK_UI_PORT ?? 4179);
const origin = `http://127.0.0.1:${port}`;
const shots = process.env.CHECK_UI_SHOTS;
const web = new URL('../', import.meta.url);
const snapshot = JSON.parse(await readFile(new URL('src/data/registry.json', web), 'utf8'));

const failures = [];
const check = (ok, message) => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${message}`);
  if (!ok) failures.push(message);
};

const server = spawn('npx', ['vite', 'preview', '--host', '127.0.0.1', '--port', String(port), '--strictPort'], {
  cwd: web, stdio: ['ignore', 'pipe', 'pipe'],
});
let serverLog = '';
server.stdout.on('data', (chunk) => { serverLog += chunk; });
server.stderr.on('data', (chunk) => { serverLog += chunk; });

async function waitForServer() {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    try {
      if ((await fetch(origin)).ok) return;
    } catch {
      // Not listening yet.
    }
    await new Promise((resolve) => setTimeout(resolve, 100));
  }
  throw new Error(`vite preview did not start:\n${serverLog}`);
}

/** Facts every page must satisfy, measured in the page. */
const pageFacts = () => {
  const all = [...document.querySelectorAll('body *')];
  const visible = all.filter((element) => element.getClientRects().length > 0);
  const text = document.body.innerText;
  return {
    images: document.querySelectorAll('img, picture, video, canvas, svg').length,
    gradients: visible.filter((element) => getComputedStyle(element).backgroundImage !== 'none').length,
    emoji: (text.match(/\p{Extended_Pictographic}/gu) ?? []).filter((ch) => !'▲→×↗'.includes(ch)),
    fonts: [...new Set(visible.map((element) => getComputedStyle(element).fontFamily))],
    copyBoxes: [...document.querySelectorAll('.copy-block code')].map((element) => element.textContent),
    text,
  };
};

async function visit(browser, path, name) {
  const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
  const page = await context.newPage();
  const problems = [];
  page.on('console', (message) => { if (message.type() === 'error' || message.type() === 'warning') problems.push(`console ${message.type()}: ${message.text()}`); });
  page.on('pageerror', (error) => problems.push(`pageerror: ${error.message}`));
  page.on('requestfailed', (request) => problems.push(`request failed: ${request.url()}`));
  page.on('response', (response) => { if (response.status() >= 400) problems.push(`HTTP ${response.status()}: ${response.url()}`); });

  const response = await page.goto(origin + path, { waitUntil: 'networkidle' });
  await page.waitForSelector('main h1');
  const facts = await page.evaluate(pageFacts);
  if (shots) await page.screenshot({ path: `${shots}/${name}.png` });

  check(response.status() === 200, `${path} loads directly (HTTP ${response.status()})`);
  check((response.headers()['content-security-policy'] ?? '').includes("script-src 'self'"), `${path} is served with the CSP from _headers`);
  check(problems.length === 0, `${path} has no console errors, page errors or failed requests${problems.length ? `: ${problems.join(' | ')}` : ''}`);
  check(facts.images === 0, `${path} has no images or hero art`);
  check(facts.gradients === 0, `${path} has no gradients or background images`);
  check(facts.emoji.length === 0, `${path} has no emoji${facts.emoji.length ? `: ${facts.emoji.join('')}` : ''}`);
  check(facts.fonts.length <= 2, `${path} uses ${facts.fonts.length} font families (max 2)`);
  return { page, context, facts };
}

let browser;
try {
  if (shots) await mkdir(shots, { recursive: true });
  await waitForServer();
  browser = await chromium.launch({ channel: process.env.CHECK_UI_CHANNEL ?? 'chrome', headless: true });

  // Home
  {
    const { page, context } = await visit(browser, '/', 'home');
    const home = await page.evaluate(() => {
      const rows = [...document.querySelectorAll('[data-row]')];
      const aboveFold = rows.filter((row) => {
        const box = row.getBoundingClientRect();
        return box.top >= 0 && box.bottom <= window.innerHeight;
      }).length;
      const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
      const copy = [];
      for (let node = walker.nextNode(); node; node = walker.nextNode()) {
        const parent = node.parentElement;
        if (!parent || parent.closest('[data-row], script, style, time')) continue;
        copy.push(node.textContent);
      }
      for (const input of document.querySelectorAll('input[placeholder]')) copy.push(input.placeholder);
      const words = copy.join(' ').split(/\s+/).filter((word) => /[A-Za-z0-9]/.test(word));
      return { rows: rows.length, aboveFold, words, scrollable: document.documentElement.scrollHeight > window.innerHeight };
    });
    check(home.aboveFold >= 6, `/ shows ${home.aboveFold} key rows above the fold at 1280x800 (need >= 6; ${home.rows} total)`);
    check(home.words.length <= 40, `/ has ${home.words.length} words of non-data copy (max 40): ${home.words.join(' ')}`);
    check(await page.locator('form[role="search"] input').count() === 2, '/ has one search row with From model and To model');
    check((await page.locator('.tabs button').allTextContents()).join(',') === 'All,LLM,Embeddings,Vision', '/ has the four track tabs');

    // Filtering and client-side navigation.
    await page.getByRole('button', { name: 'Embeddings' }).click();
    const embeddings = snapshot.keys.filter((key) => key.track === 'embeddings').length;
    check(await page.locator('[data-row]').count() === embeddings, `Embeddings tab shows ${embeddings} rows`);
    await page.getByRole('button', { name: 'All' }).click();
    await page.getByLabel('From model').fill(snapshot.keys[0].donor_model.split('/').at(-1));
    const expected = snapshot.keys.filter((key) => key.donor_model.toLowerCase().includes(snapshot.keys[0].donor_model.split('/').at(-1).toLowerCase())).length;
    check(await page.locator('[data-row]').count() === expected, `From-model search narrows to ${expected} rows`);
    check(await page.locator('header a[href="https://github.com/ulukaya/platoskey"]').count() === 1, '/ links to the GitHub repository');
    check(await page.locator('header a[href="/new"]').count() === 0, '/ hides /new in static mode');
    await page.getByLabel('From model').fill('');
    await page.locator('[data-row] a').first().click();
    await page.waitForSelector('main h1');
    check(new URL(page.url()).pathname.split('/').length === 3, `clicking a row navigates to ${new URL(page.url()).pathname} without a reload`);
    await page.goBack();
    await page.waitForSelector('[data-row]');
    check(new URL(page.url()).pathname === '/', 'Back returns to /');
    await context.close();
  }

  // Key pages: every key in the snapshot. In static mode, ONLY the committed SciFact exemplar
  // offers local verify, load_key usage, and reproduce copy boxes (built strictly from the
  // validated card name and integers). All other 17 keys have 0 copy boxes because their
  // weights are either withheld (Gemma-2) or not tracked in git. Never pull, never --attest,
  // never bare pip install platoskey.
  const COMMITTED_EXEMPLAR = 'bge-base-to-minilm-query-scifact-index';
  const namePattern = '[a-z0-9][a-z0-9._-]{2,63}';
  const allowedCommand = new RegExp(`^(?:platoskey (?:verify|reproduce) registry/cards/${namePattern}\\.card\\.json`
    + `|from platoskey import load_key\\nkey = load_key\\("registry/cards/${namePattern}\\.card\\.json"\\)\\n[a-z_]+ = key\\.apply\\([a-z_]+\\)  # [a-z0-9 ,()>?-]+)$`);
  const generated = (key) => (key.name !== COMMITTED_EXEMPLAR ? [] : [
    `platoskey verify registry/cards/${key.name}.card.json`,
    `from platoskey import load_key\nkey = load_key("registry/cards/${key.name}.card.json")\n`,
    ...(key.card.evaluation.secondary_metrics?.['protocol.harness'] ? [`platoskey reproduce registry/cards/${key.name}.card.json`] : []),
  ]);
  for (const key of snapshot.keys) {
    const path = `/${key.owner}/${key.name}`;
    if (key.name !== COMMITTED_EXEMPLAR) {
      // Full layout checks on the committed exemplar; copy-box and no-dead-command rules on every other key.
      const context = await browser.newContext({ viewport: { width: 1280, height: 800 } });
      const page = await context.newPage();
      await page.goto(origin + path, { waitUntil: 'networkidle' });
      const boxes = await page.locator('.copy-block code').allTextContents();
      const expected = generated(key);
      check(boxes.length === expected.length && boxes.every((text, box) => text.startsWith(expected[box]) && allowedCommand.test(text)),
        `${path} offers exactly the expected local commands (${boxes.length} box(es))`);
      await context.close();
      continue;
    }
    const { page, context, facts } = await visit(browser, path, 'key');
    const order = await page.evaluate(() => {
      const top = (selector) => document.querySelector(selector)?.getBoundingClientRect().top ?? Infinity;
      return {
        pull: top('.copy-block'), chart: top('.chart'), repro: top('#repro-heading'), failure: top('#failure-heading'),
        file: top('#file-heading'), card: top('details'), chartRows: document.querySelectorAll('.chart-row').length,
        ci: document.querySelectorAll('.chart-ci').length,
      };
    });
    check(facts.copyBoxes[0] === `platoskey verify registry/cards/${key.name}.card.json`, `${path} leads with "${facts.copyBoxes[0]}"`);
    check(facts.copyBoxes.every((text) => allowedCommand.test(text)), `${path} copy boxes contain only site-generated local commands`);
    check(!facts.text.includes('platoskey pull ') && !facts.text.includes('--attest'), `${path} omits dead pull/--attest instructions in static mode`);
    check(generated(key).every((text, box) => facts.copyBoxes[box]?.startsWith(text)) && facts.copyBoxes.length === generated(key).length,
      `${path} offers local verify, usage and reproduce commands`);
    check(/\d+% of (self swap|old native|new native)/.test(facts.text) && facts.text.includes('(reference)'),
      `${path} states the score as a share of its reference`);
    const evidence = await page.locator('a[href^="/evidence/"]').evaluateAll((links) => links.map((link) => link.getAttribute('href')));
    const statuses = await Promise.all(evidence.map(async (href) => (await fetch(origin + href)).status));
    check(evidence.length > 0 && statuses.every((status) => status === 200), `${path} links ${evidence.length} evidence file(s) that all load`);
    check(order.pull < order.chart && order.chart < order.repro && order.repro < order.failure && order.failure < order.file && order.file < order.card,
      `${path} orders command, chart, reproduction, failure modes, file, Key Card`);
    check(order.chartRows === 1 + Object.keys(key.card.evaluation.baselines).length, `${path} charts the score and all ${order.chartRows - 1} baselines`);
    check(order.ci === (key.card.evaluation.ci_95 ? 1 : 0), `${path} draws the 95% CI`);
    check(facts.text.includes(key.artifact_sha256), `${path} shows the SHA-256`);
    check(!/--out-dir|\/Users\/|eval-llm|eval-embeddings/.test(facts.text), `${path} renders no author-supplied shell text`);
    await page.locator('details > summary').click();
    check(await page.locator('details table').count() >= 2, `${path} expands the Key Card provenance`);
    const [download] = await Promise.all([page.waitForEvent('download'), page.getByText('Download raw Key Card JSON').click()]);
    check(download.suggestedFilename() === `${key.name}.card.json`, `${path} downloads ${download.suggestedFilename()}`);
    await context.close();
  }

  // Elsewhere (static mode view of /requests)
  {
    const { page, context, facts } = await visit(browser, '/requests', 'requests');
    check((await page.locator('main h1').textContent()) === 'Reported elsewhere', '/requests renders as Reported elsewhere in static mode');
    check(await page.locator('main [data-row]').count() === snapshot.requests.length, `/requests lists ${snapshot.requests.length} attributed community reports`);
    check(!facts.text.includes('Request a key'), '/requests omits the disabled request form in static mode');
    await context.close();
  }

  // New (static mode notice; must never recommend unclaimed PyPI name)
  {
    const { page, context, facts } = await visit(browser, '/new', 'new');
    check((await page.locator('main h1').textContent()) === 'Static benchmark snapshot', '/new renders static snapshot notice');
    check(!facts.text.includes('pip install platoskey'), '/new never recommends unclaimed PyPI package name');
    check((facts.copyBoxes[0] ?? '').includes('github.com/ulukaya/platoskey.git'), '/new offers git install from GitHub');
    await context.close();
  }

  // Docs
  {
    const { page, context } = await visit(browser, '/docs', 'docs');
    const headings = (await page.locator('main h2').allTextContents()).join(' | ');
    check(['Key Card v0', 'Reproducing results locally', 'Closed-API models', 'About'].every((title) => headings.includes(title)), `/docs covers: ${headings}`);
    await context.close();
  }

  // Unknown addresses
  {
    const { page, context } = await visit(browser, '/no-such-page', 'missing');
    check((await page.locator('main h1').textContent()) === 'Not found', '/no-such-page renders the not-found page');
    await context.close();
  }
} catch (error) {
  failures.push(String(error?.stack ?? error));
  console.error(error);
} finally {
  await browser?.close();
  server.kill();
}

console.log(failures.length ? `\n${failures.length} check(s) failed` : '\nAll UI checks passed');
process.exit(failures.length ? 1 : 0);
