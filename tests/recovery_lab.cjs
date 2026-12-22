// Optional isolated offline browser smoke test. Set BROWSER_EXE to an installed Chromium, if needed.
const {chromium} = require('playwright');
const {pathToFileURL} = require('node:url');
const {resolve} = require('node:path');
const assert = require('node:assert/strict');
(async function smoke() {
  const browser = await chromium.launch({headless: true, executablePath: process.env.BROWSER_EXE});
  try {
    const page = await browser.newPage({offline:true});
    const errors = [];
    page.on('pageerror', err => errors.push(err.message));
    page.on('request', r => { if (r.url().startsWith('http')) errors.push(r.url()); });
    await page.goto(pathToFileURL(resolve(__dirname, '../docs/RECOVERY_LAB.html')).href);
    for (const width of [1300,390]) {
      await page.setViewportSize({width, height:880});
      const tab = i => page.locator('nav button').nth(i).click();
      const overflow = () => page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
      await tab(0);
      assert.match(await page.locator('#rank').innerText(), /1065/);
      assert.equal(await overflow(), 0);
      await tab(1);
      await page.locator('#reset').click();
      assert.match(await page.locator('#observed').innerText(), /1655 \/ 1663/);
      await page.locator('#next').click();
      assert.match(await page.locator('#count').innerText(), /^2 /);
      await page.locator('#pool').selectOption('minute');
      await page.locator('#symbol').selectOption('ETHUSDT');
      assert.match(await page.locator('#observed').innerText(), /\/ 40/);
      await page.locator('#flag').selectOption('high');
      assert.ok(await page.locator('#tape .hot').count() > 0);
      assert.equal(await overflow(), 0);
      await tab(2);
      await page.locator('#book').selectOption('fixed');
      await page.locator('#cross').check();
      assert.match(await page.locator('#budget').innerText(), /5877/);
      assert.equal(await overflow(), 0);
      console.log('offline layout and filters OK', width);
    }
    assert.deepEqual(errors, []);
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
