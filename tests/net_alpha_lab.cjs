const {chromium} = require('playwright');
const {pathToFileURL} = require('node:url');
const {resolve} = require('node:path');
const assert = require('node:assert/strict');
(async function test() {
  const browser = await chromium.launch({headless:true, executablePath:process.env.BROWSER_EXE});
  try {
    const page = await browser.newPage();
    const errors = [];
    page.on('pageerror', e => errors.push(e.message));
    await page.context().setOffline(true);
    await page.goto(pathToFileURL(resolve('docs/NET_ALPHA_LAB.html')).href);
    const check = async v => assert.equal(await page.textContent('#ret'), v);
    await check('88.92%');
    await page.fill('#slip','10');
    await check('80.32%');
    await page.fill('#slip','0');
    await page.selectOption('#fund','0');
    await check('50.85%');
    await page.selectOption('#fund','1');
    await page.selectOption('#year','2');
    await check('43.00%');
    assert.equal(await page.textContent('#ex5'), '-6.44%');
    await page.selectOption('#factor','mix75');
    await check('29.01%');
    assert.equal(await page.textContent('#ex5'), '8.55%');
    await page.selectOption('#fund','0');
    await page.fill('#slip','10');
    await check('18.04%');
    await page.fill('#slip','0');
    await page.selectOption('#fund','1');
    await page.selectOption('#factor','equal_mix');
    await check('44.37%');
    await page.setViewportSize({width:390,height:844});
    assert.equal(await page.locator('polyline').count(),2);
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth <= innerWidth));
    assert.deepEqual(errors,[]);
    console.log('Offline controls OK');
  } finally {
    await browser.close();
  }
})().catch(e=>{console.error(e);process.exitCode=1});
