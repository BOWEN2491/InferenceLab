/** Chromium smoke test against the native same-origin app and an independent bounded workload. */

import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { mkdtemp, mkdir, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createServer } from 'node:net';
import { setTimeout as pause } from 'node:timers/promises';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';

const root = fileURLToPath(new URL('../../', import.meta.url));
const python = process.env.FLIGHT_PYTHON || 'python';
const browserPath = process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE;
const out = process.env.FLIGHT_SCREENSHOTS ? resolve(process.env.FLIGHT_SCREENSHOTS)
  : await mkdtemp(join(tmpdir(), 'inferencelab-flight-'));
assert.ok(!out.startsWith(root), 'browser artifacts must be outside the checkout');
await mkdir(out, { recursive: true });

async function freePort() {
  const listener = createServer();
  await new Promise((res, rej) => listener.once('error', rej).listen(0, '127.0.0.1', res));
  const port = listener.address().port;
  await new Promise(res => listener.close(res));
  return port;
}

const port = process.env.FLIGHT_PORT || await freePort();
const url = 'http://127.0.0.1:' + port;
const environment = { ...process.env, PYTHONPATH: join(root, 'src'), PYTHONDONTWRITEBYTECODE: '1' };
const browser = await chromium.launch({ executablePath: browserPath, headless: true });
const all = [];
const methods = [];
const errors = [];

function command(module, args) {
  const child = spawn(python, ['-B', '-m', module, ...args], { cwd: root, env: environment, windowsHide: true });
  let output = '';
  child.stdout.on('data', value => { output += value; });
  child.stderr.on('data', value => { output += value; });
  const closed = new Promise((res, rej) => {
    child.once('error', rej);
    child.once('close', (code) => res({ code, output }));
  });
  return { child, closed };
}

async function within(promise, ms) {
  return await Promise.race([promise, pause(ms, 'timeout', { ref: false })]);
}

async function ready() {
  for (let tries = 0; tries < 100; tries++) {
    try {
      const response = await fetch(url + '/ready', { signal: AbortSignal.timeout(300) });
      if (response.ok) return;
    } catch { /* Native port may not have opened yet. */ }
    await pause(90);
  }
  throw new Error('Native Flight Recorder did not qualify workers');
}

async function start() {
  const stop = join(out, 'native-' + all.length + '.stop');
  const running = command('inferencelab.flight_recorder_server', [
    '--port', String(port), '--stop-file', stop, '--dist', process.env.FLIGHT_DIST || 'frontend/dist',
  ]);
  all.push({ ...running, stop });
  await ready();
  return all.at(-1);
}

async function shutdown(running) {
  if (running.child.exitCode !== null) return;
  await writeFile(running.stop, '');
  const result = await within(running.closed, 9_000);
  assert.notEqual(result, 'timeout', 'native shutdown exceeded its bound');
  assert.equal(result.code, 0, result.output);
}

function watch(page) {
  page.on('request', request => {
    methods.push({ path: new URL(request.url()).pathname, method: request.method(), origin: new URL(request.url()).origin });
  });
  page.on('pageerror', error => errors.push(String(error)));
  page.on('console', message => {
    // Chromium reports native SSE connection refused while the explicitly stopped server restarts.
    if (message.type() === 'error' && !/ERR_(CONNECTION_REFUSED|NETWORK_CHANGED)/.test(message.text())) {
      errors.push(message.text());
    }
  });
}

let traffic;
try {
  const initial = await start();
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 }, reducedMotion: 'reduce' });
  watch(page);
  await page.goto(url);
  await page.getByRole('heading', { name: 'Serving Flight Recorder' }).waitFor();
  assert.equal(await page.title(), 'InferenceLab — Serving Flight Recorder');
  await page.getByRole('status').filter({ hasText: 'Idle' }).waitFor();
  assert.equal(await page.locator('vite-error-overlay').count(), 0);
  const qualified = page.getByRole('button', { name: 'Inspect worker 1' });
  await qualified.focus();
  await page.keyboard.press('Enter');
  await page.getByRole('heading', { name: 'Worker detail' }).waitFor();
  const generation = await page.locator('.inspector .inspector-data dd').first().innerText();
  traffic = command('inferencelab.serving_cpu_demo', ['load', url, '--count', '210', '--rate', '29']);
  await page.getByRole('status').filter({ hasText: /^Live$/ }).waitFor();
  await page.locator('.event-list').first().getByRole('button', { name: /Route committed/ }).first().waitFor();
  await page.screenshot({ path: join(out, 'bench-live-1366.png') });
  await page.locator('.event-list').first().getByRole('button', { name: /Route committed/ }).first().click();
  await page.getByRole('heading', { name: 'Request detail' }).waitFor();
  await page.getByText('Eligible at selection').first().waitFor();
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: join(out, 'request-inspector-1366.png') });
  await page.setViewportSize({ width: 1366, height: 1350 });
  await page.getByLabel('Inspector', { exact: true }).screenshot({ path: join(out, 'routing-decision-detail.png') });
  await page.setViewportSize({ width: 1366, height: 768 });
  const sent = await within(traffic.closed, 20_000);
  assert.notEqual(sent, 'timeout');
  assert.equal(sent.code, 0, sent.output);
  assert.ok(JSON.parse(sent.output.trim()).success > 0, 'bounded load did not produce observed completions');
  await page.getByRole('status').filter({ hasText: 'Idle' }).waitFor();

  await shutdown(initial);
  await page.getByRole('status').filter({ hasText: /Disconnected|Reconnecting/ }).waitFor();
  await start();
  await page.getByRole('status').filter({ hasText: 'Idle' }).waitFor();
  await qualified.click();
  assert.notEqual(await page.locator('.inspector .inspector-data dd').first().innerText(), generation);

  const stale = await browser.newPage({ viewport: { width: 800, height: 640 } });
  await stale.addInitScript(() => {
    const native = window.fetch.bind(window);
    window.fetch = async (input, options) => {
      const response = await native(input, options);
      if (input !== '/api/v1/telemetry/stream' || !response.body) return response;
      const reader = response.body.getReader();
      let initial = true;
      options.signal.addEventListener('abort', () => { void reader.cancel().catch(() => undefined); }, { once: true });
      return new Response(new ReadableStream({ async pull(controller) {
        if (!initial) return new Promise(() => {});
        initial = false;
        const chunk = await reader.read();
        if (!chunk.done) controller.enqueue(chunk.value);
      } }), { status: response.status, headers: response.headers });
    };
  });
  await stale.clock.install();
  await stale.goto(url);
  await stale.getByRole('status').filter({ hasText: 'Idle' }).waitFor();
  await stale.clock.fastForward(16_000);
  await stale.getByRole('status').filter({ hasText: 'Stale' }).waitFor();
  await stale.close();

  await page.getByLabel('Observation source').selectOption('recorded');
  await page.getByRole('button', { name: /Play/ }).click();
  await page.getByText('Lease quarantined', { exact: true }).first().waitFor();
  await page.getByRole('button', { name: /Pause/ }).click();
  const quarantineAt = await page.evaluate(async () => {
    const data = await (await fetch('/evidence/flight-recorder.json')).json();
    return data.recording.find(row => row.event === 'lease_quarantined').data.published_at;
  });
  await page.locator('input[aria-label="Replay position"]').evaluate((element, time) => {
    const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value').set;
    setter.call(element, (time + 0.001).toFixed(3));
    element.dispatchEvent(new Event('input', { bubbles: true }));
    element.dispatchEvent(new Event('change', { bubbles: true }));
  }, quarantineAt);
  await page.getByRole('button', { name: /Lease quarantined/ }).first().click();
  assert.equal(await page.getByLabel('Authoritative serving counters').locator('div').nth(2).locator('strong').innerText(), '1');
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.screenshot({ path: join(out, 'fault-replay-1366.png') });
  await page.getByLabel('Observation source').selectOption('c3');
  await page.getByRole('heading', { name: 'Aggregate state replay' }).waitFor();
  for (const phase of ['c4', 'c5', 'c6']) {
    await page.getByLabel('Observation source').selectOption(phase);
    await page.getByRole('heading', { name: 'Request spans' }).waitFor();
  }

  await page.getByRole('link', { name: 'Evidence', exact: true }).click();
  await page.getByRole('heading', { name: 'Evidence ledger' }).waitFor();
  await page.getByRole('img', { name: /Paired 95 percent intervals/ }).waitFor();
  await page.locator('.recharts-surface').first().waitFor();
  await page.getByText('Clears envelope', { exact: true }).first().waitFor();
  await page.setViewportSize({ width: 1920, height: 1080 });
  await page.screenshot({ path: join(out, 'evidence-1920.png') });
  await page.getByLabel('Load point').selectOption('L2');
  assert.equal(await page.getByText('Clears envelope', { exact: true }).count(), 0);
  await page.getByRole('button', { name: /Gateway performance/ }).click();
  await page.getByRole('heading', { name: 'TCP_NODELAY comparison' }).waitFor();
  await page.getByRole('button', { name: /Telemetry overhead/ }).click();
  await page.getByRole('button', { name: 'Switch to light theme' }).click();
  assert.equal(await page.locator('html').getAttribute('data-theme'), 'light');
  await page.setViewportSize({ width: 390, height: 844 });
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
  await page.screenshot({ path: join(out, 'evidence-light-mobile.png') });
  assert.ok(methods.some(row => row.path === '/api/v1/telemetry/stream'));
  assert.ok(methods.some(row => row.path === '/metrics'));
  assert.ok(methods.every(row => row.method === 'GET' && row.origin === url), JSON.stringify(methods));
  assert.deepEqual(errors, []);
  await writeFile(join(out, 'browser-receipt.json'), JSON.stringify({
    url, browser: browser.version(), viewports: [[1366, 768], [1920, 1080], [390, 844]],
    traffic: JSON.parse(sent.output.trim()), getRequests: methods.length,
    result: 'PASS', reconnect: 'real server restart and fresh worker generation',
    stale: 'real initial snapshot with subsequent stream delivery deliberately held in Chromium',
  }, null, 2));
  console.log('Flight Recorder browser smoke passed at ' + url + ' · artifacts ' + out);
} finally {
  await browser.close();
  for (const server of all) await shutdown(server);
  if (traffic && traffic.child.exitCode === null) await within(traffic.closed, 20_000);
}
