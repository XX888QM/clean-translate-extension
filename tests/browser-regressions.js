// 可选浏览器验收。独立的临时配置只加载待测扩展，拦截网页与翻译请求，不接触日常配置。
const assert = require('node:assert/strict');
const path = require('node:path');
process.env.PW_CHROMIUM_ATTACH_TO_OTHER = '1';
const { chromium } = require('playwright');

const root = path.resolve(process.argv[2] || path.join(__dirname, '..'));
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

async function waitFor(read, message) {
    for (let i = 0; i < 100; i++) {
        if (await read()) return;
        await sleep(50);
    }
    throw new Error(message);
}

async function verify(ctx) {
    const worker = ctx.serviceWorkers()[0] || await ctx.waitForEvent('serviceworker', { timeout: 10000 });
    const pages = new Map();
    const errors = [];
    ctx.setDefaultTimeout(5000);
    ctx.on('weberror', event => errors.push(event.error().message));
    await ctx.route('**/*', route => {
        const url = route.request().url();
        if (url.startsWith('chrome-extension:')) return route.continue();
        if (!pages.has(url)) return route.abort();
        return route.fulfill({ contentType: 'text/html; charset=utf-8', body: pages.get(url) });
    });
    await worker.evaluate(() => {
        const words = { Yes: '是', Love: '爱', 'United States': 'USA', 'Order pending': '待处理',
            'Order shipped': '已发货', '保存内容': 'Save', '中文': 'Chinese' };
        self.requests = [];
        self.cancelled = false;
        self.fetch = async (url, { signal }) => {
            const parsed = new URL(url);
            const text = parsed.searchParams.get('q');
            if (!text || parsed.hostname !== 'translate.googleapis.com') throw new Error('未预期的供应商');
            self.requests.push(text);
            if (text === 'Waiting cancellation') {
                await new Promise(resolve => signal.addEventListener('abort', resolve, { once: true }));
                self.cancelled = true;
                signal.throwIfAborted();
            }
            if (text.includes('Waiting')) {
                await new Promise(resolve => setTimeout(resolve, 500));
                signal.throwIfAborted();
            }
            const result = text.split('\n').map(item => words[item] || '译-' + item).join('\n');
            return new Response(JSON.stringify([[[result, text]]]), { status: 200 });
        };
    });
    const calls = () => worker.evaluate(() => self.requests.flatMap(text => text.split('\n')));
    const reset = () => worker.evaluate(() => { self.requests.length = 0; });
    const settings = data => worker.evaluate(values => chrome.storage.local.set(values), data);
    const count = () => worker.evaluate(() => cacheCount());
    const send = (type, fields = {}) => worker.evaluate(async message => {
        const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
        return chrome.tabs.sendMessage(tab.id, message);
    }, { type, ...fields });
    const show = async (page, domain, body, title = '') => {
        const url = 'https://' + domain + '/' + pages.size;
        pages.set(url, '<!doctype html><html lang="en"><head><title>' + title + '</title></head><body>' + body + '</body></html>');
        await page.bringToFront();
        await page.goto(url);
        await waitFor(async () => (await send('GET_SITE_STATUS').catch(() => null))?.hostname === domain,
            '网页内容脚本没有就绪');
    };
    const open = async () => {
        const ready = ctx.waitForEvent('page', { predicate: p => p.url().endsWith('/popup.html') });
        await worker.evaluate(() => chrome.action.openPopup());
        const popup = await ready;
        await popup.waitForFunction(() => document.querySelector('#cacheSize').textContent.includes('条'));
        return popup;
    };
    const close = async popup => {
        if (popup.isClosed()) return;
        await Promise.all([popup.waitForEvent('close'), popup.evaluate(() => window.close()).catch(() => {})]);
    };
    const page = ctx.pages()[0];
    const expectText = (selector, value) => page.waitForFunction(
        ([sel, text]) => document.querySelector(sel)?.textContent === text, [selector, value]);
    const selected = async selector => {
        await page.locator(selector).dblclick({ position: { x: 15, y: 8 } });
        assert.ok((await page.evaluate(() => getSelection().toString())).length >= 2);
        await sleep(350);
    };
    const append = text => page.evaluate(value => {
        const el = document.createElement('span');
        el.id = 'added';
        el.textContent = value;
        document.body.append(el);
    }, text);

    const fixture = '<p id="yes">Yes</p><p id="love">Love</p><p id="us">United States</p>' +
        '<p id="order" title="Old label">Order pending</p><div hidden id="closed"><p>Hidden content</p></div>' +
        '<div style="display:none"><b title="Hidden label">Another hidden</b></div>' +
        '<div style="opacity:0">Invisible words</div><span style="visibility:hidden">Invisible phrase</span>' +
        '<details><summary>Summary</summary>Closed plain text<details><summary>Inner summary</summary>Details text</details></details>' +
        '<pre><code><span title="Nested label">Nested words</span></code></pre>' +
        '<input id="input"><textarea id="area"></textarea><div id="editor" contenteditable></div>' +
        '<div id="custom" role="textbox" tabindex="0">Privatefield</div>';
    await settings({ target_lang: 42, translate_engine: 'invalid' });
    await show(page, 'invalid.test', '<p>Original text</p>');
    const invalidSettings = await open();
    await invalidSettings.waitForFunction(() =>
        ['targetLangSelect', 'engineSelect'].every(id => document.getElementById(id).value === ''));
    await invalidSettings.locator('#translateBtn').click();
    assert.match(await invalidSettings.locator('#status').innerText(), /请先选择/);
    assert.deepEqual(await calls(), []);
    await invalidSettings.locator('#targetLangSelect').selectOption('zh-CN');
    await invalidSettings.locator('#engineSelect').selectOption('google_free');
    await invalidSettings.waitForFunction(() =>
        ['targetLangSelect', 'engineSelect'].every(id => !document.getElementById(id).disabled));
    await invalidSettings.locator('#translateBtn').click();
    await expectText('p', '译-Original text');
    await close(invalidSettings);
    await reset();
    await show(page, 'selection.test', '<p>First <span style="opacity:0">Hidden</span> Last</p>');
    const mixed = await page.evaluate(() => {
        getSelection().selectAllChildren(document.querySelector('p'));
        return getSelection().toString();
    });
    assert.match(mixed, /Hidden/);
    await send('TRANSLATE_SELECTION', { text: mixed });
    assert.deepEqual(await calls(), []);
    assert.equal(await page.locator('#yx-selection-popup').isVisible(), false);
    const switchSelection = async mode => {
        const panel = await open();
        const select = panel.locator('#selectionModeSelect');
        await select.selectOption(mode);
        await panel.waitForFunction(value => {
            const input = document.getElementById('selectionModeSelect');
            return !input.disabled && input.value === value;
        }, mode);
        await close(panel);
    };
    await switchSelection('click');
    const previousSize = page.viewportSize();
    await page.setViewportSize({ width: 320, height: 400 });
    await show(page, 'layout.test', '<p style="position:fixed;left:12px;bottom:12px;margin:0;font:16px/20px monospace">' +
        'First selected line of words.<br>Second selected line of words.</p>');
    await page.mouse.move(16, 356);
    await page.mouse.down();
    await page.evaluate(() => getSelection().selectAllChildren(document.querySelector('p')));
    await page.mouse.up();
    await page.waitForSelector('#yx-selection-trigger');
    assert.ok(await page.evaluate(() => {
        const lines = [...getSelection().getRangeAt(0).getClientRects()];
        const b = document.getElementById('yx-selection-trigger').getBoundingClientRect();
        return lines.length >= 2 && b.left >= 0 && b.top >= 0 && b.right <= innerWidth && b.bottom <= innerHeight &&
            lines.every(r => b.right <= r.left || b.left >= r.right || b.bottom <= r.top || b.top >= r.bottom);
    }));
    assert.deepEqual(await calls(), []);
    await page.setViewportSize(previousSize);
    await show(page, 'click.test', '<p id="one">Sample</p><p id="two">Another</p><input id="editable" value="Private">');
    const trigger = page.locator('#yx-selection-trigger');
    const result = page.locator('#yx-selection-popup .yx-popup-result');
    await selected('#one');
    await trigger.waitFor();
    assert.equal(await trigger.innerText(), '译');
    assert.ok(await trigger.evaluate(el => {
        const button = el.getBoundingClientRect();
        const range = getSelection().getRangeAt(0).getBoundingClientRect();
        return button.right <= innerWidth && button.bottom <= innerHeight && button.left >= 0 && button.top >= 0 &&
            (button.left >= range.right || button.right <= range.left || button.top >= range.bottom || button.bottom <= range.top);
    }));
    await trigger.evaluate(el => el.click());
    assert.deepEqual(await calls(), []);
    await page.evaluate(() => document.dispatchEvent(new Event('copy')));
    await trigger.waitFor({ state: 'detached' });
    await selected('#one');
    await trigger.waitFor();
    await page.evaluate(() => getSelection().selectAllChildren(document.querySelector('#two')));
    await trigger.waitFor({ state: 'detached' });
    await selected('#one');
    await page.keyboard.press('Escape');
    assert.equal(await trigger.count(), 0);
    await selected('#one');
    await page.mouse.click(5, 5);
    assert.equal(await trigger.count(), 0);
    await selected('#one');
    await settings({ selection_translate_mode: 'off' });
    await trigger.waitFor({ state: 'detached' });
    await settings({ selection_translate_mode: 'click' });
    await selected('#editable');
    assert.equal(await trigger.count(), 0);
    await selected('#two');
    await trigger.waitFor();
    assert.deepEqual(await calls(), []);
    await trigger.click();
    await result.waitFor();
    assert.deepEqual(await calls(), ['Another']);
    await page.keyboard.press('Escape');
    await reset();
    await settings({ site_preferences: { 'click.test': 'never' } });
    await selected('#one');
    assert.equal(await trigger.count(), 0);
    await settings({ site_preferences: {} });
    await show(page, 'mail.test', '<p>Mailbox</p>');
    await selected('p');
    assert.equal(await trigger.count(), 0);
    assert.deepEqual(await calls(), []);
    await switchSelection('off');
    const longText = 'Once upon a time. '.repeat(120).trim();
    await show(page, 'paragraph.test', '<style>button{display:block;width:100%}</style><p id="prev">Previous paragraph</p>' +
        '<p id="target">Read <a id="inside" href="/other">this</a> <strong>paragraph</strong>.' +
        '<span hidden>Private</span><span contenteditable>Draft</span><code>Code</code></p>' +
        '<p id="long">' + longText + '</p><p id="stale">Waiting paragraph</p>');
    await selected('#prev');
    assert.equal(await trigger.count(), 0);
    assert.deepEqual(await calls(), []);
    const rightClick = selector => page.locator(selector).click({ button: 'right' });
    await rightClick('#inside');
    assert.deepEqual(await calls(), []);
    await send('TRANSLATE_PARAGRAPH');
    await result.waitFor();
    assert.deepEqual(await calls(), ['Read this paragraph.']);
    assert.match(await result.innerText(), /译-Read this paragraph/);
    assert.equal(await result.getByText('复制译文').isVisible(), true);
    assert.equal(await page.locator('#inside').getAttribute('href'), '/other');
    assert.equal(await page.locator('#inside').innerText(), 'this');
    assert.equal((await send('GET_TRANSLATION_STATUS')).outcome, null);
    await page.getByRole('button', { name: '关闭', exact: true }).click();
    await reset();
    await rightClick('#long');
    await send('TRANSLATE_PARAGRAPH');
    await result.waitFor();
    assert.ok((await calls()).length > 1);
    assert.equal((await calls()).join(' '), longText);
    assert.ok((await result.innerText()).replaceAll('译-', '').includes(longText));
    assert.equal(await page.locator('#long').textContent(), longText);
    assert.ok(await result.evaluate(el => {
        const box = el.getBoundingClientRect();
        const text = el.querySelector('.yx-result-text');
        text.scrollTop = text.scrollHeight;
        const [copy, close] = [...el.querySelectorAll('button')].map(button => button.getBoundingClientRect());
        return box.top >= 0 && box.bottom <= innerHeight && box.right <= innerWidth && box.left >= 0 &&
            text.scrollTop > 0 && copy.top === close.top && copy.right < close.left && close.bottom <= innerHeight;
    }));
    await page.keyboard.press('Escape');
    await reset();
    await rightClick('#stale');
    await page.locator('#stale').evaluate(el => { el.textContent = 'Changed after menu'; });
    await send('TRANSLATE_PARAGRAPH');
    await page.getByText('段落内容已变化，请重新右键翻译').waitFor();
    assert.deepEqual(await calls(), []);
    await page.keyboard.press('Escape');
    await rightClick('[contenteditable]');
    await send('TRANSLATE_PARAGRAPH');
    assert.deepEqual(await calls(), []);
    await page.locator('#stale').evaluate(el => { el.textContent = 'Waiting paragraph'; });
    await rightClick('#stale');
    await send('TRANSLATE_PARAGRAPH');
    await waitFor(async () => (await calls()).includes('Waiting paragraph'), '段落翻译未发出');
    await page.keyboard.press('Escape');
    await sleep(600);
    assert.equal(await result.isVisible(), false);
    assert.equal(await worker.evaluate(() => pageRequests.size), 0);
    await show(page, 'blocks.test', '<div><span id="block" style="display:block">First</span>' +
        '<span style="display:block">Second</span></div>' +
        '<div style="white-space:pre-wrap" id="lines">Alpha\n\nBravo</div>' +
        '<div><span id="small">Short</span><br><br>' + 'x'.repeat(20001) + '</div>' +
        '<div id="huge">' + 'x'.repeat(20001) + '</div>');
    for (const [selector, y, expected] of [
        ['#block', 5, 'First'], ['#lines', 5, 'Alpha'], ['#lines', 41, 'Bravo'], ['#small', 5, 'Short']
    ]) {
        await reset();
        await page.locator(selector).click({ button: 'right', position: { x: 8, y } });
        await send('TRANSLATE_PARAGRAPH');
        await result.waitFor();
        assert.deepEqual(await calls(), [expected], selector);
        await page.keyboard.press('Escape');
    }
    await reset();
    await page.locator('#huge').click({ button: 'right', position: { x: 8, y: 5 } });
    await send('TRANSLATE_PARAGRAPH');
    await page.getByText(/本段超过 20000/).waitFor();
    assert.deepEqual(await calls(), []);
    await show(page, 'oneoff.test', '<p>Only this paragraph</p><p>Leave this alone</p>');
    await settings({ site_preferences: { 'oneoff.test': 'never' } });
    await rightClick('p:first-child');
    await send('TRANSLATE_PARAGRAPH');
    await result.waitFor();
    assert.deepEqual(await calls(), ['Only this paragraph']);
    await page.keyboard.press('Escape');
    await settings({ site_preferences: {} });
    await switchSelection('auto');
    await reset();
    await show(page, 'plain.test', fixture, 'Sample title');
    await selected('#custom');
    await send('TRANSLATE_SELECTION', { text: 'Privatefield' });
    await rightClick('#custom');
    await send('TRANSLATE_PARAGRAPH');
    assert.deepEqual(await calls(), []);
    for (const id of ['#input', '#area', '#editor']) {
        await page.locator(id).fill('Sampledraft');
        await selected(id);
        assert.deepEqual(await calls(), [], '编辑区划词不得发送');
        await send('TRANSLATE_SELECTION', { text: 'Sampledraft' });
    }
    await page.keyboard.press('Escape');
    let popup = await open();
    const glossary = popup.getByRole('button', { name: '自定义术语表' });
    await glossary.press('Enter');
    assert.equal(await glossary.getAttribute('aria-expanded'), 'true');
    await popup.getByLabel('触发词', { exact: true }).fill('x'.repeat(180));
    await popup.getByLabel('错误译文', { exact: true }).fill('旧词');
    await popup.getByLabel('正确译文', { exact: true }).fill('新词');
    await popup.locator('#glossaryAddBtn').click();
    await popup.locator('.glossary-item').waitFor();
    assert.ok(await popup.locator('#glossaryList').evaluate(el => el.scrollWidth <= el.clientWidth));
    await popup.locator('.glossary-item .del-btn').click();
    await popup.locator('.glossary-item').waitFor({ state: 'detached' });
    await glossary.press('Space');
    assert.equal(await glossary.getAttribute('aria-expanded'), 'false');
    await popup.locator('#bilingualToggle').focus();
    assert.ok(await popup.locator('#bilingualToggle + .slider').evaluate(el => getComputedStyle(el).outlineStyle !== 'none'));
    await popup.locator('#translateBtn').click();
    await expectText('#yes', '是');
    await popup.waitForFunction(() => document.getElementById('status').textContent.includes('翻译完成'));
    assert.deepEqual((await calls()).sort(), ['Yes', 'Love', 'United States', 'Order pending', 'Summary', 'Old label', 'Sample title'].sort());
    await expectText('#us', 'USA');
    await expectText('#love', '爱');
    assert.equal(await page.title(), '译-Sample title');
    assert.equal(await page.getAttribute('#order', 'title'), '译-Old label');
    assert.equal(await popup.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
    await page.evaluate(() => {
        document.getElementById('order').firstChild.nodeValue = 'Order shipped';
        document.getElementById('order').title = 'New label';
        document.title = 'New title';
    });
    await popup.locator('#restoreBtn').click();
    await expectText('#yes', 'Yes');
    await expectText('#us', 'United States');
    await expectText('#love', 'Love');
    await expectText('#order', 'Order shipped');
    assert.equal(await page.title(), 'New title');
    assert.equal(await page.getAttribute('#order', 'title'), 'New label');
    console.log('通过：真实弹窗、输入保护、隐藏/折叠/代码过滤、单字及大写还原、网页更新保护');

    await popup.locator('#sitePrefsDetails > summary').click();
    await popup.getByText('暂无网站偏好', { exact: true }).waitFor();
    await popup.locator('#sitePrefAutoBtn').click();
    const row = host => popup.locator('#sitePrefsList > li[data-site-host="' + host + '"]');
    await row('plain.test').getByText('自动翻译', { exact: true }).waitFor();
    await popup.locator('#translateBtn').click();
    await expectText('#yes', '是');
    await popup.waitForFunction(() => document.getElementById('status').textContent.includes('翻译完成'));
    await row('plain.test').locator('[data-site-action="never"]').click();
    await popup.waitForFunction(() => document.getElementById('sitePreferenceStatus').textContent.includes('从不'));
    await expectText('#yes', 'Yes');
    assert.equal(await popup.locator('#status').innerText(), '准备就绪');
    const longHost = 'long-'.repeat(10) + 'example.test';
    await settings({ site_preferences: { 'plain.test': 'never', 'mail.test': 'auto', [longHost]: 'never' },
        whitelist_domains: ['before.test'], excluded_domains: ['before.test'] });
    await row('mail.test').waitFor();
    assert.equal(await row('mail.test').locator('[data-site-action="auto"]').isDisabled(), true);
    assert.equal(await row(longHost).locator('.site-prefs-domain').getAttribute('title'), longHost);
    assert.ok(await popup.evaluate(() => document.querySelector('#sitePrefsList').scrollWidth <=
        document.querySelector('#sitePrefsList').clientWidth));
    await row('before.test').locator('[data-site-action="clear"]').click();
    await row('before.test').waitFor({ state: 'detached' });
    const lists = await worker.evaluate(() => chrome.storage.local.get(['whitelist_domains', 'excluded_domains']));
    assert.deepEqual(lists, { whitelist_domains: [], excluded_domains: [] });
    await row(longHost).locator('[data-site-action="auto"]').click();
    await row(longHost).getByText('自动翻译', { exact: true }).waitFor();
    await row(longHost).locator('[data-site-action="clear"]').click();
    await row(longHost).waitFor({ state: 'detached' });
    await popup.locator('#sitePrefsDetails > summary').click();
    assert.equal(await popup.locator('#sitePrefsList').isVisible(), false);
    console.log('通过：网站偏好空状态、双向联动、旧名单清除、敏感站限制、长域名与折叠');
    await close(popup);
    await reset();
    await selected('#yes');
    assert.deepEqual(await calls(), []);
    await send('TRANSLATE_SELECTION', { text: 'Yes' });
    await page.waitForSelector('#yx-selection-popup .yx-popup-result');
    assert.deepEqual(await calls(), ['Yes'], '仍可从右键菜单明确翻译普通文本');
    await page.keyboard.press('Escape');
    await send('START_TRANSLATE');
    await expectText('#order', '已发货');
    await append('Later content');
    await settings({ site_preferences: { 'plain.test': 'never', 'other.test': 'auto' } });
    await sleep(450);
    await expectText('#order', '已发货');
    assert.ok(!(await calls()).includes('Later content'));
    await settings({ site_preferences: { 'example.test': 'never' }, translate_mode: 'auto_all' });
    await reset();
    await show(page, 'example.test.', '<p>Private</p>');
    await selected('p');
    assert.deepEqual(await calls(), []);
    popup = await open();
    await popup.getByText('从不自动翻译', { exact: true }).first().waitFor();
    await close(popup);
    await settings({ site_preferences: {}, translate_mode: 'auto_all' });
    await show(page, 'mail.test', '<p>Mailbox</p>');
    await reset();
    await selected('p');
    assert.deepEqual(await calls(), []);
    popup = await open();
    await popup.waitForFunction(() => document.querySelector('#sitePreferenceStatus').textContent.includes('敏感站点'));
    assert.equal(await popup.locator('#sitePrefAutoBtn').isDisabled(), true);
    await popup.locator('#translateBtn').click();
    await expectText('p', '译-Mailbox');
    await close(popup);
    await append('New message');
    await sleep(500);
    assert.deepEqual(await calls(), ['Mailbox']);
    console.log('通过：从不翻译、其他域名设置互不影响、敏感站显式翻译仅一次');

    await reset();
    await show(page, 'empty.test', '');
    await waitFor(async () => (await send('GET_TRANSLATION_STATUS')).outcome?.total === 0, '空首屏未完成');
    await append('Order pending');
    await expectText('#added', '待处理');
    await page.locator('#added').evaluate(el => {
        el.title = 'Updated title';
        el.setAttribute('aria-label', 'Updated label');
    });
    await page.waitForFunction(() => {
        const el = document.getElementById('added');
        return el.title === '译-Updated title' && el.getAttribute('aria-label') === '译-Updated label';
    });
    await sleep(350);
    assert.equal((await calls()).filter(text => text === 'Updated label').length, 1);
    assert.equal((await calls()).some(text => text.startsWith('译-')), false);
    await page.evaluate(() => { document.getElementById('added').firstChild.nodeValue = 'Order shipped'; });
    await expectText('#added', '已发货');
    await page.evaluate(() => { document.body.append(document.createTextNode('Direct text')); });
    await page.waitForFunction(() => document.body.textContent.includes('译-Direct text'));
    await page.evaluate(() => {
        const container = document.createElement('div');
        container.hidden = true;
        container.id = 'folded';
        container.textContent = 'Folded words';
        document.body.append(container);
    });
    await sleep(350);
    assert.ok(!(await calls()).includes('Folded words'));
    await page.evaluate(() => { document.getElementById('folded').hidden = false; });
    await expectText('#folded', '译-Folded words');
    await reset();
    await page.evaluate(() => { document.getElementById('folded').hidden = true; });
    await settings({ bilingual_mode: true });
    await expectText('#folded', '译-Folded words\nFolded words');
    await settings({ bilingual_mode: false });
    await expectText('#folded', '译-Folded words');
    await page.evaluate(() => { document.getElementById('folded').hidden = false; });
    await sleep(420);
    assert.deepEqual(await calls(), []);
    await page.evaluate(() => { document.body.append(document.createTextNode('Queued text')); });
    await send('RESTORE_ORIGINAL');
    await sleep(500);
    await expectText('#added', 'Order shipped');
    assert.equal(await page.getAttribute('#added', 'title'), 'Updated title');
    assert.equal(await page.getAttribute('#added', 'aria-label'), 'Updated label');
    assert.deepEqual(await calls(), [], '还原后不得再发排队内容');
    console.log('通过：空首屏、动态文本、折叠展开、双语切换、还原取消待执行任务');

    await show(page, 'automatic.test', '<p>Auto page</p>');
    await expectText('p', '译-Auto page');
    await reset();
    popup = await open();
    await popup.waitForFunction(() => !document.querySelector('#translateModeSelect').disabled);
    await popup.locator('#translateModeSelect').selectOption('manual');
    await popup.waitForFunction(() => document.querySelector('#status').textContent.includes('翻译模式已保存'));
    assert.equal(await popup.locator('#translateModeSelect option:checked').innerText(), '默认手动');
    assert.match(await popup.locator('#whitelistHint').innerText(), /仍会自动翻译/);
    for (const colorScheme of ['light', 'dark']) {
        await popup.emulateMedia({ colorScheme });
        const ratios = await popup.evaluate(() => {
            const luminance = rgb => rgb.match(/\d+/g).slice(0, 3).reduce((sum, value, index) => {
                const c = Number(value) / 255;
                return sum + [0.2126, 0.7152, 0.0722][index] * (c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
            }, 0.05);
            const background = luminance(getComputedStyle(document.body).backgroundColor);
            return ['.mode-hint', '#whitelistHint', '.api-key-hint', '.glossary-hint'].map(selector => {
                const text = luminance(getComputedStyle(document.querySelector(selector)).color);
                return Math.max(text, background) / Math.min(text, background);
            });
        });
        assert.ok(ratios.every(value => value >= 4.5), colorScheme + ' 提示文字对比度不足');
    }
    await close(popup);
    await expectText('p', 'Auto page');
    await append('Manual now');
    await sleep(400);
    assert.deepEqual(await calls(), [], '撤销自动模式后不应发送新增内容');
    await settings({ target_lang: 'en' });
    await show(page, 'language.test', '<p title="保存内容">中文</p>');
    await reset();
    await selected('p');
    await page.waitForSelector('#yx-selection-popup .yx-popup-result');
    assert.deepEqual(await calls(), ['中文']);
    await page.keyboard.press('Escape');
    await page.waitForSelector('#yx-selection-popup', { state: 'hidden' });
    await send('START_TRANSLATE');
    await expectText('p', 'Chinese');
    assert.equal(await page.getAttribute('p', 'title'), 'Save');
    await send('RESTORE_ORIGINAL');
    assert.equal(await page.getAttribute('p', 'title'), '保存内容');
    console.log('通过：中文划词、非中文目标的中文属性及还原');

    await settings({ target_lang: 'zh-CN' });
    await show(page, 'cache.test', '<p>Stored value</p>');
    await send('START_TRANSLATE');
    await expectText('p', '译-Stored value');
    await sleep(700);
    assert.ok(await count() > 0);
    const other = await ctx.newPage();
    await show(other, 'other.test', '<p>Stored value</p>');
    await reset();
    await send('START_TRANSLATE');
    await other.waitForFunction(() => document.querySelector('p').textContent === '译-Stored value');
    assert.deepEqual(await calls(), [], '新标签页应能读到已存结果');
    popup = await open();
    await popup.locator('#retranslateBtn').click();
    await waitFor(async () => (await calls()).includes('Stored value'), '未触发强制翻译');
    await popup.locator('#clearCacheBtn').click();
    await popup.waitForFunction(() => document.getElementById('clearCacheBtn').textContent === '已清除');
    await sleep(700);
    assert.equal(await count(), 0);
    const importCache = async (entries, expected) => {
        const picker = popup.waitForEvent('filechooser');
        await popup.locator('#importCacheBtnTrigger').click();
        await (await picker).setFiles({
            name: 'cache.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(entries))
        });
        await popup.waitForFunction(value => document.querySelector('#cacheImportStatus').textContent === value, expected);
    };
    await importCache({ a: 1, b: false }, '没有可导入的缓存，跳过 2 条无效记录');
    assert.equal(await count(), 0);
    const importedKey = JSON.stringify([2, 'zh-CN', 'google_free', 'Imported text']);
    await importCache({ [importedKey]: '导入的译文', bad: '无效' }, '已导入 1 条缓存，跳过 1 条无效记录');
    assert.equal(await count(), 1);
    const exported = await worker.evaluate(() => cacheGetAll());
    assert.deepEqual(exported, { [importedKey]: '导入的译文' });
    await importCache(exported, '已导入 1 条缓存');
    assert.equal(await count(), 1);
    const storedKey = JSON.stringify([2, 'zh-CN', 'google_free', 'Stored value']);
    await importCache({ [storedKey]: '后导入的结果', invalid: null }, '已导入 1 条缓存，跳过 1 条无效记录');
    await reset();
    await popup.locator('#restoreBtn').click();
    await popup.locator('#translateBtn').click();
    await other.waitForFunction(() => document.querySelector('p').textContent === '后导入的结果');
    assert.deepEqual(await calls(), []);
    const downloaded = popup.waitForEvent('download');
    await popup.locator('#exportCacheBtn').click();
    const file = await downloaded;
    assert.equal(file.suggestedFilename(), 'yx-translate-cache.json');
    const records = JSON.parse(await require('node:fs/promises').readFile(await file.path(), 'utf8'));
    assert.equal(records[storedKey], '后导入的结果');
    await file.delete();
    await popup.locator('#clearCacheBtn').click();
    await popup.waitForFunction(() => !document.querySelector('#cacheImportStatus').textContent);
    assert.equal(await count(), 0);
    await close(popup);
    await page.bringToFront();
    await reset();
    await send('START_TRANSLATE');
    await waitFor(async () => (await calls()).includes('Stored value'), '清除后另一标签页仍命中旧缓存');
    console.log('通过：真实 IndexedDB 跨标签页命中、弹窗清除及延迟写入失效');

    const legacy = await worker.evaluate(async () => {
        const db = await openCacheDB();
        const transaction = db.transaction('translations', 'readwrite');
        transaction.objectStore('translations').put('旧译文', 'old-key');
        await new Promise((resolve, reject) => {
            transaction.oncomplete = resolve;
            transaction.onabort = () => reject(transaction.error);
        });
        const read = () => new Promise((resolve, reject) => {
            const request = db.transaction('translations').objectStore('translations').get('old-key');
            request.onsuccess = () => resolve(request.result);
            request.onerror = () => reject(request.error);
        });
        await cleanupCache();
        const record = await read();
        const now = Date.now;
        try {
            Date.now = () => record.t + 86400000;
            await cleanupCache();
            const unchanged = await read();
            Date.now = () => record.t + 31 * 86400000;
            await cleanupCache();
            return [record.v, Number.isFinite(record.t), unchanged.t === record.t, (await read()) === undefined];
        } finally { Date.now = now; }
    });
    assert.deepEqual(legacy, ['旧译文', true, true, true]);
    const partial = await worker.evaluate(async () => {
        const text = 'First line\nSecond line';
        const key = translationCacheKey(text, 'fr', 'google_free');
        await cachePutBatch({ [key]: 'Première ligne' });
        return cacheGetBatch({ texts: [text], targetLang: 'fr', engine: 'google_free' });
    });
    assert.deepEqual(partial, {});
    console.log('通过：旧值只补一次时间戳，模拟经过 31 天后按期淘汰');

    await show(page, 'delay.test', '<p>Waiting example</p>');
    await reset();
    await send('START_TRANSLATE');
    await waitFor(async () => (await calls()).length > 0, '延迟请求未发出');
    await page.evaluate(() => { document.querySelector('p').firstChild.nodeValue = 'Different value'; });
    await sleep(560);
    assert.equal((await send('GET_TRANSLATION_STATUS')).outcome?.completed, 0);
    await expectText('p', 'Different value');
    await send('RESTORE_ORIGINAL');
    await expectText('p', 'Different value');
    console.log('通过：翻译中网页更新，旧结果不会回写或报成功');
    await show(page, 'replacement.test', '<p>Waiting original body</p>', 'Waiting original body');
    await page.evaluate(() => getSelection().selectAllChildren(document.querySelector('p')));
    await send('TRANSLATE_SELECTION', { text: 'Waiting original body' });
    await page.waitForSelector('#yx-selection-popup .yx-popup-result');
    await page.keyboard.press('Escape');
    await page.evaluate(() => getSelection().removeAllRanges());
    await reset();
    popup = await open();
    await popup.locator('#translateBtn').click();
    await waitFor(async () => (await calls()).includes('Waiting original body'), '旧正文请求未发出');
    await page.evaluate(() => {
        const body = document.createElement('body');
        const p = document.createElement('p');
        p.textContent = 'Replacement body';
        body.append(p);
        document.body.replaceWith(body);
    });
    await popup.locator('#retryBtn').waitFor();
    assert.equal((await send('GET_TRANSLATION_STATUS')).running, false);
    assert.match(await popup.locator('#status').innerText(), /网页内容已更新，请重试/);
    await popup.locator('#retryBtn').click();
    await expectText('p', '译-Replacement body');
    await close(popup);
    await page.locator('p').hover();
    await page.waitForSelector('#yx-hover-tooltip.show');
    await expectText('#yx-hover-tooltip > div', 'Replacement body');
    await page.keyboard.press('Escape');
    await send('RESTORE_ORIGINAL');
    await expectText('p', 'Replacement body');
    await page.evaluate(() => getSelection().selectAllChildren(document.querySelector('p')));
    await send('TRANSLATE_SELECTION', { text: 'Replacement body' });
    await page.waitForSelector('#yx-selection-popup .yx-popup-result');
    await page.keyboard.press('Escape');
    await reset();
    for (const length of [1, 501]) {
        const text = 'x'.repeat(length);
        await page.evaluate(value => {
            document.getElementById('yx-toast-container')?.remove();
            const p = document.querySelector('p');
            p.textContent = value;
            getSelection().selectAllChildren(p);
        }, text);
        await send('TRANSLATE_SELECTION', { text });
        await expectText('#yx-toast-container .yx-toast-message span', '请选中 2–500 个字符再翻译');
    }
    assert.deepEqual(await calls(), []);
    await show(page, 'cancel.test', '<p>Waiting cancellation</p>');
    await reset();
    await send('START_TRANSLATE');
    await waitFor(async () => (await calls()).length > 0, '取消前未收到请求');
    await send('RESTORE_ORIGINAL');
    await waitFor(() => worker.evaluate(() => self.cancelled), '还原未中止实际网络请求');
    await sleep(650);
    await expectText('p', 'Waiting cancellation');
    assert.deepEqual(await calls(), ['Waiting cancellation']);
    assert.equal((await send('GET_TRANSLATION_STATUS')).outcome, null);
    assert.equal(await worker.evaluate(() => pageRequests.size), 0);
    console.log('通过：还原中止后台任务，不回退、不回写、不报完成');
    await show(page, 'routes.test', '<p>Sample translation</p>');
    await worker.evaluate(() => {
        self.fetch = async url => {
            const target = new URL(url);
            if (self.testError === 'network') throw new TypeError('fixture-network');
            if (self.testError === 'service') return new Response('fixture-response', { status: 503 });
            if (target.hostname === 'translate.googleapis.com') {
                return new Response(null, { status: 429, headers: { 'Retry-After': '60' } });
            }
            if (target.hostname === 'api.mymemory.translated.net' &&
                target.searchParams.get('langpair') === 'autodetect|zh-CN') {
                return Response.json({ responseStatus: 200, responseData: { translatedText: '已用备用翻译' } });
            }
            throw new Error('非预期目标');
        };
    });
    popup = await open();
    for (const [mode, label] of [['network', '网络连接失败'], ['service', '服务暂不可用']]) {
        await worker.evaluate(value => { self.testError = value; }, mode);
        await popup.locator('#retranslateBtn').click();
        await popup.waitForFunction(text => document.getElementById('status').textContent.includes(text), label);
        await expectText('p', 'Sample translation');
        assert.equal(await popup.locator('#retryBtn').isVisible(), true);
    }
    await worker.evaluate(() => { self.testError = null; });
    await popup.locator('#checkRoutesBtn').click();
    await popup.waitForFunction(() => document.getElementById('engineTestStatus').textContent.includes('MyMemory：连接成功'));
    await popup.waitForFunction(() => !document.getElementById('checkRoutesBtn').disabled);
    assert.match(await popup.locator('#engineTestStatus').innerText(), /Google 免费：请求受限/);
    await popup.locator('#retryBtn').click();
    await expectText('p', '已用备用翻译');
    await popup.waitForFunction(() => document.getElementById('status').textContent.includes('MyMemory'));
    assert.match(await popup.locator('#status').innerText(), /限流/);
    await popup.locator('#restoreBtn').click();
    await expectText('p', 'Sample translation');
    await close(popup);
    console.log('通过：网络、服务异常提示，主备独立诊断，限流回退后还原');
    assert.deepEqual(errors, []);
    console.log('全部通过，扩展版本', await worker.evaluate(() => chrome.runtime.getManifest().version));
}

(async () => {
    const ctx = await chromium.launchPersistentContext('', {
        channel: 'chromium', headless: true,
        args: ['--disable-extensions-except=' + root, '--load-extension=' + root,
            '--disable-background-networking', '--host-resolver-rules=MAP * ~NOTFOUND']
    });
    try { await verify(ctx); } finally { await ctx.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
