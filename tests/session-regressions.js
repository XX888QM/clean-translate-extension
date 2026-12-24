// 运行真实消息监听和翻译流程，只替换网络、浏览器存储与 DOM 边界。
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const noop = () => {};
const event = { addListener: noop };
const quietConsole = { log: noop, warn: noop, error: noop };
const page = { id: 'test-extension', tab: { id: 1 }, documentId: 'first-document', frameId: 0 };
const extensionPage = { id: page.id };
const translation = { targetLang: 'zh-CN', engine: 'google_free' };
const nextTurn = () => new Promise(resolve => setImmediate(resolve));

function deferred() {
    let resolve, reject;
    const promise = new Promise((success, failure) => { resolve = success; reject = failure; });
    return { promise, resolve, reject };
}

function evaluateSource(file, globals) {
    const context = vm.createContext({
        console: quietConsole, module: { exports: {} }, setTimeout, clearTimeout, ...globals,
    });
    const source = fs.readFileSync(path.join(__dirname, '..', file), 'utf8');
    vm.runInContext(source, context, { filename: file });
    return expression => vm.runInContext(expression, context);
}

function createBackground({ fetch, indexedDB, local = { get: async () => ({}) }, onInstalled = event }) {
    let listener;
    evaluateSource('background.js', {
        fetch, indexedDB, AbortController, DOMException, TextEncoder, setInterval: () => 0, clearInterval: noop,
        chrome: {
            runtime: { id: page.id, onMessage: { addListener: fn => { listener = fn; } }, onInstalled },
            storage: { local, sync: { get: async () => ({}) }, onChanged: event },
            alarms: { get: noop, create: noop, onAlarm: event },
            commands: { onCommand: event }, contextMenus: { onClicked: event, create: noop },
        },
    });
    return (message, sender = page) => new Promise(resolve => listener(message, sender, resolve));
}

function createContent(sendMessage, overrides = {}) {
    const body = { nodeType: 1, getAttribute: () => null };
    const paragraph = { tagName: 'P', parentElement: body, getAttribute: () => null };
    const node = { nodeType: 3, nodeValue: 'Example sentence', parentNode: paragraph, isConnected: true };
    const events = {};
    let listener;
    const run = evaluateSource('content.js', {
        chrome: {
            runtime: { id: page.id, onMessage: { addListener: fn => { listener = fn; } }, sendMessage },
            storage: { local: { get: async () => ({}) }, onChanged: event },
        },
        ...require('../site-policy.js'),
        window: { addEventListener: noop, location: { hostname: 'page.example', protocol: 'https:' } },
        Node: { TEXT_NODE: 3 }, NodeFilter: { SHOW_ELEMENT: 1, SHOW_TEXT: 4 },
        document: {
            body, title: '', getElementById: () => null,
            addEventListener: (name, fn) => { events[name] = fn; },
            createTreeWalker: (root, filter) => {
                const descendants = filter === 4 ? [node] : [paragraph];
                return { currentNode: root, nextNode: () => descendants.shift() || null };
            },
        },
        ...overrides,
    });
    const receive = message => {
        let response;
        listener(message, extensionPage, value => { response = value; });
        return response;
    };
    return { run, receive, paragraph, node, events };
}

module.exports = async function runSessionRegressions(it) {
    await it('只有原扩展、原标签页、原文档和原任务编号可以中断网络请求', async () => {
        const requests = [];
        const send = createBackground({
            fetch: (url, { signal }) => {
                const request = deferred();
                requests.push({ signal, finish: request.resolve });
                signal.addEventListener('abort', () => request.reject(new DOMException('Aborted', 'AbortError')), { once: true });
                if (requests.length > 2) request.resolve({ ok: false, status: 503 });
                return request.promise;
            },
        });
        const jobId = 17;
        const cancel = { type: 'CANCEL_TRANSLATION', jobId };
        const batch = send({
            type: 'TRANSLATE_TEXT_BATCH', jobId, texts: ['First '.repeat(150), 'Second '.repeat(150)], ...translation,
        });
        try {
            await nextTurn();
            assert.equal(requests.length, 2);
            for (const sender of [
                { ...page, id: 'other-extension' },
                { ...page, tab: { id: 2 } },
                { ...page, documentId: 'other-document' },
            ]) {
                await send(cancel, sender);
                assert.ok(requests.every(({ signal }) => !signal.aborted));
            }
            await send({ ...cancel, jobId: jobId + 1 });
            assert.ok(requests.every(({ signal }) => !signal.aborted));
            assert.equal((await send(cancel)).success, true);
            assert.ok(requests.every(({ signal }) => signal.aborted));
            const response = await batch;
            assert.equal(response.success, false);
            assert.equal(response.fallbackUsed, false);
            assert.deepEqual(Object.keys(response.cacheableResults), []);
            assert.equal(requests.length, 2, '取消后没有重试或备用网络请求');
        } finally {
            for (const { finish } of requests) finish({ ok: false, status: 503 });
            await batch;
        }
    });

    await it('旧浏览器同一框架重新载入后，同号的取消消息不能干扰另一份文档', async () => {
        const legacy = { id: page.id, tab: page.tab, frameId: 0 };
        const started = deferred();
        const send = createBackground({
            fetch: (_, { signal }) => new Promise((resolve, reject) => {
                started.resolve(signal);
                signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')), { once: true });
            }),
        });
        const job = { jobId: 1, pageId: 'a'.repeat(32) };
        const task = send({ type: 'TRANSLATE_TEXT_BATCH', texts: ['Hello'], ...job, ...translation }, legacy);
        const signal = await started.promise;
        await send({ type: 'CANCEL_TRANSLATION', jobId: 1, pageId: 'b'.repeat(32) }, legacy);
        assert.equal(signal.aborted, false);
        await send({ type: 'CANCEL_TRANSLATION', ...job }, legacy);
        assert.equal(signal.aborted, true);
        assert.equal((await task).success, false);
    });

    await it('内容脚本不能清空或导出缓存，清空失败后队列恢复且拒绝旧代际写入', async () => {
        const records = new Map([['existing', { v: '已保存译文' }]]);
        const firstWrite = deferred();
        let generation = 4;
        let clearCalls = 0;
        const removed = [];
        let installed;
        const readLegacy = deferred();
        let failFirstWrite = true;
        const db = {
            transaction() {
                const tx = {
                    objectStore: () => ({
                        clear: () => { clearCalls++; records.clear(); },
                        put: (value, key) => records.set(key, value),
                    }),
                };
                queueMicrotask(() => tx.oncomplete?.());
                return tx;
            },
        };
        const send = createBackground({
            onInstalled: { addListener: listener => { installed = listener; } },
            indexedDB: {
                open: () => {
                    const request = { result: db };
                    queueMicrotask(() => request.onsuccess());
                    return request;
                },
            },
            local: {
                get: async keys => keys.includes('translation_cache')
                    ? readLegacy.promise : { cache_generation: generation, translate_mode: 'manual' },
                remove: async keys => { removed.push(...keys); },
                set: async values => {
                    if (failFirstWrite) {
                        failFirstWrite = false;
                        await firstWrite.promise;
                    }
                    generation = values.cache_generation;
                },
            },
        });
        for (const type of ['CACHE_CLEAR', 'CACHE_GET_ALL']) {
            const response = await send({ type });
            assert.equal(response.success, false);
            assert.equal(response.error, 'forbidden');
        }
        const clear = () => send({ type: 'CACHE_CLEAR' }, extensionPage);
        const put = (generation, key) => send({ type: 'CACHE_PUT_BATCH', generation, entries: { [key]: '新译文' } });
        const failedClear = clear();
        await nextTurn();
        assert.equal(failFirstWrite, false, '已发起存储写入');
        const queuedWrite = put(4, 'after-failure');
        await nextTurn();
        assert.deepEqual([...records.keys()], ['existing']);
        assert.equal(clearCalls, 0);
        firstWrite.reject(new Error('storage unavailable'));
        assert.equal((await failedClear).success, false);
        assert.equal((await queuedWrite).success, true);
        assert.equal(clearCalls, 0);
        assert.deepEqual([...records.keys()], ['existing', 'after-failure']);

        const cleared = clear();
        const staleWrite = put(4, 'stale');
        assert.equal((await cleared).success, true);
        assert.equal((await staleWrite).success, false);
        assert.equal(generation, 5);
        assert.equal(clearCalls, 1);
        assert.deepEqual(removed, ['translation_cache', 'cache_lang']);
        assert.equal(records.size, 0);
        assert.equal((await put(5, 'current')).success, true);
        assert.equal(records.get('current').v, '新译文');

        const upgrade = installed({ reason: 'update' });
        await nextTurn();
        const clearing = clear();
        await nextTurn();
        readLegacy.resolve({ translation_cache: { old: '迁移前译文' } });
        await upgrade;
        assert.equal((await clearing).success, true);
        assert.equal(records.size, 0, '延迟迁移不能在清除后回填');
    });

    await it('右键翻译越界选区提示字数，自动划词、编辑区或选区已变化时保持静默', async () => {
        const messages = [], popups = [], requests = [];
        const { run, receive, events, node, paragraph } = createContent(request => requests.push(request), {
            messages, popups, setTimeout: fn => fn(),
        });
        let text;
        node.parentElement = paragraph;
        run('window').getSelection = () => ({
            rangeCount: 1, isCollapsed: false, toString: () => text,
            getRangeAt: () => ({ commonAncestorContainer: node, getBoundingClientRect: () => ({ left: 1, bottom: 2 }) }),
        });
        run('showToast = message => messages.push(message); showSelectionPopup = text => popups.push(text); initSelectionTranslate()');
        const select = value => receive({ type: 'TRANSLATE_SELECTION', text: value });
        for (const length of [1, 501]) {
            text = 'a'.repeat(length);
            events.mouseup({ isTrusted: true, button: 0, composedPath: () => [paragraph] });
            await nextTurn();
            select('stale');
            paragraph.isContentEditable = true;
            select(text);
            paragraph.isContentEditable = false;
            assert.deepEqual(messages, []);
            select(text);
            assert.deepEqual(messages.splice(0), ['请选中 2–500 个字符再翻译']);
        }
        assert.deepEqual(requests, []);
        assert.deepEqual(popups, []);
        for (const length of [2, 500]) {
            text = 'a'.repeat(length);
            select(text);
            assert.deepEqual(popups.splice(0), [text]);
        }
        assert.deepEqual(messages, []);
    });

    await it('划词消息断线等待重试时按 Esc，取消原任务且不重发', async () => {
        const requests = [];
        const timers = new Map();
        const { run, events } = createContent(async request => {
            requests.push(request);
            if (request.type === 'TRANSLATE_COMPARE') throw new Error('Receiving end does not exist');
            return { success: true };
        }, {
            setTimeout: (fn, delay) => { timers.set(fn, delay); return fn; },
            clearTimeout: fn => timers.delete(fn),
        });
        run('initSelectionTranslate(); selectionPopup = { classList: { remove() {} } };');
        const pending = run('translateSelectedText("Example selection", selectionRequestId)');
        await nextTurn();
        assert.deepEqual([...timers.values()], [500]);
        assert.deepEqual(requests.map(({ type }) => type), ['TRANSLATE_COMPARE']);

        events.keydown({ key: 'Escape' });
        const callbacks = [...timers.keys()];
        timers.clear();
        callbacks.forEach(fn => fn());
        await nextTurn();
        assert.equal(timers.size, 0);
        await pending;
        assert.equal(run('selectionPopup.hidden'), true);
        assert.deepEqual(requests.map(({ type }) => type), ['TRANSLATE_COMPARE', 'CANCEL_TRANSLATION']);
        assert.equal(requests[1].jobId, requests[0].jobId);
    });

    await it('整页请求期间替换 body，结束后释放锁并可翻译新正文', async () => {
        const first = deferred();
        const batches = [];
        const { run, receive, node, paragraph } = createContent(async request => {
            if (request.type !== 'TRANSLATE_TEXT_BATCH') return { success: true };
            batches.push(...request.texts);
            if (batches.length === 1) return first.promise;
            return { success: true, ...translation, results: { 'New sentence': '新正文' } };
        });
        run('showToast = showProgressBar = hideProgressBar = updateProgress = () => {}');
        const status = () => receive({ type: 'GET_TRANSLATION_STATUS' });
        receive({ type: 'START_TRANSLATE' });
        await nextTurn();
        assert.deepEqual(batches, ['Example sentence']);
        node.isConnected = false;
        const body = run('document.body = { ...document.body }');
        first.resolve({ success: true, ...translation, results: { 'Example sentence': '旧正文' } });
        await nextTurn();
        assert.equal(status().running, false);
        assert.equal(node.nodeValue, 'Example sentence');
        paragraph.parentElement = body;
        node.nodeValue = 'New sentence';
        node.isConnected = true;
        receive({ type: 'START_TRANSLATE' });
        await nextTurn();
        assert.deepEqual(batches, ['Example sentence', 'New sentence']);
        assert.equal(node.nodeValue, '新正文');
        assert.equal(status().running, false);
        assert.equal(status().outcome.completed, 1);
    });

    await it('读取设置时正文已替换，给出重试入口而非报告页面为空', async () => {
        const settings = deferred();
        const { run, receive, node, paragraph } = createContent(async () => ({}));
        run('showToast = showProgressBar = hideProgressBar = updateProgress = () => {}');
        run('chrome.storage.local').get = () => settings.promise;
        receive({ type: 'START_TRANSLATE' });
        node.isConnected = false;
        paragraph.isConnected = false;
        run('document.body = { ...document.body }');
        settings.resolve({});
        await nextTurn();
        const { running, outcome } = receive({ type: 'GET_TRANSLATION_STATUS' });
        assert.equal(running, false);
        assert.ok(outcome.failed > 0);
        assert.match(outcome.message, /网页内容已更新，请重试/);
    });

    await it('还原后立即重译，旧请求结束不能释放新任务的锁', async () => {
        const oldRead = deferred(), newRead = deferred();
        const reads = [oldRead, newRead];
        const { run, receive, node } = createContent(async request => {
            if (request.type === 'CACHE_GET_BATCH') return reads.shift().promise;
        });
        run('hideProgressBar = () => {}');
        const oldTask = run('performTranslation()');
        await nextTurn();
        run('restoreOriginal(true)');
        const newTask = run('performTranslation()');
        await nextTurn();
        assert.equal(reads.length, 0);
        oldRead.resolve({ success: true, results: { 'Example sentence': '旧结果' } });
        assert.equal((await oldTask).cancelled, true);
        assert.equal(receive({ type: 'GET_TRANSLATION_STATUS' }).running, true);
        assert.equal(node.nodeValue, 'Example sentence');
        newRead.resolve({ success: true, results: { 'Example sentence': '新结果' } });
        assert.equal((await newTask).completed, 1);
        assert.equal(receive({ type: 'GET_TRANSLATION_STATUS' }).running, false);
        assert.equal(node.nodeValue, '新结果');
    });

    await it('完成通知遇断线时还原原文，不再补发旧通知', async () => {
        let retry;
        let sent = 0;
        const { run, receive } = createContent(async request => {
            if (request.type === 'TRANSLATION_DONE') {
                sent++;
                throw new Error('Receiving end does not exist');
            }
            return { success: true };
        }, { setTimeout(fn, delay) { if (delay === 500) retry = fn; } });
        run('showToast = () => {}; hideProgressBar = () => {}; performTranslation = async () => ({ total: 0 });');
        receive({ type: 'START_TRANSLATE' });
        await nextTurn();
        assert.equal(sent, 1);
        receive({ type: 'RESTORE_ORIGINAL' });
        retry();
        await nextTurn();
        assert.equal(sent, 1);
        assert.equal(receive({ type: 'GET_TRANSLATION_STATUS' }).outcome, null);
    });

    for (const [property, label] of [['hidden', '隐藏'], ['isContentEditable', '变成可编辑']]) {
        await it(`等待本地缓存时页面元素${label}，原文不外发也不计为已翻译`, async () => {
            for (const results of [{}, { 'Example sentence': '已有译文' }]) {
                const requests = [];
                const cacheRead = deferred();
                const { run, receive, paragraph, node } = createContent(async request => {
                    requests.push(request);
                    if (request.type === 'CACHE_GET_BATCH') return cacheRead.promise;
                    return { success: true };
                });
                run('showToast = () => {}; showProgressBar = () => {}; updateProgress = () => {}; hideProgressBar = () => {};');
                assert.equal(receive({ type: 'START_TRANSLATE' }).status, 'started');
                await nextTurn();
                assert.deepEqual(requests.map(({ type }) => type), ['CACHE_GET_BATCH']);
                assert.deepEqual(Array.from(requests[0].texts), ['Example sentence']);

                paragraph[property] = true;
                cacheRead.resolve({ success: true, results });
                await nextTurn();
                const types = requests.map(({ type }) => type);
                assert.deepEqual(types.filter(type => type !== 'CACHE_TOUCH'), ['CACHE_GET_BATCH', 'TRANSLATION_DONE']);
                const outcome = requests.at(-1);
                assert.equal(outcome.total, 1);
                assert.equal(outcome.completed, 0);
                assert.equal(outcome.failed, 1);
                assert.doesNotMatch(outcome.message, /翻译完成/);
                assert.equal(node.nodeValue, 'Example sentence');
            }
        });
    }
};
