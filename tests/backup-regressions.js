const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../background.js'), 'utf8');
const backupHost = 'api.mymemory.translated.net';
const primaryHost = 'translate.googleapis.com';
const extension = { id: 'test-extension' };
const page = { id: extension.id, tab: { id: 1 } };
const credential = 'fixture-credential';
const paragraph = `  ${'甲🙂'.repeat(87)}，再写一句。\r\n\n${' \t'.repeat(270)}乙！\n${'丙😺'.repeat(87)}？  `;
const longLine = '甲🙂'.repeat(180);
const translateFixture = text => text.replaceAll('甲', '午').replaceAll('乙', '未').replaceAll('丙', '申');

function validTranslation(translatedText) {
    return { responseStatus: 200, responseData: { translatedText } };
}

function createWorker(respond) {
    const calls = [];
    const cacheAccesses = [];
    const noop = () => {};
    const event = { addListener: noop };
    let onMessage;
    const context = vm.createContext({
        AbortController, DOMException, TextEncoder, URL, URLSearchParams,
        setTimeout: (fn, delay) => setTimeout(fn, delay).unref(), clearTimeout,
        setInterval: () => 1, clearInterval: noop,
        console: { log: noop, warn: noop, error: noop },
        indexedDB: {
            open() {
                cacheAccesses.push('open');
                throw new Error('意外访问缓存');
            },
        },
        chrome: {
            runtime: { id: extension.id, onMessage: { addListener: fn => { onMessage = fn; } }, onInstalled: event },
            storage: {
                local: { get: async () => ({ target_lang: 'en', translate_engine: 'deepl', api_keys: { deepl: credential } }) },
                sync: { get: async () => ({}) }, onChanged: event,
            },
            alarms: { onAlarm: event }, commands: { onCommand: event }, contextMenus: { onClicked: event },
        },
        async fetch(input, options) {
            const url = new URL(input);
            const call = { url, text: url.searchParams.get('q'), options };
            calls.push(call);
            return respond(call);
        },
    });
    vm.runInContext(source, context, { filename: 'background.js' });
    function send(message, sender) {
        return new Promise((resolve, reject) => {
            const timeout = setTimeout(() => reject(new Error(`未收到 ${message.type} 响应`)), 2000);
            const keepOpen = onMessage(message, sender, response => {
                clearTimeout(timeout);
                resolve(response);
            });
            if (keepOpen !== true) {
                clearTimeout(timeout);
                resolve(undefined);
            }
        });
    }
    return {
        calls, cacheAccesses, send,
        translate: vm.runInContext('translateBackupSingle', context),
        batch: (text, targetLang) => send({ type: 'TRANSLATE_TEXT_BATCH', texts: [text], engine: 'google_free', targetLang }, page),
    };
}

function jsonResponse(data) {
    return { ok: true, status: 200, json: async () => data };
}

function assertBackupCalls(calls, targetLang) {
    assert.ok(calls.length, '应请求备用服务');
    for (const { url, text, options } of calls) {
        assert.equal(url.origin, `https://${backupHost}`);
        assert.equal(url.pathname, '/get');
        assert.equal(options.method || 'GET', 'GET');
        assert.equal(url.searchParams.get('langpair'), `autodetect|${targetLang}`);
        assert.ok(text?.trim(), '不得请求空白片段');
        assert.ok(Buffer.byteLength(text, 'utf8') <= 500, 'q 解码后最多 500 个 UTF-8 字节');
        assert.ok(!text.includes('\uFFFD'), '片段边界不得损坏字符');
    }
}

module.exports = async function runBackupRegressions(it) {
    await it('备用翻译按 UTF-8 字节拆长段，保留中文标点、表情和空白', async () => {
        const worker = createWorker(({ text }) => jsonResponse(validTranslation(translateFixture(text.trim()))));
        const result = await worker.translate(paragraph, 'zh-CN', new AbortController().signal);
        assert.ok(worker.calls.length > 2, '长段应拆成多次请求');
        assertBackupCalls(worker.calls, 'zh-CN');
        assert.equal(result.original, paragraph);
        assert.equal(result.translated, translateFixture(paragraph));
        assert.equal(result.sourceEngine, 'mymemory');
    });

    for (const [targetLang, text, translated] of [
        ['zh-CN', longLine, translateFixture(longLine)],
        ['en', '你好', 'Hello'],
    ]) {
        await it(`批量翻译回退到 MyMemory 支持 ${targetLang}，标记实际来源且不缓存`, async () => {
            const worker = createWorker(({ url, text: query }) => url.hostname === primaryHost ? { ok: false, status: 503 } :
                jsonResponse(validTranslation(targetLang === 'en' ? translated : translateFixture(query))));
            const result = await worker.batch(text, targetLang);
            assert.equal(result.success, true);
            assert.equal(result.results[text], translated);
            assert.equal(result.sources[text], 'mymemory');
            assert.equal(result.fallbackUsed, true);
            assert.deepEqual(Object.keys(result.cacheableResults), []);
            assert.deepEqual(worker.cacheAccesses, []);
            assert.equal(worker.calls[0].url.hostname, primaryHost);
            assertBackupCalls(worker.calls.slice(1), targetLang);
        });
    }

    await it('备用服务漏译第二行时不能用首行替换整个段落', async () => {
        const worker = createWorker(({ url, text }) => url.hostname === primaryHost || text === 'Second line'
            ? { ok: false, status: 503 } : jsonResponse(validTranslation('Première ligne')));
        const result = await worker.batch('First line\nSecond line', 'fr');
        assert.ok(worker.calls.some(call => call.url.hostname === backupHost));
        assert.equal(result.success, false);
        assert.deepEqual(Object.keys(result.results), []);
        assert.deepEqual(Object.keys(result.sources), []);
        assert.deepEqual(Object.keys(result.cacheableResults), []);
    });

    for (const [label, data] of [
        ['HTTP 200 正文含 403', { ...validTranslation('看起来像译文'), responseStatus: 403 }],
        ['空白译文', validTranslation(' \n\t')],
        ['缺少译文', { responseStatus: 200, responseData: {} }],
    ]) {
        await it(`备用翻译中途返回${label}时，整条不报成功也不缓存`, async () => {
            let backupCalls = 0;
            const worker = createWorker(({ url }) => url.hostname === primaryHost ? { ok: false, status: 503 } :
                jsonResponse(++backupCalls === 2 ? data : validTranslation('已取得的片段')));
            const result = await worker.batch(longLine, 'zh-CN');
            assert.ok(backupCalls >= 2, '至少一段成功后才遇到异常段');
            assert.equal(result.success, false);
            assert.deepEqual(Object.keys(result.results), []);
            assert.deepEqual(Object.keys(result.sources), []);
            assert.deepEqual(Object.keys(result.cacheableResults), []);
            assert.deepEqual(worker.cacheAccesses, []);
        });
    }

    await it('备用翻译第二段收到中断后，不返回部分译文或发送后续片段', async () => {
        const controller = new AbortController();
        let responses = 0;
        const worker = createWorker(({ options }) => ({
            ok: true, status: 200,
            json: async () => {
                assert.equal(options.signal?.aborted, false);
                if (++responses === 2) {
                    controller.abort();
                    assert.equal(options.signal.aborted, true);
                }
                return validTranslation('测试译文');
            },
        }));
        await assert.rejects(worker.translate(longLine, 'zh-CN', controller.signal), { name: 'AbortError' });
        assert.equal(worker.calls.length, 2);
        assertBackupCalls(worker.calls, 'zh-CN');
    });

    await it('备用连接测试只接受同一扩展的无标签页消息', async () => {
        const worker = createWorker(() => jsonResponse(validTranslation('有效测试译文')));
        for (const sender of [page, { id: 'other-extension' }]) {
            const result = await worker.send({ type: 'TEST_BACKUP_CONNECTION' }, sender);
            assert.equal(result?.success, false);
        }
        assert.deepEqual(worker.calls, []);
        assert.deepEqual(worker.cacheAccesses, []);
    });

    for (const [label, success, respond] of [
        ['成功', true, () => jsonResponse(validTranslation('fixture-provider-translation'))],
        ['正文状态异常', false, () => jsonResponse({ responseStatus: 403, responseDetails: 'fixture-provider-error' })],
        ['响应读取异常', false, () => ({
            ok: true, status: 200, json: async () => { throw new Error('fixture-provider-error'); },
        })],
    ]) {
        await it(`备用连接测试${label}时只发送固定文本，响应只携带净化后的结果`, async () => {
            const worker = createWorker(respond);
            const result = await worker.send({ type: 'TEST_BACKUP_CONNECTION', targetLang: 'en', engine: 'deepl',
                text: 'fixture-page-text', apiKey: 'fixture-message-credential' }, extension);
            assert.equal(result?.success, success);
            if (success) assert.equal(result.engine, 'mymemory');
            assert.equal(worker.calls.length, 1);
            assertBackupCalls(worker.calls, 'zh-CN');
            const [{ url, text, options }] = worker.calls;
            assert.equal(text, 'Hello');
            const headers = Array.from(new Headers(options.headers));
            assert.doesNotMatch(JSON.stringify([url.href, headers, options.body]), /fixture-(?:page-text|credential|message-credential)/);
            assert.doesNotMatch(JSON.stringify(result), /Hello|fixture-/);
            assert.deepEqual(worker.cacheAccesses, []);
        });
    }
};
