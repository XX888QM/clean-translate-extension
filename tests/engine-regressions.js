// 真后台源码 + 可控网络/存储边界，检查信任边界、来源与无回退精译。
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

module.exports = async function runEngineRegressions(it) {
    const noop = () => {};
    const event = { addListener: noop };
    const listeners = [];
    const settings = { target_lang: 'zh-CN', translate_engine: 'openai', api_keys: { openai: 'private-key' } };
    let glossary = [];
    let writeFails = false;
    let readFails = false;
    let beforeWrite = async () => {};
    let onTabRemoved;
    const timers = [];
    const context = vm.createContext({
        console: { log: noop, warn: noop, error: noop },
        setTimeout: (callback, delay) => { const timer = setTimeout(callback, delay); timers.push({ callback, delay, timer }); return timer; },
        clearTimeout, setInterval: () => 0, clearInterval: noop, URLSearchParams, AbortController, DOMException, TextEncoder,
        chrome: {
            tabs: { onRemoved: { addListener: fn => { onTabRemoved = fn; } } },
            runtime: { id: 'test', onMessage: { addListener: listener => listeners.push(listener) }, onInstalled: event },
            storage: { local: { get: async () => settings, set: async data => Object.assign(settings, data) }, sync: {
                get: async () => { if (readFails) throw new Error('private-read-error'); return { user_glossary: glossary }; },
                set: async data => { if (writeFails) throw new Error('private-storage-error'); await beforeWrite(data); glossary = data.user_glossary; }
            }, onChanged: event },
            alarms: { create: noop, onAlarm: event }, commands: { onCommand: event }, contextMenus: { onClicked: event }
        },
        fetch: async () => { throw new Error('offline'); }
    });
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../background.js'), 'utf8'), context);
    const run = expression => vm.runInContext(expression, context);
    const plain = value => JSON.parse(JSON.stringify(value));
    const content = { id: 'test', tab: { id: 55 } };
    const extension = { id: 'test' };
    const message = (request, sender = content) => new Promise((resolve, reject) => {
        const handled = listeners[0](request, sender, resolve);
        if (handled !== true && handled !== false) reject(new Error(`unhandled ${request.type}`));
    });
    const respond = data => ({ ok: true, status: 200, json: async () => data });
    try {
        await it('受限页面快捷翻译不会卡在加载中，徽章只保留最新定时器', async () => {
            const seen = [];
            context.chrome.action = {
                setBadgeText: async ({ text }) => seen.push(text),
                setBadgeBackgroundColor: async () => {}
            };
            context.chrome.tabs.sendMessage = async () => { throw new Error('no receiver'); };
            await run('sendTabCommand(5, { type: "START_TRANSLATE" })');
            assert.deepEqual(seen, ['...', '!']);
            assert.equal(run('badgeTimers.size'), 1);
            timers.at(-1).callback();
            assert.equal(seen.at(-1), '');
            assert.equal(run('badgeTimers.size'), 0);
            context.chrome.tabs.sendMessage = async () => ({ status: 'started' });
            await run('sendTabCommand(5, { type: "START_TRANSLATE" })');
            await run('sendTabCommand(5, { type: "RESTORE_ORIGINAL" })');
            assert.equal(run('badgeTimers.size'), 0);
            assert.equal(seen.at(-1), '');
        });
        await it('配置读写只接受扩展页并按服务更新，读写失败不泄露异常', async () => {
            const local = context.chrome.storage.local;
            const saved = { ...settings };
            const { get, set } = local;
            const read = { type: 'GET_ENGINE_CONFIG' };
            const save = keys => ({ type: 'SAVE_ENGINE_CONFIG', apiKeys: keys });
            context.navigator = { locks: { request: (name, fn) => {
                assert.equal(name, 'yx-engine-keys');
                return fn();
            } } };
            try {
                for (const sender of [content, { id: 'other' }, { id: 'test', tab: {} }]) {
                    for (const request of [read, save({ deepl: 'fixture' })]) {
                        assert.equal((await message(request, sender)).error, 'forbidden');
                    }
                }
                for (const keys of [[], null, { deepl: 1 }, { invalid: 'x' }]) {
                    assert.equal((await message(save(keys), extension)).success, false);
                }
                assert.equal((await message({ type: 'SAVE_ENGINE_CONFIG', engine: 'invalid' }, extension)).success, false);
                assert.equal((await message(save({ deepl: 'fixture' }), extension)).success, true);
                const current = await message(read, extension);
                assert.deepEqual(plain(current.apiKeys), { ...saved.api_keys, deepl: 'fixture' });
                const fail = async () => { throw new Error('private error'); };
                local.set = fail;
                assert.deepEqual(plain(await message(save({ deepl: 'edit' }), extension)),
                    { success: false, error: '配置保存失败' });
                local.get = fail;
                assert.deepEqual(plain(await message(read, extension)), { success: false, error: '配置读取失败' });
                assert.equal((await message(save({ deepl: 'edit' }), extension)).success, false);
                assert.equal(settings.api_keys.deepl, 'fixture');
            } finally {
                Object.assign(local, { get, set });
                Object.assign(settings, saved);
            }
        });
        await it('关闭标签页只中止该页的在途翻译并释放对应请求预算', async () => {
            const signals = [];
            context.fetch = (_, { signal }) => new Promise((resolve, reject) => {
                signals.push(signal);
                signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')), { once: true });
            });
            const pending = [11, 12].map(id => message({
                type: 'TRANSLATE_TEXT_BATCH', engine: 'google_free', texts: ['Test'], jobId: 1
            }, { id: 'test', tab: { id }, documentId: 'doc' }));
            await new Promise(resolve => setImmediate(resolve));
            onTabRemoved(11);
            assert.equal(signals[0].aborted, true);
            assert.equal(signals[1].aborted, false);
            assert.equal(run('translationRequestBudgets.has(11)'), false);
            assert.equal(run('translationRequestBudgets.has(12)'), true);
            onTabRemoved(12);
            for (const result of await Promise.all(pending)) assert.equal(result.success, false);
            assert.equal(run('pageRequests.size'), 0);
        });
        await it('精译配置只给 content 返回配置状态，不泄漏 Key', async () => {
            const response = await message({ type: 'GET_REFINEMENT_ENGINES' });
            assert.equal(response.success, true);
            assert.equal(response.engines.length, 5);
            assert.equal(response.engines.find(item => item.id === 'openai').configured, true);
            assert.equal(JSON.stringify(response).includes('private-key'), false);
            assert.equal((await message({ type: 'GET_REFINEMENT_ENGINES' }, extension)).error, 'forbidden');
        });
        await it('新增特权消息拒绝错误 sender，输入拒绝超限', async () => {
            for (const request of [
                { type: 'REFINE_TEXT', texts: ['Hello'], engine: 'openai', targetLang: 'zh-CN' },
                { type: 'SAVE_GLOSSARY_CORRECTION', keyword: 'x', badWord: '旧', goodWord: '新' }
            ]) assert.equal((await message(request, extension)).error, 'forbidden');
            assert.equal((await message({ type: 'TEST_ENGINE_CONNECTION', engine: 'openai' })).error, 'forbidden');
            for (const fields of [{ engine: 'deepl' }, { targetLang: 'invalid' }, { texts: ['a'.repeat(1501)] }]) {
                assert.equal((await message({ type: 'REFINE_TEXT', texts: ['Hello'], engine: 'openai', targetLang: 'zh-CN', ...fields })).success, false);
            }
        });
        await it('精译直接供应商、中文术语校对、无缓存；失败不回退', async () => {
            let calls = 0;
            context.fetch = async (url, options) => { calls++; assert.ok(String(url).includes('openai')); assert.ok(options.signal); return respond({ choices: [{ message: { content: '[1] 法学硕士' } }] }); };
            const response = await message({ type: 'REFINE_TEXT', texts: ['LLM'], engine: 'openai', targetLang: 'zh-CN' });
            assert.equal(response.results.LLM, '大语言模型');
            assert.equal(response.sources.LLM, 'openai');
            assert.equal(response.cacheableResults, undefined);
            context.fetch = async () => { calls++; throw new Error('private-key'); };
            const failed = await message({ type: 'REFINE_TEXT', texts: ['Hello'], engine: 'openai', targetLang: 'zh-CN' });
            assert.equal(failed.success, false);
            assert.equal(calls, 2);
            assert.equal(JSON.stringify(failed).includes('private-key'), false);
        });
        await it('精译与普通翻译共用每标签页预算', async () => {
            run('resetTranslationRequestBudgets(); consumeTranslationRequestBudget(55, 250000)');
            assert.equal((await message({ type: 'REFINE_TEXT', texts: ['Hello'], engine: 'openai', targetLang: 'zh-CN' })).error, 'translation rate limit exceeded');
            run('resetTranslationRequestBudgets()');
        });
        await it('精译缺项保留缺项，非中文结果不套中文术语，重复原文不误报失败', async () => {
            context.fetch = async () => respond({ choices: [{ message: { content: '[1] 法学硕士' } }] });
            const partial = await message({ type: 'REFINE_TEXT', texts: ['LLM', 'Other'], engine: 'openai', targetLang: 'en' });
            assert.equal(partial.results.LLM, '法学硕士');
            assert.equal(partial.results.Other, undefined);
            assert.deepEqual(plain(partial.sources), { LLM: 'openai' });
            const duplicate = await message({ type: 'REFINE_TEXT', texts: ['LLM', 'LLM'], engine: 'openai', targetLang: 'zh-CN' });
            assert.equal(duplicate.error, undefined);
        });
        await it('连接测试用固定短句、已存 Key，无回退，不反射响应', async () => {
            let calls = 0;
            context.fetch = async (url, options) => {
                calls++; assert.ok(String(url).includes('openai'));
                assert.equal(JSON.parse(options.body).messages[1].content, '[1] Hello');
                assert.equal(options.headers.Authorization, 'Bearer private-key');
                return respond({ choices: [{ message: { content: '[1] private-key' } }] });
            };
            const response = await message({ type: 'TEST_ENGINE_CONNECTION', engine: 'openai', text: 'attacker' }, extension);
            assert.equal(response.success, true);
            assert.equal(JSON.stringify(response).includes('private-key'), false);
            context.fetch = async () => { calls++; return { ok: false, status: 401, text: async () => 'private-key' }; };
            const failed = await message({ type: 'TEST_ENGINE_CONNECTION', engine: 'openai' }, extension);
            assert.equal(failed.success, false);
            assert.equal(failed.statusCode, 401);
            assert.equal(failed.message, '连接失败（HTTP 401）');
            assert.equal(JSON.stringify(failed).includes('private-key'), false);
            assert.equal(calls, 2);
            assert.equal((await message({ type: 'TEST_ENGINE_CONNECTION', engine: 'missing' }, extension)).success, false);
        });
        await it('连接错误不从任意异常文本误抽状态码，未配置保持明确提示', async () => {
            context.fetch = async () => { throw new Error('private-key-401'); };
            const failed = await message({ type: 'TEST_ENGINE_CONNECTION', engine: 'openai' }, extension);
            assert.equal(failed.statusCode, undefined);
            assert.equal(JSON.stringify(failed).includes('401'), false);
            assert.equal((await message({ type: 'TEST_ENGINE_CONNECTION', engine: 'deepl' }, extension)).message, '请先保存该引擎的密钥');
        });
        await it('连接测试15秒中断且不会发备用请求', async () => {
            let calls = 0;
            context.fetch = async (url, options) => { calls++; return new Promise((resolve, reject) => options.signal.addEventListener('abort', () => reject(new DOMException('aborted', 'AbortError')))); };
            const pending = message({ type: 'TEST_ENGINE_CONNECTION', engine: 'openai' }, extension);
            await new Promise(resolve => setImmediate(resolve));
            timers.filter(item => item.delay === 15000).at(-1).callback();
            const result = await pending;
            assert.equal(result.success, false);
            assert.equal(calls, 1);
        });
        await it('免费Google连接测试不能靠MyMemory报告成功', async () => {
            const urls = [];
            context.fetch = async url => { urls.push(String(url)); return { ok: false, status: 503 }; };
            const result = await message({ type: 'TEST_ENGINE_CONNECTION', engine: 'google_free' }, extension);
            assert.equal(result.success, false);
            assert.equal(urls.length, 1);
            assert.equal(urls.some(url => url.includes('mymemory')), false);
        });
        await it('九引擎连接测试均走自身供应商且携带signal', async () => {
            const expected = { google_free: 'translate.googleapis.com', google_cloud: 'translation.googleapis.com', deepl: 'api.deepl.com',
                baidu: 'fanyi-api.baidu.com', openai: 'api.openai.com', claude: 'api.anthropic.com', deepseek: 'api.deepseek.com',
                minimax: 'api.minimax.chat', glm: 'open.bigmodel.cn' };
            const priorKeys = settings.api_keys;
            settings.api_keys = Object.fromEntries(Object.keys(expected).map(engine => [engine, 'private-key']));
            Object.assign(settings.api_keys, { baidu_appid: 'id', baidu_key: 'private-key' });
            try {
                for (const [engine, hostname] of Object.entries(expected)) {
                    let calls = 0;
                    context.fetch = async (url, options) => {
                        calls++;
                        assert.equal(new URL(url).hostname, hostname);
                        assert.ok(options.signal);
                        if (engine === 'google_free') return respond([[['你好', 'Hello']]]);
                        if (engine === 'google_cloud') return respond({ data: { translations: [{ translatedText: '你好' }] } });
                        if (engine === 'deepl') return respond({ translations: [{ text: '你好' }] });
                        if (engine === 'baidu') return respond({ trans_result: [{ src: 'Hello', dst: '你好' }] });
                        if (engine === 'claude') return respond({ content: [{ text: '[1] 你好' }] });
                        return respond({ choices: [{ message: { content: '[1] 你好' } }] });
                    };
                    assert.equal((await message({ type: 'TEST_ENGINE_CONNECTION', engine }, extension)).success, true, engine);
                    assert.equal(calls, 1);
                }
            } finally { settings.api_keys = priorKeys; }
        });
        await it('术语保存校验、去重、防并发丢数据和失败响应', async () => {
            const request = { type: 'SAVE_GLOSSARY_CORRECTION', keyword: 'Widget', badWord: '部件', goodWord: '控件' };
            assert.equal((await message({ ...request, keyword: ' '.repeat(201) })).success, false);
            assert.equal((await message(request)).success, true);
            assert.equal((await message(request)).success, true);
            assert.equal(glossary.length, 1);
            await Promise.all([message({ ...request, keyword: 'A' }), message({ ...request, keyword: 'B' })]);
            assert.equal(glossary.length, 3);
            assert.equal(await run('refineTranslation("Widget", "部件")'), '控件');
            writeFails = true;
            const failed = await message({ ...request, keyword: 'C' });
            assert.equal(failed.success, false);
            assert.equal(JSON.stringify(failed).includes('private-storage-error'), false);
            writeFails = false;
            glossary = Array.from({ length: 1000 }, (_, index) => ({ keyword: `k${index}`, badWord: '旧', goodWord: '新' }));
            assert.equal((await message(request)).success, false);
        });
        await it('弹窗术语增删拒绝网页sender和无效输入', async () => {
            for (const request of [
                { type: 'ADD_GLOSSARY_ITEM', keyword: 'A', badWord: '旧', goodWord: '新' },
                { type: 'DELETE_GLOSSARY_ITEM', signature: 'A\u0001旧\u0001新' }
            ]) {
                for (const sender of [content, { id: 'other' }, {}]) assert.equal((await message(request, sender)).error, 'forbidden');
            }
            for (const signature of ['', 'x'.repeat(603), null]) {
                assert.equal((await message({ type: 'DELETE_GLOSSARY_ITEM', signature }, extension)).success, false);
            }
            assert.equal((await message({ type: 'ADD_GLOSSARY_ITEM', keyword: 'A', badWord: '', goodWord: '新' }, extension)).success, false);
            glossary = [];
            const item = { keyword: 'a'.repeat(200), badWord: 'b'.repeat(200), goodWord: 'c'.repeat(200) };
            assert.equal((await message({ type: 'ADD_GLOSSARY_ITEM', ...item }, extension)).success, true);
            const signature = `${item.keyword}\u0001${item.badWord}\u0001${item.goodWord}`;
            assert.equal(signature.length, 602);
            assert.equal((await message({ type: 'DELETE_GLOSSARY_ITEM', signature }, extension)).success, true);
            assert.equal(glossary.length, 0);
        });
        await it('弹窗添加、网页纠错和按签名删除交错时同队列写入，不丢数据或复活删除', async () => {
            const original = { keyword: 'Original', badWord: '旧', goodWord: '新' };
            glossary = [original];
            let release, started;
            const blocked = new Promise(resolve => { release = resolve; });
            const entered = new Promise(resolve => { started = resolve; });
            let writes = 0;
            beforeWrite = async () => { if (++writes === 1) { started(); await blocked; } };
            const add = message({ type: 'ADD_GLOSSARY_ITEM', keyword: 'Popup', badWord: '旧', goodWord: '新' }, extension);
            await entered;
            const remove = message({ type: 'DELETE_GLOSSARY_ITEM', signature: 'Original\u0001旧\u0001新' }, extension);
            const correct = message({ type: 'SAVE_GLOSSARY_CORRECTION', keyword: 'Reading', badWord: '旧', goodWord: '新' });
            await new Promise(resolve => setImmediate(resolve));
            assert.equal(writes, 1, '前一个写入完成前，后续操作不能并发读改写');
            release();
            assert.ok((await Promise.all([add, remove, correct])).every(response => response.success));
            assert.deepEqual(plain(glossary.map(item => item.keyword)), ['Popup', 'Reading']);
            beforeWrite = async () => {};
            assert.equal((await message({ type: 'DELETE_GLOSSARY_ITEM', signature: 'Popup\u0001旧\u0001新' }, extension)).success, true);
            assert.equal((await message({ type: 'DELETE_GLOSSARY_ITEM', signature: 'Popup\u0001旧\u0001新' }, extension)).success, true);
            assert.deepEqual(plain(glossary.map(item => item.keyword)), ['Reading']);
        });
        await it('术语读失败或损坏时增删不覆盖原存储，队列随后可恢复', async () => {
            const requests = [
                { type: 'ADD_GLOSSARY_ITEM', keyword: 'A', badWord: '旧', goodWord: '新' },
                { type: 'DELETE_GLOSSARY_ITEM', signature: 'A\u0001旧\u0001新' }
            ];
            readFails = true;
            for (const request of requests) assert.equal((await message(request, extension)).success, false);
            readFails = false;
            glossary = { malformed: true };
            for (const request of requests) {
                assert.equal((await message(request, extension)).success, false);
                assert.deepEqual(glossary, { malformed: true });
            }
            glossary = [null];
            for (const request of requests) assert.equal((await message(request, extension)).success, false);
            assert.deepEqual(glossary, [null]);
            glossary = [];
            assert.equal((await message(requests[0], extension)).success, true);
        });
        await it('术语校对保留已有完整正确词，同时校正同句其他错误词', async () => {
            glossary = [];
            run('compiledGlossary = null');
            context.fetch = async () => respond({ choices: [{ message: { content: '[1] 提示词\n[2] 嵌入向量\n[3] 注意力机制' } }] });
            const translated = await run("translateWithLLM(['prompt','embedding','attention'],'zh-CN','openai','test')");
            assert.deepEqual(plain(translated), { prompt: '提示词', embedding: '嵌入向量', attention: '注意力机制' });
            assert.equal(await run("refineTranslation('prompt embedding attention', '提示词和提示；嵌入向量和嵌入；注意力机制和注意')"), '提示词和提示词；嵌入向量和嵌入向量；注意力机制和注意力机制');
        });
        await it('扩展、缩短和相等术语正确替换，多次校对保持幂等', async () => {
            glossary = [
                { keyword: 'Robot', badWord: '智能机器人', goodWord: '机器人' },
                { keyword: 'gadgetcase', badWord: '钮', goodWord: '按钮' },
                { keyword: 'samecase', badWord: '保留', goodWord: '保留' },
                { keyword: 'othercase', badWord: '甲错误', goodWord: '乙正确' }
            ];
            run('compiledGlossary = null');
            for (const [source, input, expected] of [
                ['Robot', '智能机器人和机器人和智能机器人', '机器人和机器人和机器人'],
                ['workflow', '工作流程和工作流和工作流程', '工作流和工作流和工作流'],
                ['hallucination', '产生幻觉和幻觉和产生幻觉', '幻觉和幻觉和幻觉'],
                ['emoji', '表情符号和表情和表情符号', '表情和表情和表情'],
                ['gadgetcase', '按钮和钮和按钮和钮', '按钮和按钮和按钮和按钮'],
                ['samecase', '保留和保留', '保留和保留'],
                ['othercase', '甲错误和乙正确和甲错误', '乙正确和乙正确和乙正确'],
                ['prompt embedding attention', '提示词、提示、提示词；嵌入向量、嵌入、嵌入向量；注意力机制、注意、注意力机制',
                    '提示词、提示词、提示词；嵌入向量、嵌入向量、嵌入向量；注意力机制、注意力机制、注意力机制']
            ]) {
                context.termSource = source;
                context.termInput = input;
                const once = await run('refineTranslation(termSource, termInput)');
                assert.equal(once, expected, source);
                context.termInput = once;
                assert.equal(await run('refineTranslation(termSource, termInput)'), expected, `${source} repeated`);
            }
            glossary = [];
            run('compiledGlossary = null');
        });
        await it('MyMemory逐条来源传播，Google和付费缓存都不冒领', async () => {
            context.fetch = async url => String(url).includes('mymemory')
                ? respond({ responseStatus: 200, responseData: { translatedText: '备用译文' } })
                : { ok: false, status: 503 };
            for (const engine of ['google_free', 'deepl']) {
                const response = await run(`_handleBatchTranslation(['Hello'], {targetLang:'zh-CN', engine:'${engine}'})`);
                assert.equal(response.results.Hello, '备用译文');
                assert.equal(response.sources.Hello, 'mymemory');
                assert.deepEqual(plain(response.cacheableResults), {});
                assert.equal(response.fallbackUsed, true);
            }
            const compare = await message({ type: 'TRANSLATE_COMPARE', text: 'Hello' });
            assert.equal(compare.results.primary.sourceEngine, 'mymemory');
            assert.equal(compare.results.secondary.sourceEngine, 'mymemory');
        });
        await it('Google分组回退保留逐条混合来源，只缓存Google真实结果', async () => {
            context.fetch = async url => {
                const parsed = new URL(url);
                if (String(url).includes('mymemory')) return respond({ responseStatus: 200, responseData: { translatedText: '备用' } });
                const q = parsed.searchParams.get('q');
                if (q === 'First') return respond([[['第一', 'First']]]);
                return { ok: false, status: 503 };
            };
            const response = await run("_handleBatchTranslation(['First','Second'], {targetLang:'zh-CN',engine:'google_free'})");
            assert.deepEqual(plain(response.sources), { First: 'google_free', Second: 'mymemory' });
            assert.deepEqual(plain(response.cacheableResults), { First: '第一' });
        });
        await it('所选付费引擎真实成功才可缓存，跨组重复原文只请求一次', async () => {
            let calls = 0;
            context.fetch = async () => { calls++; return respond({ choices: [{ message: { content: '[1] 正确译文' } }] }); };
            const response = await run("_handleBatchTranslation(['Hello'.repeat(200), 'Hello'.repeat(200)], {targetLang:'zh-CN',engine:'openai'})");
            assert.equal(calls, 1);
            assert.equal(response.sources['Hello'.repeat(200)], 'openai');
            assert.equal(response.cacheableResults['Hello'.repeat(200)], '正确译文');
            assert.equal(response.fallbackUsed, false);
        });
        await it('划词对比各自报告故障，主引擎失败不重复请求备用线路', async () => {
            const saved = { ...settings };
            settings.translate_engine = 'deepl';
            settings.api_keys = { deepl: 'test' };
            const hosts = [];
            try {
                context.fetch = async url => {
                    const host = new URL(url).hostname;
                    hosts.push(host);
                    if (host === 'api.deepl.com') return respond({ translations: [] });
                    if (host === 'translate.googleapis.com') return { ok: false, status: 429, headers: { get: () => '120' } };
                    return respond({ responseStatus: 200, responseData: { translatedText: '备用译文' } });
                };
                const first = await message({ type: 'TRANSLATE_COMPARE', text: 'Hello' });
                assert.equal(first.results.primary.failureCode, 'unavailable');
                assert.equal(first.results.secondary.sourceEngine, 'mymemory');
                assert.equal(first.results.secondary.failureCode, undefined);
                run('providerCooldowns.clear()');
                hosts.length = 0;
                context.fetch = async url => {
                    const host = new URL(url).hostname;
                    hosts.push(host);
                    if (host === 'api.deepl.com') return { ok: false, status: 429 };
                    throw new Error('fixture-network-error');
                };
                const second = await message({ type: 'TRANSLATE_COMPARE', text: 'Hello' });
                assert.equal(second.results.primary.failureCode, 'limited');
                assert.equal(second.results.secondary.failureCode, 'network');
                assert.equal(hosts.length, 3);
                assert.equal(JSON.stringify(second).includes('fixture-network-error'), false);
            } finally {
                Object.assign(settings, saved);
                run('providerCooldowns.clear()');
            }
        });
        await it('坏术语不阻断正常翻译，异常数据和含分隔符输入不得写回', async () => {
            const item = { keyword: 'Widget', badWord: '部件', goodWord: '控件' };
            for (const damaged of [{}, [null], [{ ...item, keyword: 2 }]]) {
                glossary = damaged;
                run('compiledGlossary = null');
                assert.equal(await run('refineTranslation("prompt", "提示")'), '提示词');
                assert.equal((await message({ type: 'ADD_GLOSSARY_ITEM', ...item }, extension)).success, false);
                assert.equal(glossary, damaged);
            }
            glossary = [];
            assert.equal((await message({ type: 'SAVE_GLOSSARY_CORRECTION', ...item, goodWord: '错\u0001词' })).success, false);
            assert.equal(glossary.length, 0);
        });
        await it('本次术语校对不再把刚生成的正确词当成下一个错词反复扩写', async () => {
            glossary = [
                { keyword: 'Widget', badWord: '甲', goodWord: '乙乙' },
                { keyword: 'Widget', badWord: '乙', goodWord: '丙丙' }
            ];
            run('compiledGlossary = null');
            assert.equal(await run('refineTranslation("Widget", "甲与乙")'), '乙乙与丙丙');
            glossary = [];
            run('compiledGlossary = null');
        });
        await it('更新术语时迟到的同步读取不污染新结果，读取失败后可恢复', async () => {
            const sync = context.chrome.storage.sync;
            const original = sync.get;
            let resume;
            try {
                glossary = [];
                run('compiledGlossary = null');
                sync.get = () => new Promise(resolve => { resume = resolve; });
                const pending = run('buildCompiledGlossary()');
                sync.get = original;
                const item = { keyword: 'Widget', badWord: '部件', goodWord: '控件' };
                assert.equal((await message({ type: 'ADD_GLOSSARY_ITEM', ...item }, extension)).success, true);
                resume({ user_glossary: [] });
                await pending;
                assert.equal(await run('refineTranslation("Widget", "部件")'), '控件');
                run('compiledGlossary = null');
                readFails = true;
                assert.equal(await run('refineTranslation("Widget", "部件")'), '部件');
                readFails = false;
                assert.equal(await run('refineTranslation("Widget", "部件")'), '控件');
            } finally {
                readFails = false;
                glossary = [];
                sync.get = original;
                run('compiledGlossary = null');
            }
        });
        await it('缓存导入只写可命中的键和非空译文，按事务结果计数', async () => {
            const key = (text, version = 2, lang = 'zh-CN', engine = 'google_free') =>
                JSON.stringify([version, lang, engine, text]);
            const records = new Map([[key('saved'), '已有译文']]);
            let abort = false;
            context.chrome.alarms.get = noop;
            context.db = {
                transaction() {
                    const pending = new Map();
                    const tx = { objectStore: () => ({ put: (value, id) => pending.set(id, value.v) }) };
                    queueMicrotask(() => {
                        if (abort) return tx.onabort();
                        for (const [id, value] of pending) records.set(id, value);
                        tx.oncomplete();
                    });
                    return tx;
                },
            };
            run('cacheDB = Promise.resolve(db)');
            const save = entries => message({ type: 'CACHE_PUT_BATCH', entries }, extension);
            const invalid = {
                a: 1, b: false, legacy: '旧缓存', [key('saved')]: ' ', [key('bad')]: { v: 1 },
                [key('a\nb')]: '旧版', [key('abc', 3)]: '错版', [key('x', 2, 'INVALID')]: '未知语言',
                [key('x', 2, 'ja', 'other')]: '未知引擎', [key(' ')]: '空原文', [key('x'.repeat(1501))]: '过长',
                [key('spaces').replace(',', ', ')]: '非规范键',
                [key(' padded')]: '开头空格', [key('a\nb ', 3)]: '结尾空格',
                [key('left\nright', 3)]: '只有一行',
            };
            const skipped = Object.keys(invalid).length;
            const generation = settings.cache_generation || 0;
            for (const entries of [null, [], 'text', {}]) assert.equal((await save(entries)).success, false);
            assert.deepEqual(plain(await save(invalid)), { success: false, written: 0, skipped });
            assert.equal(settings.cache_generation || 0, generation);
            assert.deepEqual([...records], [[key('saved'), '已有译文']]);
            const valid = { [key('Hello')]: '你好', [key('a\nb', 3)]: '甲\n乙' };
            assert.deepEqual(plain(await save({ ...valid, ...invalid })), { success: true, written: 2, skipped });
            assert.equal(settings.cache_generation, generation + 1);
            assert.equal((await message({ type: 'CACHE_PUT_BATCH', generation, entries: { [key('Hello')]: '旧内容' } })).success, false);
            assert.deepEqual([...records], [[key('saved'), '已有译文'], ...Object.entries(valid)]);
            abort = true;
            assert.equal((await save({ [key('saved')]: '未提交' })).success, false);
            assert.equal(records.get(key('saved')), '已有译文');
        });
    } finally {
        timers.forEach(item => clearTimeout(item.timer));
    }
};
