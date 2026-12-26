// 弹窗真源码回归：模拟 storage 和消息边界，检查配置与迟到响应。
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

module.exports = async function runPopupEngineRegressions(it) {
    function setup(engine = 'openai') {
        return setupWithSettings(engine, {});
    }

    function setupWithSettings(engine, initial) {
        const elements = new Map();
        const element = id => {
            if (!elements.has(id)) elements.set(id, {
                value: '', textContent: '', style: {}, disabled: false, hidden: false,
                listeners: {}, classList: { toggle() {}, contains() { return false; } },
                addEventListener(type, listener) { this.listeners[type] = listener; },
                setAttribute() {}, appendChild() {},
            });
            return elements.get(id);
        };
        const settings = { translate_engine: engine, api_keys: { openai: 'saved-key', deepl: 'deepl-key', baidu_key: 'baidu-key', baidu_appid: 'saved-app' } };
        Object.assign(settings, initial);
        const requests = [];
        const runtime = {
            id: 'test', onMessage: { addListener() {} },
            sendMessage(message, callback) {
                if (['TEST_ENGINE_CONNECTION', 'TEST_BACKUP_CONNECTION', 'ADD_GLOSSARY_ITEM', 'DELETE_GLOSSARY_ITEM'].includes(message.type)) requests.push({ message, callback });
                else callback({ success: true, count: 0 });
            },
        };
        const local = {
            get(keys, callback) { return callback ? callback(settings) : Promise.resolve(structuredClone(settings)); },
            set(values, callback) { Object.assign(settings, values); callback?.(); },
        };
        const context = vm.createContext({
            document: { getElementById: element, createElement: () => element(Symbol()) },
            chrome: { runtime, storage: { local, sync: local }, tabs: { query(options, callback) { callback([]); } } },
            navigator: { locks: { request: (name, operation) => operation() } },
            console, URL, setTimeout() {},
        });
        vm.runInContext(fs.readFileSync(path.join(__dirname, '../site-policy.js'), 'utf8'), context);
        vm.runInContext(fs.readFileSync(path.join(__dirname, '../popup.js'), 'utf8'), context);
        const click = id => element(id).listeners.click();
        const change = value => { element('engineSelect').value = value; element('engineSelect').listeners.change(); };
        return { element, settings, requests, runtime, local, context, click, change };
    }

    await it('配置不可用时禁止按界面默认值启动翻译，仍可还原', () => {
        const p = setup('google_free');
        const sent = [];
        p.context.chrome.tabs = {
            query: (_, done) => done([{ id: 55 }]),
            sendMessage: (_, request, done) => { sent.push(request.type); done(); }
        };
        p.element('engineSelect').disabled = true;
        p.element('status').textContent = '设置读取失败，请重新打开弹窗';
        for (const button of ['translateBtn', 'retryBtn', 'retranslateBtn']) p.click(button);
        assert.match(p.element('status').textContent, /设置读取失败/);
        p.click('restoreBtn');
        assert.deepEqual(sent, ['RESTORE_ORIGINAL']);
    });

    await it('导入按后台写入和跳过数提示，不覆盖翻译状态，失败后可重选', async () => {
        const p = setup();
        const status = p.element('cacheImportStatus');
        const input = p.element('importCacheFile');
        p.element('status').textContent = '翻译中';
        let failed, result, requests = 0;
        status.classList.toggle = (name, enabled) => { if (name === 'error') failed = enabled; };
        p.runtime.sendMessage = (message, callback) => {
            if (message.type === 'CACHE_COUNT') return callback({ success: true, count: 8 });
            requests++;
            if (result instanceof Error) return Promise.reject(result);
            return Promise.resolve(result);
        };
        const read = async text => {
            input.value = 'cache.json';
            input.files = [{ text: async () => {
                if (text instanceof Error) throw text;
                return text;
            } }];
            await input.listeners.change({ target: input });
            assert.equal(input.value, '');
            assert.equal(p.element('importCacheBtnTrigger').disabled, false);
            assert.equal(p.element('status').textContent, '翻译中');
        };
        await read(new Error('private'));
        assert.match(status.textContent, /读取失败/);
        for (const text of ['{', 'null', '[]', '42']) {
            await read(text);
            assert.equal(failed, true);
            assert.match(status.textContent, /无效的缓存文件格式/);
        }
        assert.equal(requests, 0);
        const file = JSON.stringify({ a: 1, b: false });
        for (result of [new Error('private'), { success: false, error: 'private' }, { success: true }]) {
            await read(file);
            assert.equal(failed, true);
            assert.equal(status.textContent, '缓存导入失败，请重试');
        }
        result = { success: false, written: 0, skipped: 2 };
        await read(file);
        assert.equal(failed, true);
        assert.equal(status.textContent, '没有可导入的缓存，跳过 2 条无效记录');
        result = { success: true, written: 1, skipped: 2 };
        await read(JSON.stringify({ a: 1, b: false, '[2,"zh-CN","google_free","Hello"]': '你好' }));
        assert.equal(failed, false);
        assert.equal(status.textContent, '已导入 1 条缓存，跳过 2 条无效记录');
        assert.equal(p.element('cacheSize').textContent, '8 条');
    });
    await it('连接测试只发送引擎，不发送密钥，阻止连点并显示成功', () => {
        const p = setup();
        p.click('engineTestBtn');
        p.click('engineTestBtn');
        assert.equal(p.requests.length, 1);
        assert.deepEqual(JSON.parse(JSON.stringify(p.requests[0].message)), { type: 'TEST_ENGINE_CONNECTION', engine: 'openai' });
        assert.equal(p.element('engineTestBtn').disabled, true);
        p.requests[0].callback({ success: true, engine: 'openai', message: 'secret' });
        assert.match(p.element('engineTestStatus').textContent, /连接成功/);
        assert.equal(p.element('engineTestBtn').disabled, false);
    });
    await it('未保存和未配置的密钥不发送测试，免费 Google 可测试', () => {
        const p = setup();
        p.element('apiKeyInput').value = 'unsaved';
        p.click('engineTestBtn');
        assert.equal(p.requests.length, 0);
        assert.match(p.element('engineTestStatus').textContent, /先保存/);
        p.settings.api_keys.openai = '';
        p.change('openai');
        p.click('engineTestBtn');
        assert.equal(p.requests.length, 0);
        assert.match(p.element('engineTestStatus').textContent, /先填写并保存/);
        p.change('google_free');
        p.click('engineTestBtn');
        assert.equal(p.requests[0].message.engine, 'google_free');
    });
    await it('切换引擎和编辑输入后旧测试响应失效', () => {
        const p = setup();
        p.click('engineTestBtn');
        p.change('deepl');
        p.requests[0].callback({ success: true, engine: 'openai' });
        assert.equal(p.element('engineTestStatus').textContent, '');
        assert.equal(p.element('apiKeyInput').value, 'deepl-key');
        p.click('engineTestBtn');
        p.element('apiKeyInput').listeners.input();
        p.requests[1].callback({ success: true, engine: 'deepl' });
        assert.match(p.element('engineTestStatus').textContent, /先保存/);
    });
    await it('保存密钥后旧测试不得显示，存储失败保留输入', async () => {
        const p = setup();
        p.click('engineTestBtn');
        await p.click('apiKeySaveBtn');
        p.requests[0].callback({ success: true, engine: 'openai' });
        assert.equal(p.element('engineTestStatus').textContent, '');
        p.element('apiKeyInput').value = 'changed-key';
        p.local.set = async () => { throw new Error('private'); };
        await p.click('apiKeySaveBtn');
        assert.equal(p.element('apiKeyInput').value, 'changed-key');
        assert.equal(p.element('apiKeySaveBtn').textContent, '失败');
        p.click('engineTestBtn');
        assert.match(p.element('engineTestStatus').textContent, /先保存/);
    });
    await it('引擎、语言和双语写入失败恢复已保存值，不丢弃当前引擎输入', () => {
        const p = setupWithSettings('deepl', { target_lang: 'ja', bilingual_mode: true });
        p.local.set = (values, callback) => {
            p.runtime.lastError = { message: 'private' };
            callback();
            delete p.runtime.lastError;
        };
        p.element('apiKeyInput').value = 'draft';
        p.change('baidu');
        assert.equal(p.element('engineSelect').value, 'deepl');
        assert.equal(p.element('apiKeyInput').value, 'draft');
        for (const [id, field, value, saved] of [['targetLangSelect', 'value', 'en', 'ja'], ['bilingualToggle', 'checked', false, true]]) {
            const control = p.element(id);
            control[field] = value;
            control.listeners.change();
            assert.equal(control[field], saved);
            assert.equal(control.disabled, false);
            assert.match(p.element('status').textContent, /保存失败/);
        }
    });
    await it('保存期间继续编辑不把新输入标成已保存，测试使用已保存值', async () => {
        const p = setup('deepl');
        const input = p.element('apiKeyInput');
        input.value = 'first';
        const pending = p.click('apiKeySaveBtn');
        input.value = 'second';
        input.listeners.input();
        await pending;
        assert.equal(p.settings.api_keys.deepl, 'first');
        assert.equal(input.value, 'second');
        assert.notEqual(p.element('apiKeySaveBtn').textContent, '已保存');
        assert.match(p.element('engineTestStatus').textContent, /先保存/);
        p.click('engineTestBtn');
        assert.equal(p.requests.length, 0);
        await p.click('apiKeySaveBtn');
        assert.equal(p.settings.api_keys.deepl, 'second');
        assert.equal(p.element('apiKeySaveBtn').textContent, '已保存');
    });
    await it('两个窗口同时保存不同引擎时，在共享锁内重读并保留双方配置', async () => {
        const first = setup('deepl');
        const second = setup('baidu');
        let tail = Promise.resolve();
        const locks = {
            request(name, operation) {
                assert.equal(name, 'yx-engine-keys');
                tail = tail.then(operation);
                return tail;
            },
        };
        first.context.navigator.locks = second.context.navigator.locks = locks;
        second.context.chrome.storage.local = first.local;
        first.element('apiKeyInput').value = 'first';
        second.element('apiKeyInput').value = 'second';
        second.element('baiduAppIdInput').value = 'app';
        await Promise.all([first.click('apiKeySaveBtn'), second.click('apiKeySaveBtn')]);
        assert.equal(first.settings.api_keys.deepl, 'first');
        assert.equal(first.settings.api_keys.baidu_key, 'second');
        assert.equal(first.settings.api_keys.baidu_appid, 'app');
    });
    await it('密钥数据损坏或保存前读取失败，不覆盖配置且保留输入', async () => {
        for (const api_keys of [null, [], 'invalid', { deepl: 1 }]) {
            const p = setupWithSettings('deepl', { api_keys });
            assert.match(p.element('engineTestStatus').textContent, /读取失败/);
            assert.equal(p.element('apiKeyInput').disabled, true);
        }
        const p = setup('deepl');
        p.element('apiKeyInput').value = 'draft';
        let writes = 0;
        p.local.set = () => { writes++; };
        p.settings.api_keys = [];
        await p.click('apiKeySaveBtn');
        assert.match(p.element('engineTestStatus').textContent, /读取失败/);
        p.local.get = async () => { throw new Error('private'); };
        await p.click('apiKeySaveBtn');
        assert.equal(writes, 0);
        assert.equal(p.element('apiKeySaveBtn').disabled, false);
        assert.equal(p.element('apiKeyInput').value, 'draft');
        assert.doesNotMatch(p.element('engineTestStatus').textContent, /private/);
    });
    await it('术语损坏时提示错误，保留现有列表，正常读取后可恢复', () => {
        const p = setup();
        p.element('glossaryList').textContent = '已有术语';
        for (const value of [null, {}, [null], [{ keyword: 'x', badWord: 'a', goodWord: 'b\u0001c' }]]) {
            p.settings.user_glossary = value;
            p.context.loadGlossary();
            assert.match(p.element('glossaryStatus').textContent, /读取失败/);
            assert.equal(p.element('glossaryList').textContent, '已有术语');
        }
        p.settings.user_glossary = [];
        p.context.loadGlossary();
        assert.equal(p.element('glossaryList').textContent, '暂无自定义术语');
        assert.doesNotMatch(p.element('glossaryStatus').textContent, /读取失败/);
    });
    await it('导出遇到异常或无效响应时提示失败，不下载空文件，重试后释放链接', async () => {
        const p = setup();
        const downloads = [];
        const revoked = [];
        p.context.Blob = Blob;
        p.context.URL = { createObjectURL: () => 'blob:test', revokeObjectURL: url => revoked.push(url) };
        p.context.document.createElement = () => ({ click() { downloads.push(this.download); } });
        for (const response of [new Error('private'), { success: false }, { success: true }, { success: true, results: [] }]) {
            p.runtime.sendMessage = async () => {
                if (response instanceof Error) throw response;
                return response;
            };
            await p.click('exportCacheBtn');
            assert.equal(p.element('cacheImportStatus').textContent, '缓存导出失败，请重试');
            assert.equal(downloads.length, 0);
        }
        p.runtime.sendMessage = async () => ({ success: true, results: {} });
        await p.click('exportCacheBtn');
        assert.deepEqual(downloads, ['yx-translate-cache.json']);
        assert.deepEqual(revoked, ['blob:test']);
        assert.doesNotMatch(p.element('cacheImportStatus').textContent, /失败/);
    });
    await it('认证、限流及消息异常只显示净化错误，不误称额度不足', () => {
        const p = setup();
        for (const code of [401, 403, 429, 503]) {
            p.click('engineTestBtn');
            p.requests.at(-1).callback({ success: false, engine: p.element('engineSelect').value, statusCode: code, message: `HTTP ${code}: saved-key private-body` });
            const text = p.element('engineTestStatus').textContent;
            assert.match(text, new RegExp(String(code)));
            assert.doesNotMatch(text, /saved-key|private-body|额度不足/);
        }
        p.runtime.sendMessage = () => { throw new Error('saved-key'); };
        p.click('engineTestBtn');
        assert.match(p.element('engineTestStatus').textContent, /连接失败/);
        assert.equal(p.element('engineTestBtn').disabled, false);
    });
    await it('检测主备连接按服务去重，乱序回包独立显示，失败不能冒充成功', () => {
        const p = setup('google_free');
        p.click('checkRoutesBtn');
        p.click('checkRoutesBtn');
        p.click('engineTestBtn');
        assert.deepEqual(JSON.parse(JSON.stringify(p.requests.map(r => r.message))), [
            { type: 'TEST_ENGINE_CONNECTION', engine: 'google_free' }, { type: 'TEST_BACKUP_CONNECTION' }
        ]);
        p.requests[1].callback({ success: true, engine: 'mymemory' });
        assert.equal(p.element('engineTestBtn').disabled, true);
        assert.match(p.element('engineTestStatus').textContent, /MyMemory：连接成功/);
        p.requests[0].callback({ success: false, engine: 'google_free', failureCode: 'limited',
            statusCode: 429, message: 'HTTP 402 private-body' });
        const text = p.element('engineTestStatus').textContent;
        assert.match(text, /Google 免费：请求受限.*429/);
        assert.match(text, /MyMemory：连接成功/);
        assert.doesNotMatch(text, /402|private-body/);
        assert.equal(p.element('engineTestBtn').disabled, false);
        assert.equal(p.element('checkRoutesBtn').disabled, false);
    });
    await it('联合测试仅测试已保存的当前引擎及两条免费线路，修改输入后晚到结果失效', () => {
        const p = setup('deepl');
        p.click('checkRoutesBtn');
        assert.deepEqual(p.requests.map(r => r.message.engine), ['deepl', 'google_free', undefined]);
        assert.doesNotMatch(JSON.stringify(p.requests), /deepl-key/);
        p.element('apiKeyInput').value = 'changed';
        p.element('apiKeyInput').listeners.input();
        for (const r of p.requests) r.callback({ success: true, engine: r.message.engine || 'mymemory' });
        assert.match(p.element('engineTestStatus').textContent, /先保存/);
        p.click('checkRoutesBtn');
        assert.equal(p.requests.length, 3);
    });
    await it('连接异常只按标准分类提示，不从任意正文提取状态码', () => {
        const p = setup('google_free');
        for (const [failureCode, expected] of [['timeout', '超时'], ['network', '网络'], ['unavailable', '服务暂不可用']]) {
            p.click('engineTestBtn');
            p.requests.at(-1).callback({ success: false, engine: 'google_free', failureCode, message: 'HTTP 401 private-body' });
            const message = p.element('engineTestStatus').textContent;
            assert.ok(message.includes(expected));
            assert.doesNotMatch(message, /401|private-body/);
        }
    });
    await it('百度 APP ID 未保存时也不发请求', () => {
        const p = setup('baidu');
        p.element('baiduAppIdInput').value = 'unsaved-app';
        p.click('engineTestBtn');
        assert.equal(p.requests.length, 0);
    });
    await it('迟到的配置读取不能覆盖新引擎', () => {
        const p = setup();
        const reads = [];
        p.local.get = (keys, callback) => reads.push(callback);
        p.change('deepl');
        p.change('baidu');
        reads[0](p.settings);
        assert.equal(p.element('apiKeyInput').value, '');
        reads[1](p.settings);
        assert.equal(p.element('apiKeyInput').value, 'baidu-key');
    });
    await it('来源摘要追加一次，已有来源文案不重复', () => {
        const p = setup();
        for (const message of ['完成', '完成 · 本次来源：Google Free']) {
            p.context.outcome = { message, sourceSummary: '本次来源：Google Free', failed: 0 };
            vm.runInContext('showTranslationOutcome(outcome)', p.context);
            assert.equal(p.element('status').textContent, '完成 · 本次来源：Google Free');
        }
    });
    await it('术语新增只发后台消息，阻止连点，失败保留输入，成功才清空并刷新', () => {
        const p = setup();
        p.local.set = () => { throw new Error('弹窗不得直接写术语'); };
        const fill = () => {
            p.element('glossaryKeyword').value = 'agent';
            p.element('glossaryBad').value = '代理';
            p.element('glossaryGood').value = '智能体';
        };
        fill();
        p.click('glossaryAddBtn');
        p.click('glossaryAddBtn');
        assert.equal(p.requests.length, 1);
        assert.deepEqual(JSON.parse(JSON.stringify(p.requests[0].message)), {
            type: 'ADD_GLOSSARY_ITEM', keyword: 'agent', badWord: '代理', goodWord: '智能体',
        });
        p.requests[0].callback({ success: false, error: 'private error' });
        assert.equal(p.element('glossaryKeyword').value, 'agent');
        assert.match(p.element('glossaryStatus').textContent, /更新失败/);
        assert.doesNotMatch(p.element('glossaryStatus').textContent, /private error/);
        assert.equal(p.element('glossaryAddBtn').disabled, false);
        p.click('glossaryAddBtn');
        p.requests[1].callback({ success: true });
        assert.equal(p.element('glossaryKeyword').value, '');
        assert.equal(p.element('glossaryList').textContent, '暂无自定义术语');
    });
    await it('术语保存等待中的后续编辑不丢失，过长输入不发送', () => {
        const p = setup();
        p.element('glossaryKeyword').value = 'agent';
        p.element('glossaryBad').value = '代理';
        p.element('glossaryGood').value = '智能体';
        p.click('glossaryAddBtn');
        p.element('glossaryKeyword').value = 'new agent';
        p.requests[0].callback({ success: true });
        assert.equal(p.element('glossaryKeyword').value, 'new agent');
        p.element('glossaryBad').value = 'x'.repeat(201);
        p.element('glossaryGood').value = 'y';
        p.click('glossaryAddBtn');
        assert.equal(p.requests.length, 1);
        assert.match(p.element('glossaryStatus').textContent, /最多 200 字/);
    });
    await it('术语删除按签名发后台，失败保留列表，消息异常后允许重试', () => {
        const p = setup();
        p.local.set = () => { throw new Error('弹窗不得直接写术语'); };
        p.element('glossaryList').textContent = '已有术语';
        vm.runInContext('deleteGlossaryItemBySignature("agent\\u0001代理\\u0001智能体")', p.context);
        vm.runInContext('deleteGlossaryItemBySignature("agent\\u0001代理\\u0001智能体")', p.context);
        assert.equal(p.requests.length, 1);
        assert.equal(p.requests[0].message.type, 'DELETE_GLOSSARY_ITEM');
        assert.equal(p.requests[0].message.signature, 'agent\u0001代理\u0001智能体');
        p.requests[0].callback({ success: false });
        assert.equal(p.element('glossaryList').textContent, '已有术语');
        p.runtime.sendMessage = () => { throw new Error('private error'); };
        vm.runInContext('deleteGlossaryItemBySignature("signature")', p.context);
        assert.equal(p.element('glossaryAddBtn').disabled, false);
        assert.match(p.element('glossaryStatus').textContent, /更新失败/);
    });
};
