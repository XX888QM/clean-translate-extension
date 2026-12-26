// 真源码边界回归：节点和消息使用最小替身，浏览器交互另行验收。
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

module.exports = async function runReadingRegressions(it) {
    const noop = () => {};
    const changes = [];
    const ctx = vm.createContext({ module: { exports: {} }, console, setTimeout, clearTimeout,
        chrome: { runtime: { id: 'test', onMessage: { addListener: noop } },
            storage: { onChanged: { addListener: fn => changes.push(fn) } } },
        ...require('../site-policy.js'),
        window: { addEventListener: noop }, document: { addEventListener: noop, getElementById: () => null },
        NodeFilter: { SHOW_TEXT: 4 }, Node: { ELEMENT_NODE: 1 } });
    vm.runInContext(fs.readFileSync(path.join(__dirname, '../content.js'), 'utf8'), ctx);
    const run = code => vm.runInContext(code, ctx);
    await it('段落按点击位置截取，空行内不发请求，单个换行和超长邻段不影响当前段', () => {
        const pick = run('paragraphAt');
        for (const boundary of ['\n\n', '\r\n\r\n', '\r\r', '\n \t\n', '\u2028\u2028', '\n\n\n']) {
            const source = 'First' + boundary + 'Second';
            assert.equal(pick(source, 2), 'First');
            assert.equal(pick(source, 6), '');
            assert.equal(pick(source, 5 + boundary.length), 'Second');
            assert.equal(pick(source, -1), '');
        }
        assert.equal(pick('Hello\r\nWorld', 1), 'Hello\r\nWorld');
        assert.equal(pick('First\u2029Second', 9), 'Second');
        assert.equal(pick('First\n\n' + 'a'.repeat(20001), 2), 'First');
        assert.equal(pick('First\n\n' + 'a'.repeat(20001), 12), null);
    });
    await it('精译收集原节点和原文，按1500切片并拒绝超过20000字的段落', () => {
        ctx.parent = { tagName: 'P', className: '', isContentEditable: false, closest: () => null };
        ctx.node = { nodeValue: '旧译文', parentNode: ctx.parent, isConnected: true };
        ctx.nodes = [ctx.node];
        ctx.parent.closest = selector => selector.startsWith('p,') ? ctx.parent : null;
        ctx.document.createTreeWalker = () => { let i = 0; return { nextNode: () => ctx.nodes[i++] || null }; };
        run('originalTextMap.set(node, "Sentence. ".repeat(200)); globalThis.snapshot = collectRefinementNodes(node)');
        assert.equal(ctx.snapshot.length, 1);
        assert.equal(ctx.snapshot[0].node, ctx.node);
        assert.equal(ctx.snapshot[0].current, '旧译文');
        assert.ok(ctx.snapshot[0].parts.every(part => part.length <= 1500));
        run('originalTextMap.set(node, "a".repeat(20001))');
        assert.throws(() => run('collectRefinementNodes(node)'), /20000/);
    });
    await it('精译只有完整成功响应才产生预览，失败不能混入旧文或部分译文', () => {
        run('globalThis.plan = [{source:"Hello world",parts:["Hello ","world"]}]');
        assert.equal(run('buildRefinementPreview(plan,{Hello:"你好",world:"世界"})[0]'), '你好 世界');
        assert.throws(() => run('buildRefinementPreview(plan,{Hello:"你好"})'), /完整/);
    });
    await it('节点变化、断开、取消和设置切换均禁止精译覆盖', () => {
        run('globalThis.snapshot = [{node,current:"旧译文"}]; globalThis.session = {requestId:selectionRequestId,generation:translationGeneration,nodes:snapshot}; refinementSession = session');
        assert.equal(run('isRefinementCurrent(session)'), true);
        ctx.node.nodeValue = '网页更新';
        assert.equal(run('isRefinementCurrent(session)'), false);
        ctx.node.nodeValue = '旧译文'; ctx.node.isConnected = false;
        assert.equal(run('isRefinementCurrent(session)'), false);
        ctx.node.isConnected = true;
        run('hideSelectionPopup()');
        assert.equal(run('isRefinementCurrent(session)'), false);
        run('session.requestId = selectionRequestId; refinementSession = session; translationGeneration++');
        assert.equal(run('isRefinementCurrent(session)'), false);
    });
    await it('来源摘要按实际来源统计，缓存明确标记本地缓存', () => {
        assert.equal(run('summarizeTranslationSources(new Map([["Hello","google_free"],["World","mymemory"],["Again","local_cache"]])).local_cache'), 1);
        assert.equal(run('translationSourceName("mymemory")'), 'MyMemory');
        assert.equal(run('translationSourceName("local_cache")'), '本地缓存');
    });
    function element(tag) {
        const item = { tagName: tag.toUpperCase(), children: [], style: {}, dataset: {}, isConnected: true,
            classList: { add: noop, remove: noop }, setAttribute: noop, focus: noop,
            addEventListener(name, fn) { this[name] = fn; },
            appendChild(child) { this.children.push(child); child.parentNode = this; return child; },
            insertBefore(child, before) { const index = this.children.indexOf(before); this.children.splice(index < 0 ? this.children.length : index, 0, child); child.parentNode = this; },
            contains(target) { return target === this || this.children.some(child => child.contains?.(target)); },
            remove() { this.parentNode.children.splice(this.parentNode.children.indexOf(this), 1); this.isConnected = false; },
            getBoundingClientRect: () => ({ width: 350, height: 200 }),
            closest: () => null,
        };
        Object.defineProperty(item, 'textContent', { get() { return this.text || ''; }, set(text) { this.text = text; this.children = []; } });
        return item;
    }
    const descendants = root => root.children.flatMap(child => [child, ...descendants(child)]);
    const button = text => descendants(ctx.document.body).find(item => item.tagName === 'BUTTON' && item.textContent === text && item.isConnected !== false);
    const trusted = { isTrusted: true, preventDefault: noop };
    ctx.document.body = element('body');
    ctx.document.head = element('head');
    ctx.document.createElement = element;
    ctx.requestAnimationFrame = fn => fn();
    Object.assign(ctx.window, { innerWidth: 800, innerHeight: 600, scrollX: 0, scrollY: 0 });
    ctx.chrome.storage.local = { get: async () => ({ target_lang: 'zh-CN' }) };
    run('showToast = () => {}');
    function resetParagraph() {
        ctx.parent = element('p');
        ctx.parent.closest = selector => selector.startsWith('p,') ? ctx.parent : null;
        ctx.nodes = ['First source', 'Second source'].map(source => ({ nodeValue: '旧' + source, parentNode: ctx.parent, isConnected: true }));
        ctx.node = ctx.nodes[0];
        run('nodes.forEach((node,i) => originalTextMap.set(node, ["First source","Second source"][i]))');
    }
    const engines = { success: true, engines: [{ id: 'openai', name: 'OpenAI', configured: true }], selectedEngine: 'openai' };
    await it('精译预览不改变原节点，只有可信确认才逐节点替换并可还原', async () => {
        resetParagraph();
        const first = ctx.nodes[0];
        ctx.sendMessageWithRetry = async request => request.type === 'GET_REFINEMENT_ENGINES' ? engines :
            { success: true, targetLang: 'zh-CN', engine: 'openai', results: { 'First source': '第一条精译', 'Second source': '第二条精译' } };
        await run('showRefinementPopup(node,20,20)');
        await button('生成精译预览').click(trusted);
        assert.equal(first.nodeValue, '旧First source');
        button('确认替换本段').click({ isTrusted: false });
        assert.equal(first.nodeValue, '旧First source');
        button('确认替换本段').click(trusted);
        assert.equal(ctx.nodes[0], first);
        assert.equal(first.nodeValue, '第一条精译');
        assert.equal(ctx.nodes[1].nodeValue, '第二条精译');
        assert.equal(run('originalTextMap.get(node)'), 'First source');
        assert.equal(run('refinementSession'), null);
    });
    await it('段内新增文字的动态翻译晚到时，不覆盖已确认的整段精译', async () => {
        resetParagraph();
        ctx.window.location = { hostname: 'page.example', protocol: 'https:' };
        ctx.Node.TEXT_NODE = 3;
        Object.assign(ctx.nodes[1], { nodeType: 3, nodeValue: 'Second source' });
        run('applyTextToNode(node,"第一条旧译文")');
        let finish;
        ctx.sendMessageWithRetry = async request => {
            if (request.type === 'GET_REFINEMENT_ENGINES') return engines;
            if (request.type === 'TRANSLATE_TEXT_BATCH') return new Promise(resolve => { finish = resolve; });
            if (request.type === 'REFINE_TEXT') return { success: true, targetLang: 'zh-CN', engine: engines.selectedEngine,
                results: { 'First source': '第一条精译', 'Second source': '第二条精译' } };
            return { success: true, results: {} };
        };
        const pending = run('performTranslation([nodes[1]], true)');
        await new Promise(resolve => setImmediate(resolve));
        await run('showRefinementPopup(node,20,20)');
        await button('生成精译预览').click(trusted);
        button('确认替换本段').click(trusted);
        assert.equal(ctx.nodes[1].nodeValue, '第二条精译');
        finish({ success: true, targetLang: 'zh-CN', engine: 'google_free', results: { 'Second source': '晚到译文' } });
        await pending;
        assert.equal(ctx.nodes[1].nodeValue, '第二条精译');
        run('restoreOriginal(true)');
        assert.equal(ctx.nodes[1].nodeValue, 'Second source');
    });
    await it('合成精译点击不发请求，取消后的晚到响应不得出现预览或改文', async () => {
        resetParagraph();
        let calls = 0, release;
        const pending = new Promise(resolve => { release = resolve; });
        ctx.sendMessageWithRetry = async request => {
            if (request.type === 'GET_REFINEMENT_ENGINES') return engines;
            calls++;
            return pending;
        };
        await run('showRefinementPopup(node,20,20)');
        const generate = button('生成精译预览');
        await generate.click({ isTrusted: false });
        assert.equal(calls, 0);
        const task = generate.click(trusted);
        await new Promise(resolve => setImmediate(resolve));
        assert.equal(calls, 1);
        run('hideSelectionPopup()');
        release({ success: true, targetLang: 'zh-CN', engine: 'openai', results: { 'First source': '旧请求', 'Second source': '旧请求' } });
        await task;
        assert.equal(ctx.nodes[0].nodeValue, '旧First source');
        assert.equal(run('selectionPopup.hidden'), true);
        assert.equal(button('确认替换本段').hidden, true);
    });
    await it('精译返回缺项时不能确认、失败保留整个段落当前译文', async () => {
        resetParagraph();
        ctx.sendMessageWithRetry = async request => request.type === 'GET_REFINEMENT_ENGINES' ? engines :
            { success: true, targetLang: 'zh-CN', engine: 'openai', results: { 'First source': '仅一条' } };
        await run('showRefinementPopup(node,20,20)');
        await button('生成精译预览').click(trusted);
        assert.equal(button('确认替换本段').hidden, true);
        assert.equal(ctx.nodes[0].nodeValue, '旧First source');
        assert.equal(ctx.nodes[1].nodeValue, '旧Second source');
    });
    await it('划词纠错取消不写入，合成保存不写入，可信确认使用三字段协议', async () => {
        const calls = [];
        ctx.sendMessageWithRetry = async request => { calls.push(request); return { success: true }; };
        run('prepareSelectionPopup(20,20,"划词翻译结果"); appendEngineResult(selectionPopup,"OpenAI","旧译词",null,"Original","OpenAI")');
        button('纠错并记住术语').click(trusted);
        button('取消').click(trusted);
        assert.equal(calls.length, 0);
        button('纠错并记住术语').click(trusted);
        const form = descendants(ctx.document.body).find(item => item.tagName === 'FORM');
        const inputs = descendants(form).filter(item => item.tagName === 'INPUT');
        inputs[2].value = '正确译词';
        await form.submit(trusted); // requestSubmit() 的 submit 也可能 isTrusted=true，不能视为保存授权。
        await button('确认保存并同步').click({ isTrusted: false });
        assert.equal(calls.length, 0);
        await button('确认保存并同步').click(trusted);
        assert.equal(calls.length, 1);
        assert.equal(calls[0].type, 'SAVE_GLOSSARY_CORRECTION');
        assert.equal(calls[0].keyword, 'Original');
        assert.equal(calls[0].badWord, '旧译词');
        assert.equal(calls[0].goodWord, '正确译词');
    });

    await it('无段落容器只监听当前文本，待处理变化即使改回也禁止确认', async () => {
        resetParagraph();
        ctx.parent.closest = () => null;
        let observed;
        let pending = [];
        ctx.MutationObserver = class {
            constructor(callback) { this.callback = callback; }
            observe(root) { observed = root; }
            disconnect() {}
            takeRecords() { const records = pending; pending = []; return records; }
        };
        ctx.sendMessageWithRetry = async () => engines;
        try {
            await run('showRefinementPopup(node,20,20)');
            assert.equal(observed, ctx.node, '不能监听body，否则气泡自身更新会使精译失效');
            assert.equal(run('isRefinementCurrent(refinementSession)'), true);
            pending = [{ type: 'characterData', target: ctx.node }];
            assert.equal(run('isRefinementCurrent(refinementSession)'), false);
            run('hideSelectionPopup()');
        } finally {
            delete ctx.MutationObserver;
        }
    });
    await it('部分失败重试保留实际备用来源，缓存命中单独注明本地缓存', async () => {
        resetParagraph();
        ctx.document.title = '';
        run('getTextNodes = () => nodes; getTranslatableAttrs = () => []; showProgressBar = () => {}; hideProgressBar = () => {}; updateProgress = () => {}; saveCache = entries => Object.entries(entries).forEach(([key,value]) => cacheSet(key,value)); translationCache.clear(); nodes.forEach(node => applyTextToNode(node, node.nodeValue)); restoreOriginal(true)');
        ctx.chrome.storage.local.get = async () => ({ target_lang: 'zh-CN', translate_engine: 'deepl' });
        let calls = 0;
        ctx.sendMessageWithRetry = async request => {
            if (request.type !== 'TRANSLATE_TEXT_BATCH') return { success: true, results: {} };
            calls++;
            return { success: true, targetLang: 'zh-CN', engine: 'deepl', fallbackUsed: true,
                results: calls === 1 ? { 'First source': '第一条' } : { 'Second source': '第二条' },
                sources: calls === 1 ? { 'First source': 'mymemory' } : { 'Second source': 'google_free' }, cacheableResults: {} };
        };
        const first = await run('performTranslation()');
        assert.equal(first.failed, 1);
        const second = await run('performTranslation()');
        assert.equal(second.sourceCounts.mymemory, 1);
        assert.equal(second.sourceCounts.google_free, 1);
        assert.match(second.sourceSummary, /MyMemory 1 片段/);
        assert.equal(calls, 2);
        run('restoreOriginal(true); nodes = [nodes[0]]; cacheSet(translationCacheKey("First source","zh-CN","deepl"),"缓存译文")');
        const cached = await run('performTranslation()');
        assert.equal(cached.sourceCounts.local_cache, 1);
        assert.match(cached.sourceSummary, /本地缓存/);
        assert.equal(calls, 2);
    });

};
