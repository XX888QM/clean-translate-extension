// 弹窗真源码回归：模拟站点状态、存储和多个弹窗共享的写入锁。
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const policy = new vm.Script(fs.readFileSync(require.resolve('../site-policy.js'), 'utf8'));
const popup = new vm.Script(fs.readFileSync(require.resolve('../popup.js'), 'utf8'));
const tick = () => new Promise(resolve => setImmediate(resolve));

function createStore(initial = {}) {
    const listeners = [];
    let tail = Promise.resolve();
    const store = {
        data: { ...initial },
        writes: [],
        onChanged: { addListener: fn => listeners.push(fn) },
        locks: {
            request(name, operation) {
                assert.equal(name, 'yx-site-preferences');
                const next = tail.then(operation);
                tail = next.catch(() => {});
                return next;
            },
        },
        update(values) {
            const changes = {};
            for (const [key, newValue] of Object.entries(structuredClone(values))) {
                changes[key] = { oldValue: store.data[key], newValue };
                store.data[key] = newValue;
            }
            for (const listener of listeners) listener(changes, 'local');
        },
    };
    return store;
}

function setup(store, current = { hostname: 'current.test', sensitive: false }) {
    const nodes = new Map();
    let document;
    function makeNode() {
        const classes = new Set();
        return {
            children: [], dataset: {}, style: {}, attributes: {}, listeners: {}, scrollTop: 0,
            set textContent(value) { this.text = value; this.children = []; },
            get textContent() { return this.text || ''; },
            setAttribute(name, value) { this.attributes[name] = value; },
            append(...children) { this.children.push(...children); },
            addEventListener(type, listener) { this.listeners[type] = listener; },
            classList: { toggle(name, on) { if (on) classes.add(name); else classes.delete(name); } },
            focus() { document.activeElement = this; },
        };
    }
    function element(id) {
        if (!nodes.has(id)) nodes.set(id, makeNode());
        return nodes.get(id);
    }
    document = { getElementById: element, createElement: makeNode, activeElement: null };
    element('sitePrefsDetails').querySelector = () => element('sitePrefsSummary');

    const runtime = {
        id: 'test', onMessage: { addListener(fn) { store.notify = fn; } },
        sendMessage(message, callback) { callback?.({ success: true, count: 0 }); },
    };
    const local = {
        get(keys, callback) {
            const data = structuredClone(Object.fromEntries(keys.filter(key => key in store.data).map(key => [key, store.data[key]])));
            if (keys.includes('site_preferences') && store.pauseRead) {
                const pause = store.pauseRead;
                delete store.pauseRead;
                pause(() => callback(data));
                return;
            }
            if ((keys.includes('site_preferences') && store.failRead) ||
                (keys.includes('selection_translate_mode') && store.failSelectionRead)) {
                runtime.lastError = { message: '存储错误详情' };
                callback(undefined);
                delete runtime.lastError;
                return;
            }
            callback(data);
        },
        set(values, callback) {
            if (store.failWrite) {
                runtime.lastError = { message: '存储错误详情' };
                callback();
                delete runtime.lastError;
                return;
            }
            store.writes.push(structuredClone(values));
            store.update(values);
            callback();
        },
    };
    const chrome = {
        runtime,
        storage: { local, onChanged: store.onChanged },
        tabs: {
            query(options, callback) { callback(current ? [{ id: 1 }] : []); },
            sendMessage(tab, message, callback) {
                if (store.delayed?.has(message.type)) store.delayed.set(message.type, callback);
                else if (message.type === 'GET_TRANSLATION_STATUS') callback(store.pageStatus);
                else callback(message.type === 'GET_SITE_STATUS' ? current : undefined);
            },
        },
    };
    const context = vm.createContext({ URL, document, chrome, navigator: { locks: store.locks }, setTimeout() {} });
    policy.runInContext(context);
    popup.runInContext(context);
    const rows = () => element('sitePrefsList').children;
    const row = hostname => rows().find(item => item.dataset.siteHost === hostname);
    const action = (hostname, name) => row(hostname).children[1].children.find(button => button.dataset.siteAction === name);
    return { element, rows, row, action, document, click: id => element(id).listeners.click() };
}

module.exports = async function runSiteRegressions(it) {
    await it('划词模式保留旧开关，未设置默认自动，异常值安全关闭且不回写', () => {
        for (const [initial, expected] of [
            [{}, 'auto'], [{ selection_translate_enabled: true }, 'auto'], [{ selection_translate_enabled: false }, 'off'],
            [{ selection_translate_mode: 'click', selection_translate_enabled: false }, 'click'],
            [{ selection_translate_mode: 'invalid', selection_translate_enabled: true }, 'off'],
            [{ selection_translate_enabled: 'false' }, 'off'],
        ]) {
            const store = createStore(initial);
            const view = setup(store);
            assert.equal(view.element('selectionModeSelect').value, expected);
            assert.equal(store.writes.length, 0);
        }
    });

    await it('读取划词模式失败时禁用设置，不误报开关状态', () => {
        const store = createStore();
        store.failSelectionRead = true;
        const view = setup(store);
        assert.equal(view.element('selectionModeSelect').disabled, true);
        assert.equal(view.element('selectionModeSelect').value, '');
        assert.match(view.element('selectionModeHint').textContent, /读取失败/);
        assert.equal(store.writes.length, 0);
    });

    await it('划词三档同步保存旧开关，失败回退后可重试，不影响翻译结果', () => {
        const store = createStore();
        const view = setup(store);
        const select = view.element('selectionModeSelect');
        const hint = view.element('selectionModeHint');
        const change = value => {
            select.value = value;
            select.listeners.change();
            assert.equal(select.disabled, false);
        };
        view.element('status').textContent = '翻译完成';
        change('click');
        assert.match(hint.textContent, /「译」.*才发送/);
        store.failWrite = true;
        change('auto');
        assert.equal(select.value, 'click');
        assert.match(hint.textContent, /保存失败/);
        assert.equal(store.writes.length, 1);
        store.failWrite = false;
        change('off');
        assert.match(hint.textContent, /右键/);
        change('auto');
        assert.equal(view.element('status').textContent, '翻译完成');
        assert.deepEqual(store.writes, ['click', 'off', 'auto'].map(mode => ({
            selection_translate_mode: mode, selection_translate_enabled: mode === 'auto',
        })));
    });

    await it('空列表提示和当前网站状态分别初始化', async () => {
        const store = createStore();
        const view = setup(store);
        await tick();
        assert.equal(view.element('sitePrefsEmpty').textContent, '暂无网站偏好');
        assert.equal(view.element('sitePreferenceStatus').textContent, '跟随全局');
        assert.equal(view.element('sitePrefAutoBtn').disabled, false);
        assert.equal(view.element('sitePrefClearBtn').disabled, true);
        assert.equal(store.writes.length, 0);
    });

    await it('无当前网页也能查看排序后的偏好，保留长域名和旧名单来源', async () => {
        const longHost = `${'a'.repeat(63)}.${'b'.repeat(63)}.test`;
        const view = setup(createStore({
            site_preferences: { 'z.test': 'never', [longHost]: 'auto', 'both.test': 'auto' },
            whitelist_domains: ['white.test', 'both.test', 'overlap.test'],
            excluded_domains: ['excluded.test', 'both.test', 'overlap.test', 'overlap.test'],
        }), null);
        await tick();
        assert.deepEqual(view.rows().map(row => row.dataset.siteHost), [longHost, 'both.test', 'excluded.test', 'overlap.test', 'white.test', 'z.test']);
        assert.equal(view.row(longHost).children[0].children[0].title, longHost);
        assert.equal(view.row('white.test').children[0].children[1].textContent, '旧白名单');
        assert.equal(view.row('excluded.test').children[0].children[1].textContent, '旧排除');
        assert.equal(view.row('overlap.test').children[0].children[1].textContent, '旧名单 · 随模式');
        assert.equal(view.row('both.test').children[0].children[1].textContent, '自动翻译');
        assert.equal(view.element('sitePrefsEmpty').hidden, true);
    });

    await it('当前网站和列表双向同步，清除当前行后焦点回到列表入口', async () => {
        const store = createStore();
        const view = setup(store);
        await tick();
        await view.click('sitePrefAutoBtn');
        assert.equal(view.action('current.test', 'auto').attributes['aria-pressed'], 'true');
        const never = view.action('current.test', 'never');
        view.element('status').textContent = '翻译中，请稍候…';
        never.focus();
        await never.listeners.click();
        assert.equal(view.element('sitePreferenceStatus').textContent, '从不自动翻译');
        assert.equal(view.element('sitePrefNeverBtn').attributes['aria-pressed'], 'true');
        assert.equal(view.document.activeElement, view.action('current.test', 'never'));
        assert.equal(view.element('retryBtn').hidden, true);
        assert.equal(view.element('status').textContent, '准备就绪');
        view.element('status').textContent = '手动翻译完成';
        store.update({ site_preferences: { 'current.test': 'never', 'other.test': 'auto' } });
        assert.equal(view.element('status').textContent, '手动翻译完成');
        store.update({ site_preferences: { 'current.test': 'never' } });
        await tick();
        const clear = view.action('current.test', 'clear');
        clear.focus();
        await clear.listeners.click();
        assert.equal(view.element('sitePreferenceStatus').textContent, '跟随全局');
        assert.equal(view.document.activeElement, view.element('sitePrefsSummary'));
        assert.equal(view.rows().length, 0);
    });

    await it('域名末尾点不绕过从不偏好，冲突时须在列表明确处理对应域名', async () => {
        for (const [hostname, alias] of [['current.test.', 'current.test'], ['current.test', 'current.test.']]) {
            const store = createStore({ site_preferences: { [hostname]: 'auto', 'other.test': 'never' } });
            const view = setup(store, { hostname, sensitive: false });
            await tick();
            view.element('status').textContent = '翻译中';
            store.update({ site_preferences: { ...store.data.site_preferences, [alias]: 'never' } });
            await tick();
            assert.equal(view.element('status').textContent, '准备就绪');
            assert.equal(view.element('sitePreferenceStatus').textContent, '从不自动翻译');
            assert.equal(view.row(hostname).children[0].children[1].textContent, '自动 · 已停用');
            for (const id of ['sitePrefAutoBtn', 'sitePrefClearBtn']) {
                await view.click(id);
                assert.match(view.element('sitePrefsNotice').textContent, /列表/);
                assert.equal(store.writes.length, 0);
            }
            await view.action(hostname, 'clear').listeners.click();
            assert.deepEqual(store.data.site_preferences, { [alias]: 'never', 'other.test': 'never' });
            assert.match(view.element('sitePrefsNotice').textContent, /从不/);
            await view.action(alias, 'clear').listeners.click();
            await view.click('sitePrefAutoBtn');
            assert.deepEqual(store.data.site_preferences, { [hostname]: 'auto', 'other.test': 'never' });
        }
    });

    await it('设为从不后忽略旧状态与启动回包，仍可重新手动翻译', async () => {
        const store = createStore();
        store.delayed = new Map([['GET_TRANSLATION_STATUS'], ['START_TRANSLATE']]);
        const view = setup(store);
        await tick();
        await view.click('sitePrefNeverBtn');
        store.delayed.get('GET_TRANSLATION_STATUS')({ outcome: { message: '旧失败', failed: 1 } });
        assert.equal(view.element('status').textContent, '准备就绪');
        assert.equal(view.element('retryBtn').hidden, true);
        await view.click('sitePrefClearBtn');
        await view.click('translateBtn');
        await view.click('sitePrefNeverBtn');
        store.delayed.get('START_TRANSLATE')({ status: 'started' });
        assert.equal(view.element('status').textContent, '准备就绪');
        store.delayed.clear();
        await view.click('translateBtn');
        assert.match(view.element('status').textContent, /翻译中/);
    });

    await it('站点识别中从其他窗口禁用，迟到的完成通知按页面现状显示', async () => {
        const store = createStore();
        store.delayed = new Map([['GET_SITE_STATUS']]);
        store.pageStatus = { outcome: { message: '旧失败', failed: 1 } };
        const view = setup(store);
        view.element('status').textContent = '准备就绪';
        view.element('retryBtn').hidden = true;
        store.update({ site_preferences: { 'current.test': 'never' } });
        store.pageStatus = { outcome: null };
        store.delayed.get('GET_SITE_STATUS')({ hostname: 'current.test', sensitive: false });
        await tick();
        assert.equal(view.element('sitePreferenceStatus').textContent, '从不自动翻译');
        const done = { type: 'TRANSLATION_DONE', failed: 1, message: '旧失败' };
        store.notify(done, { tab: { id: 1 } });
        assert.equal(view.element('status').textContent, '准备就绪');
        assert.equal(view.element('retryBtn').hidden, true);
        store.pageStatus = { outcome: { message: '手动完成', failed: 0 } };
        store.notify(done, { tab: { id: 1 } });
        assert.equal(view.element('status').textContent, '手动完成');
    });

    await it('清除时一次性移除三个来源中相同域名，保留其他站点偏好', async () => {
        const store = createStore({ site_preferences: { 'current.test': 'never', 'untouched.test': 'auto' },
            whitelist_domains: ['current.test', 'white.test', 'current.test'], excluded_domains: ['excluded.test', 'current.test'] });
        const view = setup(store);
        await tick();
        await view.click('sitePrefClearBtn');
        assert.deepEqual(store.writes, [{ site_preferences: { 'untouched.test': 'auto' },
            whitelist_domains: ['white.test'], excluded_domains: ['excluded.test'] }]);
        assert.equal(view.row('current.test'), undefined);
    });

    await it('已有敏感站自动偏好显示停用，列表和当前按钮均不能写入敏感站自动', async () => {
        const store = createStore({ site_preferences: { 'mail.test': 'auto', 'current.test': 'never' } });
        const view = setup(store, { hostname: 'current.test', sensitive: true });
        await tick();
        assert.equal(view.row('mail.test').children[0].children[1].textContent, '自动 · 已停用');
        assert.equal(view.action('mail.test', 'auto').disabled, true);
        assert.equal(view.element('sitePrefAutoBtn').disabled, true);
        await view.action('mail.test', 'auto').listeners.click();
        await view.click('sitePrefAutoBtn');
        assert.equal(store.writes.length, 0);
        await view.action('mail.test', 'never').listeners.click();
        assert.equal(store.data.site_preferences['mail.test'], 'never');
    });

    await it('同时操作多个弹窗时等待共享锁后重读，任何一个域名都不会丢失', async () => {
        const store = createStore();
        const first = setup(store, { hostname: 'first.test', sensitive: false });
        const second = setup(store, { hostname: 'second.test', sensitive: false });
        await tick();
        let resumeRead;
        store.pauseRead = resume => { resumeRead = resume; };
        const one = first.click('sitePrefAutoBtn');
        const two = second.click('sitePrefNeverBtn');
        await tick();
        assert.equal(store.writes.length, 0);
        resumeRead();
        await Promise.all([one, two]);
        assert.deepEqual(store.data.site_preferences, { 'first.test': 'auto', 'second.test': 'never' });
        assert.equal(first.rows().length, 2);
        assert.equal(second.rows().length, 2);
    });

    await it('读取失败或任一站点数据损坏时拒绝覆盖，恢复后允许保存', async () => {
        const store = createStore({ site_preferences: { 'current.test': 'never' } });
        const view = setup(store);
        await tick();
        store.failRead = true;
        await view.click('sitePrefAutoBtn');
        assert.match(view.element('sitePrefsNotice').textContent, /^网站偏好保存失败/);
        assert.equal(view.element('sitePrefAutoBtn').disabled, true);
        store.failRead = false;
        for (const damaged of [{ site_preferences: null }, { site_preferences: { 'current.test': ['never'] } },
            { site_preferences: {}, whitelist_domains: { 'current.test': true } }, { whitelist_domains: [], excluded_domains: [true] }]) {
            store.update(damaged);
            await view.click('sitePrefAutoBtn');
            assert.equal(store.writes.length, 0);
        }
        store.update({ site_preferences: { 'current.test': 'never' }, excluded_domains: [] });
        await tick();
        await view.click('sitePrefAutoBtn');
        assert.deepEqual(store.data.site_preferences, { 'current.test': 'auto' });
    });

    await it('写入失败保留旧状态，清除重试成功，迟到读取不会复活旧状态', async () => {
        const store = createStore({ site_preferences: { 'current.test': 'never' } });
        const view = setup(store);
        await tick();
        store.failWrite = true;
        await view.click('sitePrefClearBtn');
        assert.equal(view.element('sitePreferenceStatus').textContent, '从不自动翻译');
        assert.equal(view.element('sitePrefsNotice').textContent, '网站偏好保存失败，请重试');
        store.failWrite = false;
        let resumeRead;
        store.pauseRead = resume => { resumeRead = resume; };
        store.update({ site_preferences: { 'current.test': 'auto' } });
        await view.click('sitePrefClearBtn');
        resumeRead();
        await tick();
        assert.equal(view.element('sitePreferenceStatus').textContent, '跟随全局');
        assert.equal(view.rows().length, 0);
    });
};
