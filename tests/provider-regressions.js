// 真后台源码，网络响应和时间由测试控制。
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

const source = fs.readFileSync(path.join(__dirname, '../background.js'), 'utf8');
const GOOGLE = 'translate.googleapis.com';
const MYMEMORY = 'api.mymemory.translated.net';
const flush = () => new Promise(resolve => setImmediate(resolve));

function makeClock() {
    let now = 0;
    let nextId = 0;
    const timers = new Map();
    const nextTime = () => Math.min(...Array.from(timers.values(), timer => timer.at));
    function schedule(callback, delay = 0) {
        const id = ++nextId;
        timers.set(id, { at: now + delay, callback });
        return id;
    }
    async function advance(ms) {
        const deadline = now + ms;
        for (let next = nextTime(); next <= deadline; next = nextTime()) {
            now = next;
            for (const [id, timer] of timers) {
                if (timer.at !== next) continue;
                timers.delete(id);
                timer.callback();
            }
            await flush();
        }
        now = deadline;
    }
    async function finish(task) {
        let settled = false;
        const markSettled = () => { settled = true; };
        task.then(markSettled, markSettled);
        await flush();
        for (let steps = 0; !settled; steps++) {
            assert.ok(timers.size && steps < 1000, '请求应在有限时间内结束');
            await advance(nextTime() - now);
        }
        return task;
    }
    return { now: () => now, schedule, cancel: id => timers.delete(id), advance, finish };
}

function createWorker(respond, engine = 'google_free') {
    const clock = makeClock();
    const calls = [];
    const noop = () => {};
    const event = { addListener: noop };
    let onMessage;
    let active = 0;
    let peak = 0;
    function latency(signal, ms = 5) {
        return new Promise((resolve, reject) => {
            const timer = clock.schedule(() => {
                signal.removeEventListener('abort', cancel);
                resolve();
            }, ms);
            function cancel() {
                clock.cancel(timer);
                reject(new DOMException('Aborted', 'AbortError'));
            }
            if (signal.aborted) cancel();
            else signal.addEventListener('abort', cancel, { once: true });
        });
    }
    const context = vm.createContext({
        module: { exports: {} }, AbortController, DOMException, TextEncoder, URL, URLSearchParams,
        Date: class extends Date { static now() { return clock.now(); } },
        console: { log: noop, warn: noop, error: noop },
        setTimeout: clock.schedule, clearTimeout: clock.cancel,
        setInterval: () => 1, clearInterval: noop,
        chrome: {
            runtime: { id: 'test', onMessage: { addListener: fn => { onMessage = fn; } }, onInstalled: event },
            storage: { local: { get: async () => ({
                target_lang: 'fr', translate_engine: engine, api_keys: { [engine]: 'fixture' }
            }) }, onChanged: event },
            alarms: { create: noop, onAlarm: event }, commands: { onCommand: event }, contextMenus: { onClicked: event },
        },
        async fetch(input, { signal }) {
            const url = new URL(input);
            const call = { host: url.hostname, text: url.searchParams.get('q'), at: clock.now() };
            calls.push(call);
            const { status = 200, data, retryAfter = null, ms } = respond(call, url.pathname);
            peak = Math.max(peak, ++active);
            const read = async () => {
                try { await latency(signal, ms); } finally { active--; }
                return data;
            };
            if (status === 200) return { ok: true, status, json: read };
            await read();
            return { ok: false, status, headers: { get: name => name.toLowerCase() === 'retry-after' ? retryAfter : null } };
        },
    });
    vm.runInContext(source, context);
    const translateBulk = vm.runInContext('translateBulk', context);
    const { buildNumberedPrompt, parseLLMReply } = context.module.exports;
    return {
        clock, calls, peak: () => peak, buildNumberedPrompt, parseLLMReply, engines: context.module.exports.ENGINE_REGISTRY,
        batch: (texts, id = 1) => new Promise(resolve => {
            onMessage({ type: 'TRANSLATE_TEXT_BATCH', texts }, { id: 'test', tab: { id } }, resolve);
        }),
        bulk: (texts, signal) => translateBulk(texts, 'fr', signal),
    };
}

function google(text) {
    return { data: [[[text.split('\n').map(line => `traduit ${line}`).join('\n')]]] };
}

function myMemory(text) {
    return { data: { responseStatus: 200, responseData: { translatedText: `secours ${text}` } } };
}

module.exports = async function runProviderRegressions(it) {
    const batches = Array.from({ length: 3 }, (_, batch) => Array.from({ length: 200 }, (_, index) =>
        `Entry ${batch}-${index} has a short sample phrase`));

    for (const failBulk of [false, true]) {
        await it(failBulk ? '三批并行翻译的逐条回退和备用网络请求仍共享八个名额' :
            '三批各200条翻译共享最多八个网络名额', async () => {
            const worker = createWorker(({ host, text }) => {
                if (host === MYMEMORY) return myMemory(text);
                assert.equal(host, GOOGLE);
                if (failBulk && (text.includes('\n') || text.startsWith('Entry 1-'))) return { status: 503 };
                return google(text);
            });
            const results = await worker.clock.finish(Promise.all(batches.map((texts, index) => worker.batch(texts, index + 1))));
            assert.ok(worker.peak() > 1 && worker.peak() <= 8, `实际并发 ${worker.peak()}`);
            for (const [index, { results: translations, cacheableResults, sources }] of results.entries()) {
                const fallback = failBulk && index === 1;
                assert.equal(Object.keys(translations).length, 200);
                assert.equal(Object.keys(cacheableResults).length, fallback ? 0 : 200);
                for (const text of batches[index]) {
                    assert.equal(translations[text], `${fallback ? 'secours' : 'traduit'} ${text}`);
                    assert.equal(sources[text], fallback ? 'mymemory' : 'google_free');
                }
            }
        });
    }

    await it('Google 返回429先按 Retry-After 冷却，随后整组重试并从首选引擎恢复', async () => {
        let limited = false;
        const worker = createWorker(({ text }) => {
            if (limited) return google(text);
            limited = true;
            return { status: 429, retryAfter: '5' };
        });
        const texts = ['First entry', 'Second entry', 'Third entry'];
        const otherTexts = ['Another tab', 'Another paragraph'];
        const first = worker.batch(texts);
        await flush();
        await worker.clock.advance(5);
        const second = worker.batch(otherTexts, 2);
        await flush();
        await worker.clock.advance(4999);
        assert.equal(worker.calls.length, 1, '其他标签页须等待同一服务结束冷却');
        const [result, otherResult] = await worker.clock.finish(Promise.all([first, second]));
        assert.ok(worker.calls.every(call => call.host === GOOGLE));
        const [original, ...recovered] = worker.calls;
        assert.equal(original.text, texts.join('\n'));
        assert.deepEqual(recovered.map(call => call.text).sort(), [texts.join('\n'), otherTexts.join('\n')].sort());
        assert.ok(recovered.every(call => call.at >= original.at + 5000));
        assert.equal(result.fallbackUsed, false);
        assert.equal(result.cacheableResults['Third entry'], 'traduit Third entry');
        assert.equal(otherResult.cacheableResults['Another tab'], 'traduit Another tab');
    });

    await it('Google 持续429只做有限的整组请求，备用并发有界且不产生可缓存译文', async () => {
        const texts = batches[0].slice(0, 24);
        const worker = createWorker(({ host, text }) => host === GOOGLE ? { status: 429 } : myMemory(text));
        const result = await worker.clock.finish(worker.batch(texts));
        const primary = worker.calls.filter(call => call.host === GOOGLE);
        const backup = worker.calls.filter(call => call.host === MYMEMORY);
        assert.ok(primary.length >= 2 && primary.length <= 4, `整组请求次数 ${primary.length}`);
        assert.ok(primary.every(call => call.text === texts.join('\n')));
        assert.equal(backup.length, texts.length);
        assert.ok(worker.peak() <= 8, `实际并发 ${worker.peak()}`);
        assert.equal(result.fallbackUsed, true);
        assert.equal(Object.keys(result.cacheableResults).length, 0);
        for (const text of texts) {
            assert.equal(result.results[text], `secours ${text}`);
            assert.equal(result.sources[text], 'mymemory');
        }
    });

    await it('回退时同组慢请求超时不丢弃已完成条目，超时优先提示且不缓存备用结果', async () => {
        const worker = createWorker(({ host, text }) => host === GOOGLE
            ? { status: 429, retryAfter: '20' }
            : { ...myMemory(text), ms: text === 'Slow' ? 20000 : 5 });
        const result = await worker.clock.finish(worker.batch(['Fast', 'Slow']));
        assert.equal(result.success, true);
        assert.deepEqual({ ...result.results }, { Fast: 'secours Fast' });
        assert.deepEqual({ ...result.sources }, { Fast: 'mymemory' });
        assert.equal(result.failureCode, 'timeout');
        assert.deepEqual({ ...result.cacheableResults }, {});
    });

    await it('在途额度响应不缩短服务器要求的冷却时间，到期后允许恢复', async () => {
        const worker = createWorker(({ host, text }) => {
            if (host === GOOGLE) return { status: 429, retryAfter: '300' };
            if (text === 'First') return { status: 429, retryAfter: '120' };
            if (text === 'Second') return { ms: 10, data: { responseStatus: 429, quotaFinished: true } };
            return myMemory(text);
        });
        await worker.clock.finish(worker.batch(['First', 'Second']));
        await worker.clock.advance(31000);
        const waiting = await worker.clock.finish(worker.batch(['Check']));
        assert.equal(waiting.failureCode, 'limited');
        assert.equal(worker.calls.some(entry => entry.text === 'Check'), false);
        await worker.clock.advance(90000);
        const done = await worker.clock.finish(worker.batch(['Check']));
        assert.equal(done.results.Check, 'secours Check');
    });

    await it('排队中取消的翻译在名额释放后也不发送请求或回退', async () => {
        const worker = createWorker(({ text }) => google(text));
        const blockers = Array.from({ length: 8 }, (_, index) => worker.bulk([`Blocking ${index}`, 'Other entry'],
            new AbortController().signal));
        await flush();
        assert.equal(worker.calls.length, 8);
        const controller = new AbortController();
        const cancelled = assert.rejects(worker.bulk(['Cancelled queued entry', 'Other entry'], controller.signal),
            { name: 'AbortError' });
        await flush();
        assert.equal(worker.calls.length, 8);
        controller.abort();
        await worker.clock.finish(Promise.all([...blockers, cancelled]));
        assert.equal(worker.calls.length, 8);
    });

    await it('429退避中取消后不会再请求 Google 或备用服务', async () => {
        const worker = createWorker(() => ({ status: 429 }));
        const controller = new AbortController();
        const cancelled = assert.rejects(worker.bulk(['Cancelled retry entry', 'Other entry'], controller.signal),
            { name: 'AbortError' });
        await flush();
        await worker.clock.advance(5);
        assert.equal(worker.calls.length, 1);
        controller.abort();
        await worker.clock.finish(cancelled);
        await worker.clock.advance(30000);
        assert.deepEqual(worker.calls.map(call => call.host), [GOOGLE]);
    });

    await it('Google 单条允许多个译文片段和没有原文的空占位', async () => {
        const worker = createWorker(() => ({ data: [[['Bonjour ', 'Hello '], [null], ['', null], ['monde', 'world']]] }));
        const result = await worker.clock.finish(worker.batch(['Hello world']));
        assert.equal(result.results['Hello world'], 'Bonjour monde');
        assert.equal(result.cacheableResults['Hello world'], 'Bonjour monde');
        assert.equal(result.sources['Hello world'], 'google_free');
    });

    await it('Google 单条空白和异常片段不能被拼接成可缓存译文', async () => {
        for (const segments of [[['  \t']], [[{ error: 'invalid' }]], [['Bonjour '], [null, 'world']],
            [['Bonjour', 'Hello ']], [['monde', 'world']]]) {
            const worker = createWorker(({ host }) => host === GOOGLE ? { data: [segments] } : { status: 503 });
            const result = await worker.clock.finish(worker.batch(['Hello world']));
            assert.equal(result.success, false);
            assert.deepEqual({ ...result.results }, {});
            assert.deepEqual({ ...result.cacheableResults }, {});
        }
    });

    await it('Google 响应缺失中间句时不缓存首尾两句的拼接结果', async () => {
        const text = 'First sentence. Middle sentence. Last sentence.';
        const worker = createWorker(({ host }) => host === GOOGLE
            ? { data: [[['Première.', 'First sentence. '], ['Dernière.', 'Last sentence.']]] }
            : { status: 503 });
        const result = await worker.clock.finish(worker.batch([text]));
        assert.equal(result.success, false);
        assert.deepEqual({ ...result.cacheableResults }, {});
    });

    await it('Google 合并响应行数匹配时也不能把对象当成第二条译文', async () => {
        const worker = createWorker(({ text }) => text === 'First\nSecond'
            ? { data: [[['Premier\n'], [{ error: 'invalid' }]]] } : { status: 503 });
        const result = await worker.clock.finish(worker.batch(['First', 'Second']));
        assert.equal(result.results.Second, undefined);
        assert.equal(result.cacheableResults.Second, undefined);
        assert.equal(result.sources.Second, undefined);
    });

    await it('多行文本只收到第一行时不报告成功或缓存残缺结果', async () => {
        const paragraph = 'First line\nSecond line';
        for (const [engine, data] of [
            ['google_free', [[['Première ligne\n', 'First line\n'], [null, 'Second line']]]],
            ['google_free', [[['Première ligne', 'First line']]]],
            ['google_cloud', { data: { translations: [{ translatedText: 'Première ligne' }] } }],
            ['deepl', { translations: [{ text: 'Première ligne' }] }]
        ]) {
            const worker = createWorker(({ host, text }) => {
                if (host === MYMEMORY || (host === GOOGLE && text !== paragraph)) return { status: 503 };
                if (host === GOOGLE && engine !== 'google_free') return { status: 503 };
                return { data };
            }, engine);
            const result = await worker.clock.finish(worker.batch([paragraph]));
            assert.equal(result.success, false, engine);
            assert.deepEqual({ ...result.results }, {});
            assert.deepEqual({ ...result.cacheableResults }, {});
        }
    });

    await it('编号齐全也不能把服务明确标记截断的回复当成完整译文', async () => {
        const text = 'Here is the complete sentence.';
        for (const [engine, info] of Object.entries(createWorker().engines)) {
            if (!info.isLLM) continue;
            let truncated = true;
            const worker = createWorker(({ host }, endpoint) => {
                if (host === GOOGLE || host === MYMEMORY) return { status: 503 };
                const content = truncated ? '[1] Voici la' : '[1] Voici la phrase complète.';
                return endpoint.endsWith('/messages')
                    ? { data: { stop_reason: truncated ? 'max_tokens' : 'end_turn', content: [{ type: 'text', text: content }] } }
                    : { data: { choices: [{ finish_reason: truncated ? 'length' : 'stop', message: { content } }] } };
            }, engine);
            const result = await worker.clock.finish(worker.batch([text]));
            assert.equal(result.success, false, engine);
            assert.deepEqual({ ...result.results }, {});
            assert.deepEqual({ ...result.cacheableResults }, {});
            truncated = false;
            const complete = await worker.clock.finish(worker.batch([text]));
            assert.equal(complete.cacheableResults[text], 'Voici la phrase complète.', engine);
        }
    });

    await it('单行两源均失败时保留同组已成功的多行译文', async () => {
        const paragraph = 'Alpha first line\nBeta second line';
        const worker = createWorker(({ text }) => text === paragraph ? google(text) : { status: 503 });
        const result = await worker.clock.finish(worker.batch([paragraph, 'Ordinary item']));
        assert.deepEqual({ ...result.results }, { [paragraph]: 'traduit Alpha first line\ntraduit Beta second line' });
        assert.deepEqual({ ...result.cacheableResults }, { ...result.results });
    });

    await it('编号翻译为每个非空行分配编号，恢复 CRLF、空行和首尾空白', () => {
        const { buildNumberedPrompt, parseLLMReply } = createWorker();
        const paragraph = '\tFirst line  \r\n \t\r\n  Second line\t\r\n';
        const texts = [paragraph, 'Another entry'];
        assert.equal(buildNumberedPrompt(texts), '[1] First line\n[2] Second line\n[3] Another entry');
        const parsed = parseLLMReply('[1] Première\r\n[2] Deuxième\r\n[3] Autre', texts);
        assert.deepEqual({ ...parsed }, { [paragraph]: '\tPremière  \r\n \t\r\n  Deuxième\t\r\n', 'Another entry': 'Autre' });
    });

    await it('编号翻译能按编号处理乱序和外层围栏，缺行或重复只丢弃受影响的译文', () => {
        const { parseLLMReply } = createWorker();
        const paragraph = 'First line\nSecond line';
        const texts = [paragraph, 'Another entry'];
        const good = { [paragraph]: 'Première\nDeuxième', 'Another entry': 'Autre' };
        assert.deepEqual({ ...parseLLMReply('[3] Autre\n[2] Deuxième\n[1] Première', texts) }, good);
        assert.deepEqual({ ...parseLLMReply('```text\n[1] Première\n[2] Deuxième\n[3] Autre\n```', texts) }, good);
        for (const reply of ['[1] Première\n[3] Autre', '[1] Première\n[1] Différente\n[2] Deuxième\n[3] Autre',
            '[1] Première\nDeuxième sans numéro\n[2] Deuxième\n[3] Autre']) {
            assert.deepEqual({ ...parseLLMReply(reply, texts) }, { 'Another entry': 'Autre' });
        }
    });
};
