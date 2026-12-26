let activeTabId = null;
let statusGeneration = 0;

function showTranslationOutcome(outcome) {
    const status = document.getElementById('status');
    const message = outcome.message || '翻译结束';
    const source = typeof outcome.sourceSummary === 'string' ? outcome.sourceSummary : '';
    status.textContent = source && !message.includes(source) ? `${message} · ${source}` : message;
    status.className = outcome.failed > 0 ? 'status error' : 'status success';
    document.getElementById('retryBtn').hidden = !(outcome.failed > 0);
}

function showSettingReadFailure() {
    statusGeneration++;
    const status = document.getElementById('status');
    status.textContent = '设置读取失败，请重新打开弹窗';
    status.className = 'status error';
}

function bindTranslationSetting(select, key, fallback, apply) {
    let saved = fallback;
    select.disabled = true;
    if (!chrome.runtime?.id) return showSettingReadFailure();
    chrome.storage.local.get([key], result => {
        if (chrome.runtime.lastError || !result) return showSettingReadFailure();
        const value = result[key] === undefined ? fallback : result[key];
        select.value = typeof value === 'string' ? value : '';
        if (!select.value) {
            const option = document.createElement('option');
            option.value = '';
            option.textContent = '请重新选择';
            option.disabled = true;
            option.hidden = true;
            select.appendChild(option);
            select.value = '';
            statusGeneration++;
            const status = document.getElementById('status');
            status.textContent = '设置无效，请重新选择目标语言或翻译引擎';
            status.className = 'status error';
        }
        saved = select.value;
        select.disabled = false;
        if (saved) apply?.(saved);
    });
    select.addEventListener('change', () => {
        if (!chrome.runtime?.id || select.disabled) return;
        const generation = ++statusGeneration;
        const value = select.value;
        select.value = saved;
        select.disabled = true;
        chrome.storage.local.set({ [key]: value }, () => {
            const failed = !!chrome.runtime.lastError;
            select.disabled = false;
            if (!failed) {
                saved = select.value = value;
                apply?.(value);
            }
            if (generation !== statusGeneration) return;
            const status = document.getElementById('status');
            status.textContent = failed ? '设置保存失败，请重试' : '设置已切换，请点击翻译';
            status.className = failed ? 'status error' : 'status';
            if (!failed) document.getElementById('retryBtn').hidden = true;
        });
    });
}

function sendMessageToTab(message) {
    if (message.type === 'START_TRANSLATE' && (targetLangSelect.disabled || engineSelect.disabled)) return;
    const generation = ++statusGeneration;
    const statusDiv = document.getElementById('status');
    if (message.type === 'START_TRANSLATE' && (!targetLangSelect.value || !engineSelect.value)) {
        statusDiv.textContent = '请先选择有效的目标语言和翻译引擎';
        statusDiv.className = 'status error';
        return;
    }
    chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
        if (generation !== statusGeneration) return;
        // 检查是否有有效的标签页
        if (tabs.length === 0) {
            statusDiv.textContent = "无法获取当前标签页";
            statusDiv.className = 'status error';
            return;
        }

        const tab = tabs[0];

        // 检查 Tab ID 是否有效
        if (!tab.id || tab.id === chrome.tabs.TAB_ID_NONE) {
            statusDiv.textContent = "当前页面不支持";
            statusDiv.className = 'status error';
            return;
        }

        // 检查是否为特殊页面（chrome://、edge:// 等）
        if (tab.url && (tab.url.startsWith('chrome://') ||
            tab.url.startsWith('chrome-extension://') ||
            tab.url.startsWith('edge://') ||
            tab.url.startsWith('about:'))) {
            statusDiv.textContent = "系统页面不支持翻译";
            statusDiv.className = 'status error';
            return;
        }

        chrome.tabs.sendMessage(tab.id, message, () => {
            const failed = !!chrome.runtime.lastError;
            if (generation !== statusGeneration) return;
            if (failed) {
                statusDiv.textContent = "当前页面不支持";
                statusDiv.className = 'status error';
            } else {
                if (message.type === 'START_TRANSLATE') {
                    statusDiv.textContent = "翻译中，请稍候...";
                    statusDiv.className = 'status success';
                } else if (message.type === 'RESTORE_ORIGINAL') {
                    statusDiv.textContent = "已还原原文";
                    statusDiv.className = 'status';
                    document.getElementById('retryBtn').hidden = true;
                }
            }
        });
    });
}

// 翻译/还原按钮
document.getElementById('translateBtn').addEventListener('click', () => {
    sendMessageToTab({ type: 'START_TRANSLATE' });
});

document.getElementById('restoreBtn').addEventListener('click', () => {
    sendMessageToTab({ type: 'RESTORE_ORIGINAL' });
});

document.getElementById('retryBtn').addEventListener('click', () => {
    sendMessageToTab({ type: 'START_TRANSLATE' });
});
document.getElementById('retranslateBtn').addEventListener('click', () => {
    sendMessageToTab({ type: 'START_TRANSLATE', force: true });
});

// ========== 目标语言选择 ==========
const targetLangSelect = document.getElementById('targetLangSelect');

bindTranslationSetting(targetLangSelect, 'target_lang', 'zh-CN');

// ========== 翻译模式 + 网站偏好 ==========
const translateModeSelect = document.getElementById('translateModeSelect');
const sitePrefStatus = document.getElementById('sitePreferenceStatus');
const sitePrefAutoBtn = document.getElementById('sitePrefAutoBtn');
const sitePrefNeverBtn = document.getElementById('sitePrefNeverBtn');
const sitePrefClearBtn = document.getElementById('sitePrefClearBtn');
const sitePrefsDetails = document.getElementById('sitePrefsDetails');
const sitePrefsList = document.getElementById('sitePrefsList');
const sitePrefsEmpty = document.getElementById('sitePrefsEmpty');
const sitePrefsNotice = document.getElementById('sitePrefsNotice');
const bilingualToggle = document.getElementById('bilingualToggle');
const SITE_PREFERENCE_KEYS = ['site_preferences', 'whitelist_domains', 'excluded_domains'];
let currentHostname = '';
let siteIsSensitive = false;
let sitePreferences = null;
let sitePreferencesRead = 0;

function isSiteHostname(hostname) {
    if (typeof hostname !== 'string' || !hostname) return false;
    try {
        return new URL(`https://${hostname}`).hostname === hostname;
    } catch {
        return false;
    }
}

function readSiteSettings() {
    return new Promise((resolve, reject) => {
        chrome.storage.local.get(SITE_PREFERENCE_KEYS, (result) => {
            if (chrome.runtime.lastError || !result) return reject();
            const { site_preferences: prefs = {}, whitelist_domains: whitelist = [], excluded_domains: excluded = [] } = result;
            if (!prefs || typeof prefs !== 'object' || Array.isArray(prefs) ||
                Object.values(prefs).some(pref => pref !== 'auto' && pref !== 'never') ||
                [whitelist, excluded].some(list => !Array.isArray(list) || list.some(host => typeof host !== 'string'))) {
                return reject();
            }
            resolve({ prefs, whitelist, excluded });
        });
    });
}

function sitePreferenceLabel(pref) {
    switch (pref) {
        case 'auto': return '自动翻译';
        case 'never': return '从不自动翻译';
        case 'whitelist': return '旧白名单';
        case 'excluded': return '旧排除';
        case 'legacy': return '旧名单 · 随模式';
        default: return '跟随全局';
    }
}

function setSiteButtonActive(button, active) {
    button.classList.toggle('active', active);
    button.setAttribute('aria-pressed', String(active));
}

function updateSitePrefUI() {
    const pref = currentHostname && sitePreferenceForHost(sitePreferences, currentHostname);
    const canEdit = Boolean(currentHostname && sitePreferences);
    sitePrefStatus.textContent = siteIsSensitive ? '敏感站点 · 不自动翻译' :
        !currentHostname ? '当前页面不可设置' : !sitePreferences ? '偏好未加载' : sitePreferenceLabel(pref);
    sitePrefStatus.className = 'site-pref-status' + (siteIsSensitive || pref === 'never' ? ' never' : pref === 'auto' ? ' auto' : '');
    sitePrefAutoBtn.disabled = !canEdit || siteIsSensitive;
    sitePrefNeverBtn.disabled = !canEdit;
    sitePrefClearBtn.disabled = !canEdit || !pref;
    sitePrefAutoBtn.title = siteIsSensitive ? '敏感站点为保护隐私不支持自动翻译，仍可手动翻译' : '始终自动翻译此网站';
    setSiteButtonActive(sitePrefAutoBtn, pref === 'auto' && !siteIsSensitive);
    setSiteButtonActive(sitePrefNeverBtn, pref === 'never');
}

function renderSitePrefsList() {
    const focus = document.activeElement?.dataset;
    const scrollTop = sitePrefsList.scrollTop;
    let nextFocus;
    sitePrefsList.textContent = '';
    sitePrefsEmpty.hidden = Boolean(sitePreferences?.size);
    sitePrefsEmpty.textContent = sitePreferences ? '暂无网站偏好' : '读取失败，请重新展开重试';
    if (!sitePreferences?.size && !focus?.siteAction) return;

    const rows = [...(sitePreferences || [])].sort(([left], [right]) => left.localeCompare(right));
    for (const [hostname, pref] of rows) {
        const sensitive = isSensitiveHost(hostname, 'https:');
        const blocked = sensitive || (pref === 'auto' && sitePreferenceForHost(sitePreferences, hostname) === 'never');
        const row = document.createElement('li');
        row.className = 'site-prefs-item';
        row.dataset.siteHost = hostname;
        const info = document.createElement('div');
        info.className = 'site-pref-info';
        const name = document.createElement('span');
        name.className = 'site-prefs-domain';
        name.textContent = name.title = hostname;
        const status = document.createElement('span');
        status.className = 'site-pref-status' + (pref === 'auto' && !blocked ? ' auto' : pref === 'never' ? ' never' : '');
        status.textContent = pref === 'auto' && blocked ? '自动 · 已停用' : sitePreferenceLabel(pref);
        if (pref === 'whitelist') status.title = '仅白名单模式生效';
        if (pref === 'excluded') status.title = '仅全站自动模式生效';
        info.append(name, status);
        const actions = document.createElement('div');
        actions.className = 'site-pref-actions';
        for (const [action, label] of [['auto', '自动'], ['never', '从不'], ['clear', '清除']]) {
            const button = document.createElement('button');
            button.type = 'button';
            button.className = 'site-pref-btn';
            button.textContent = label;
            button.setAttribute('aria-label', `${label} ${hostname}`);
            button.dataset.siteHost = hostname;
            button.dataset.siteAction = action;
            button.disabled = action === 'auto' && sensitive;
            if (button.disabled) button.title = '敏感站点不支持自动翻译';
            if (action !== 'clear') setSiteButtonActive(button, action === pref && !(action === 'auto' && blocked));
            button.addEventListener('click', () => saveSitePreference(hostname, action === 'clear' ? null : action, true));
            if (focus?.siteHost === hostname && focus.siteAction === action && !button.disabled) nextFocus = button;
            actions.append(button);
        }
        row.append(info, actions);
        sitePrefsList.append(row);
    }
    if (focus?.siteAction) (nextFocus || sitePrefsDetails.querySelector('summary')).focus({ preventScroll: true });
    sitePrefsList.scrollTop = scrollTop;
}

async function refreshSitePreferences() {
    if (!chrome.runtime?.id) return;
    const read = ++sitePreferencesRead;
    try {
        const { prefs, whitelist, excluded } = await readSiteSettings();
        if (read !== sitePreferencesRead) return;
        const entries = new Map();
        for (const host of whitelist) if (isSiteHostname(host)) entries.set(host, 'whitelist');
        for (const host of new Set(excluded)) {
            if (isSiteHostname(host)) entries.set(host, entries.has(host) ? 'legacy' : 'excluded');
        }
        for (const [host, pref] of Object.entries(prefs)) if (isSiteHostname(host)) entries.set(host, pref);
        sitePreferences = entries;
    } catch {
        if (read !== sitePreferencesRead) return;
        sitePreferences = null;
    }
    updateSitePrefUI();
    renderSitePrefsList();
}

async function saveSitePreference(hostname, pref, fromList = false) {
    if (!chrome.runtime?.id || !isSiteHostname(hostname) || ![null, 'auto', 'never'].includes(pref)) return;
    if (pref === 'auto' && (isSensitiveHost(hostname, 'https:') || (hostname === currentHostname && siteIsSensitive))) return;
    let aliasBlocked = false;
    try {
        // 与其他弹窗及后台迁移串行；每次在锁内重新读取，保留并发改动。
        await navigator.locks.request('yx-site-preferences', async () => {
            const { prefs, whitelist, excluded } = await readSiteSettings();
            const next = { ...prefs, [hostname]: pref };
            if (pref === null) delete next[hostname];
            aliasBlocked = pref !== 'never' && sitePreferenceForHost(next, hostname) === 'never';
            if (aliasBlocked && !(fromList && pref === null)) return;
            const changes = { site_preferences: next };
            if (whitelist.includes(hostname)) changes.whitelist_domains = whitelist.filter(host => host !== hostname);
            if (excluded.includes(hostname)) changes.excluded_domains = excluded.filter(host => host !== hostname);
            await new Promise((resolve, reject) => {
                chrome.storage.local.set(changes, () => chrome.runtime.lastError ? reject() : resolve());
            });
        });
        sitePrefsNotice.textContent = aliasBlocked ? '同一域名的另一种写法已设为「从不」，请在网站偏好列表中处理' :
            pref === 'never' ? '已关闭该网站的自动翻译和自动划词' :
            pref === 'auto' ? '已开启该网站的自动翻译' : '已清除网站偏好，跟随全局设置';
        sitePrefsNotice.classList.toggle('error', aliasBlocked);
    } catch {
        sitePrefsNotice.textContent = '网站偏好保存失败，请重试';
        sitePrefsNotice.classList.toggle('error', true);
    }
    await refreshSitePreferences();
}

chrome.storage.onChanged?.addListener((changes, area) => {
    if (area !== 'local' || !SITE_PREFERENCE_KEYS.some(key => Object.hasOwn(changes, key))) return;
    const change = changes.site_preferences;
    if (currentHostname && sitePreferenceForHost(change?.newValue, currentHostname) === 'never' &&
        sitePreferenceForHost(change.oldValue, currentHostname) !== 'never') {
        const status = document.getElementById('status');
        statusGeneration++;
        status.textContent = '准备就绪';
        status.className = 'status';
        document.getElementById('retryBtn').hidden = true;
    }
    refreshSitePreferences();
});
sitePrefsDetails.addEventListener('toggle', () => {
    if (sitePrefsDetails.open && !sitePreferences) refreshSitePreferences();
});
refreshSitePreferences();

// 完成通知可能因断线而迟到，只显示当前页面仍保留的结果。
let statusRead = 0;
function refreshTranslationStatus() {
    if (!chrome.runtime?.id || !activeTabId) return;
    const read = ++statusRead;
    const generation = statusGeneration;
    chrome.tabs.sendMessage(activeTabId, { type: 'GET_TRANSLATION_STATUS' }, resp => {
        if (chrome.runtime.lastError || !resp || read !== statusRead || generation !== statusGeneration) return;
        if (resp.running) document.getElementById('status').textContent = '翻译中，请稍候…';
        else if (resp.outcome) showTranslationOutcome(resp.outcome);
    });
}

// 标签页可能不提供网址，先确认站点再读取翻译状态。
chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
    if (!chrome.runtime?.id || !tabs[0]?.id) return;
    activeTabId = tabs[0].id;
    chrome.tabs.sendMessage(activeTabId, { type: 'GET_SITE_STATUS' }, resp => {
        if (chrome.runtime.lastError || !resp) return;
        if (isSiteHostname(resp.hostname)) currentHostname = resp.hostname;
        else if (typeof resp.hostname !== 'string' && tabs[0].url) {
            try {
                const url = new URL(tabs[0].url);
                if (url.protocol === 'http:' || url.protocol === 'https:') currentHostname = url.hostname;
            } catch {
                // 特殊页面没有网站域名。
            }
        }
        siteIsSensitive = resp.sensitive === true || isSensitiveHost(currentHostname, 'https:');
        updateSitePrefUI();
        if (statusGeneration === 0) refreshTranslationStatus();
    });
});

let savedMode = 'manual';
translateModeSelect.disabled = bilingualToggle.disabled = true;
chrome.storage.local.get(['translate_mode', 'auto_translate_enabled', 'bilingual_mode'], result => {
    if (chrome.runtime.lastError || !result) return showSettingReadFailure();
    translateModeSelect.value = ['auto_all', 'whitelist', 'manual'].includes(result.translate_mode)
        ? result.translate_mode : (result.translate_mode === undefined && result.auto_translate_enabled === true ? 'auto_all' : 'manual');
    savedMode = translateModeSelect.value;
    translateModeSelect.disabled = bilingualToggle.disabled = false;
    updateWhitelistHint();
    bilingualToggle.checked = result.bilingual_mode === true;
});

// 说明白名单与下方「自动」的关系。
function updateWhitelistHint() {
    const hint = document.getElementById('whitelistHint');
    const mode = translateModeSelect.value;
    hint.textContent = mode === 'manual' ? '标为「自动」的网站仍会自动翻译。' :
        mode === 'whitelist' ? '在下方「当前网站」点「自动」，即可把网站加入自动翻译名单' : '';
    hint.hidden = !hint.textContent;
}

// 翻译模式切换
translateModeSelect.addEventListener('change', () => {
    if (!chrome.runtime?.id || translateModeSelect.disabled) return;
    const mode = translateModeSelect.value;
    translateModeSelect.disabled = true;
    chrome.storage.local.set({ translate_mode: mode }, () => {
        const status = document.getElementById('status');
        const failed = !!chrome.runtime.lastError;
        if (!failed) savedMode = mode;
        translateModeSelect.value = savedMode;
        translateModeSelect.disabled = false;
        updateWhitelistHint();
        status.textContent = failed ? '翻译模式保存失败，请重试' : '翻译模式已保存';
        status.className = failed ? 'status error' : 'status';
    });
});

// 网站偏好按钮
sitePrefAutoBtn.addEventListener('click', () => saveSitePreference(currentHostname, 'auto'));
sitePrefNeverBtn.addEventListener('click', () => saveSitePreference(currentHostname, 'never'));
sitePrefClearBtn.addEventListener('click', () => saveSitePreference(currentHostname, null));

// content 监听设置变化，只重绘已有译文，不重新请求翻译。
bilingualToggle.addEventListener('change', () => {
    if (!chrome.runtime?.id || bilingualToggle.disabled) return;
    const enabled = bilingualToggle.checked;
    bilingualToggle.disabled = true;
    chrome.storage.local.set({ bilingual_mode: enabled }, () => {
        bilingualToggle.disabled = false;
        if (chrome.runtime.lastError) bilingualToggle.checked = !enabled;
        const statusDiv = document.getElementById('status');
        statusDiv.textContent = chrome.runtime.lastError ? '设置保存失败，请重试' : '双语显示已切换，无需重新翻译';
        statusDiv.className = chrome.runtime.lastError ? 'status error' : 'status';
    });
});

// 划词翻译开关（content script 监听 onChanged，即时生效）
const selectionModeSelect = document.getElementById('selectionModeSelect');
const selectionModeHint = document.getElementById('selectionModeHint');
const selectionHints = {
    auto: '选中文字后，自动发送翻译请求。',
    click: '选中文字后，点击「译」才发送翻译请求。',
    off: '关闭划词后，仍可右键翻译选中的文字。',
};
let savedSelectionMode = '';
function showSelectionMode(error) {
    selectionModeSelect.value = savedSelectionMode;
    selectionModeHint.textContent = error || selectionHints[savedSelectionMode];
    selectionModeHint.className = error ? 'site-prefs-note error' : 'mode-hint';
}

selectionModeSelect.disabled = true;
selectionModeSelect.value = '';
if (chrome.runtime?.id) {
    chrome.storage.local.get(['selection_translate_mode', 'selection_translate_enabled'], result => {
        if (chrome.runtime.lastError || !result) return showSelectionMode('划词设置读取失败，请重新打开弹窗');
        savedSelectionMode = resolveSelectionMode(result);
        showSelectionMode();
        selectionModeSelect.disabled = false;
    });
}
selectionModeSelect.addEventListener('change', () => {
    if (!chrome.runtime?.id || selectionModeSelect.disabled) return;
    const mode = selectionModeSelect.value;
    if (!Object.hasOwn(selectionHints, mode)) return showSelectionMode();
    selectionModeSelect.disabled = true;
    chrome.storage.local.set({ selection_translate_mode: mode, selection_translate_enabled: mode === 'auto' }, () => {
        selectionModeSelect.disabled = false;
        if (chrome.runtime.lastError) return showSelectionMode('划词设置保存失败，请重试');
        savedSelectionMode = mode;
        showSelectionMode();
    });
});

// 快捷键"修改"入口：popup 无法直接改绑定，跳 Chrome 快捷键设置页
document.getElementById('shortcutsEdit').addEventListener('click', (e) => {
    e.preventDefault();
    chrome.tabs.create({ url: 'chrome://extensions/shortcuts' });
});

// ========== 翻译统计 ==========
function updateStats() {
    chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
        if (tabs.length === 0 || !tabs[0].id) return;
        chrome.tabs.sendMessage(tabs[0].id, { type: 'GET_TRANSLATE_STATS' }, (response) => {
            if (chrome.runtime.lastError || !response) return;
            document.getElementById('statTotal').textContent = (response.totalTranslated || 0) + ' 条';
            document.getElementById('statCache').textContent = (response.cacheHits || 0) + ' 次';
            document.getElementById('statApi').textContent = (response.apiCalls || 0) + ' 次';
        });
    });
}
updateStats();

// ========== 缓存管理（通过 background IndexedDB） ==========
const cacheSizeEl = document.getElementById('cacheSize');
const clearCacheBtn = document.getElementById('clearCacheBtn');
const importCacheBtn = document.getElementById('importCacheBtnTrigger');

let cacheReadVersion = 0;
function updateCacheSize() {
    const version = ++cacheReadVersion;
    if (!chrome.runtime?.id) return;
    chrome.runtime.sendMessage({ type: 'CACHE_COUNT' }, (response) => {
        if (version !== cacheReadVersion) return;
        if (chrome.runtime.lastError || !response?.success) {
            if (cacheSizeEl) cacheSizeEl.textContent = '读取失败';
            return;
        }
        if (cacheSizeEl) cacheSizeEl.textContent = `${response.count} 条`;
    });
}
updateCacheSize();

// 清除缓存
if (clearCacheBtn) {
    clearCacheBtn.addEventListener('click', () => {
        if (!chrome.runtime?.id || clearCacheBtn.disabled) return;
        clearCacheBtn.disabled = importCacheBtn.disabled = true;
        chrome.runtime.sendMessage({ type: 'CACHE_CLEAR' }, (response) => {
            clearCacheBtn.disabled = importCacheBtn.disabled = false;
            if (chrome.runtime.lastError || !response?.success) {
                clearCacheBtn.textContent = '失败';
                setTimeout(() => { clearCacheBtn.textContent = '清除'; }, 2000);
                return;
            }
            cacheReadVersion++;
            showCacheImportStatus('');
            if (cacheSizeEl) cacheSizeEl.textContent = '0 条';
            clearCacheBtn.textContent = '已清除';
            setTimeout(() => { clearCacheBtn.textContent = '清除'; }, 2000);
        });
    });
}

// 导出缓存
const exportCacheBtn = document.getElementById('exportCacheBtn');
exportCacheBtn.addEventListener('click', async () => {
    if (exportCacheBtn.disabled || importCacheBtn.disabled) return;
    exportCacheBtn.disabled = clearCacheBtn.disabled = importCacheBtn.disabled = true;
    let url;
    try {
        const response = chrome.runtime?.id && await chrome.runtime.sendMessage({ type: 'CACHE_GET_ALL' });
        const cache = response?.results;
        if (!response?.success || !cache || typeof cache !== 'object' || Array.isArray(cache)) {
            return showCacheImportStatus('缓存导出失败，请重试', true);
        }
        const blob = new Blob([JSON.stringify(cache, null, 2)], { type: 'application/json' });
        url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'yx-translate-cache.json';
        a.click();
        showCacheImportStatus('');
    } catch {
        showCacheImportStatus('缓存导出失败，请重试', true);
    } finally {
        exportCacheBtn.disabled = clearCacheBtn.disabled = importCacheBtn.disabled = false;
        if (url) URL.revokeObjectURL(url);
    }
});

// 导入缓存
importCacheBtn.addEventListener('click', () => {
    document.getElementById('importCacheFile').click();
});

function showCacheImportStatus(message, failed = false) {
    const status = document.getElementById('cacheImportStatus');
    status.textContent = message;
    status.classList.toggle('error', failed);
}

document.getElementById('importCacheFile').addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file || importCacheBtn.disabled) return;
    // 重置文件输入，允许重复选择同一文件
    e.target.value = '';
    importCacheBtn.disabled = clearCacheBtn.disabled = true;
    clearCacheBtn.textContent = '清除';
    showCacheImportStatus('正在导入缓存…');
    let failure = '缓存文件读取失败，请重试';
    try {
        const text = await file.text();
        failure = '无效的缓存文件格式';
        const entries = JSON.parse(text);
        if (!entries || typeof entries !== 'object' || Array.isArray(entries)) {
            return showCacheImportStatus(failure, true);
        }
        failure = '缓存导入失败，请重试';
        if (!chrome.runtime?.id) return showCacheImportStatus(failure, true);
        const result = await chrome.runtime.sendMessage({ type: 'CACHE_PUT_BATCH', entries });
        const skipped = result?.skipped ? `，跳过 ${result.skipped} 条无效记录` : '';
        if (result?.written === 0) return showCacheImportStatus('没有可导入的缓存' + skipped, true);
        if (!result?.success || !Number.isInteger(result.written) || result.written < 1) {
            return showCacheImportStatus(failure, true);
        }
        showCacheImportStatus(`已导入 ${result.written} 条缓存` + skipped);
        updateCacheSize();
    } catch {
        showCacheImportStatus(failure, true);
    } finally {
        importCacheBtn.disabled = clearCacheBtn.disabled = false;
    }
});

// ========== 术语管理 ==========
const glossaryToggle = document.getElementById('glossaryToggle');
const glossaryArrow = document.getElementById('glossaryArrow');
const glossaryPanel = document.getElementById('glossaryPanel');
const glossaryList = document.getElementById('glossaryList');
const glossaryStatus = document.getElementById('glossaryStatus');
const glossaryAddBtn = document.getElementById('glossaryAddBtn');
let glossaryMutationPending = false;

glossaryToggle.addEventListener('click', () => {
    glossaryPanel.classList.toggle('show');
    glossaryArrow.classList.toggle('open');
    const expanded = glossaryPanel.classList.contains('show');
    glossaryToggle.setAttribute('aria-expanded', String(expanded));
    if (expanded) {
        loadGlossary();
    }
});

function loadGlossary() {
    const failure = '术语读取失败，请检查同步数据后重试';
    if (!chrome.runtime?.id) {
        glossaryStatus.textContent = failure;
        return;
    }
    chrome.storage.sync.get(['user_glossary'], (result) => {
        const { user_glossary: list = [] } = result || {};
        if (chrome.runtime.lastError || !result || !Array.isArray(list) || list.some(item =>
            !['keyword', 'badWord', 'goodWord'].every(field => validGlossaryField(item?.[field])))) {
            glossaryStatus.textContent = failure;
            return;
        }
        if (glossaryStatus.textContent === failure) glossaryStatus.textContent = '';
        renderGlossaryList(list);
    });
}

function validGlossaryField(value) {
    return typeof value === 'string' && value.trim() && value.length <= 200 && !value.includes('\u0001');
}

function renderGlossaryList(list) {
    glossaryList.textContent = '';
    if (list.length === 0) {
        glossaryList.textContent = '暂无自定义术语';
        return;
    }
    list.forEach((item) => {
        const div = document.createElement('div');
        div.className = 'glossary-item';
        const span = document.createElement('span');
        span.textContent = `${item.keyword}: ${item.badWord} → ${item.goodWord}`;
        const delBtn = document.createElement('button');
        delBtn.className = 'del-btn';
        delBtn.textContent = '\u2715';
        delBtn.setAttribute('aria-label', `\u5220\u9664\u672f\u8bed ${item.keyword}`);
        const sig = glossarySignature(item);
        delBtn.addEventListener('click', () => deleteGlossaryItemBySignature(sig, delBtn));
        div.appendChild(span);
        div.appendChild(delBtn);
        glossaryList.appendChild(div);
    });
}

function mutateGlossary(message, button, onSuccess) {
    if (glossaryMutationPending) return;
    if (!chrome.runtime?.id) {
        glossaryStatus.textContent = '扩展连接已失效，请重新打开弹窗';
        return;
    }
    glossaryMutationPending = true;
    button.disabled = true;
    glossaryAddBtn.disabled = true;
    glossaryStatus.textContent = '正在保存术语…';
    const finish = response => {
        glossaryMutationPending = false;
        button.disabled = false;
        glossaryAddBtn.disabled = false;
        if (chrome.runtime.lastError || !response?.success) {
            glossaryStatus.textContent = '术语更新失败，输入与列表已保留，请重试';
            return;
        }
        onSuccess?.();
        glossaryStatus.textContent = '术语已更新，请重新翻译以绕过旧缓存';
        loadGlossary();
    };
    try {
        chrome.runtime.sendMessage(message, finish);
    } catch (error) {
        finish(null);
    }
}

glossaryAddBtn.addEventListener('click', () => {
    const keyword = document.getElementById('glossaryKeyword').value.trim();
    const badWord = document.getElementById('glossaryBad').value.trim();
    const goodWord = document.getElementById('glossaryGood').value.trim();
    if (![keyword, badWord, goodWord].every(validGlossaryField)) {
        glossaryStatus.textContent = '三项均须填写，且每项最多 200 字';
        return;
    }
    mutateGlossary({ type: 'ADD_GLOSSARY_ITEM', keyword, badWord, goodWord }, glossaryAddBtn, () => {
        // 等待保存时用户可能继续编辑，只清空本次已保存的输入。
        for (const [id, value] of [['glossaryKeyword', keyword], ['glossaryBad', badWord], ['glossaryGood', goodWord]]) {
            const input = document.getElementById(id);
            if (input.value.trim() === value) input.value = '';
        }
    });
});

// 用三元组生成稳定签名，避免依赖数组 index（连点删除时数组已变，index 不稳会删错条目）
function glossarySignature(item) {
    return `${item.keyword}${item.badWord}${item.goodWord}`;
}

// 后台统一排队读改写，防止与网页纠错并发时互相覆盖。
function deleteGlossaryItemBySignature(sig, button = glossaryAddBtn) {
    mutateGlossary({ type: 'DELETE_GLOSSARY_ITEM', signature: sig }, button);
}

// ========== 翻译引擎配置 ==========
const engineSelect = document.getElementById('engineSelect');
const apiKeyPanel = document.getElementById('apiKeyPanel');
const apiKeyInput = document.getElementById('apiKeyInput');
const apiKeySaveBtn = document.getElementById('apiKeySaveBtn');
const baiduAppIdRow = document.getElementById('baiduAppIdRow');
const baiduAppIdInput = document.getElementById('baiduAppIdInput');
const apiKeyHint = document.getElementById('apiKeyHint');
const engineTestBtn = document.getElementById('engineTestBtn');
const checkRoutesBtn = document.getElementById('checkRoutesBtn');
const engineTestStatus = document.getElementById('engineTestStatus');
let panelGeneration = 0;
let testGeneration = 0;
let savedEngineKeys = null;
let savingEngineKey = false;

function setEngineTestBusy(busy, combined = false) {
  engineTestBtn.disabled = checkRoutesBtn.disabled = busy || savingEngineKey;
  engineTestBtn.textContent = busy && !combined ? '测试中…' : '测试连接';
  checkRoutesBtn.textContent = busy && combined ? '检测中…' : '检测主备连接';
}

function invalidateEngineTest() {
  testGeneration++;
  setEngineTestBusy(false);
  showEngineTestStatus('');
}

function showEngineTestStatus(message, failed = false, success = false) {
  engineTestStatus.textContent = message;
  engineTestStatus.className = 'api-key-hint' + (failed ? ' error' : success ? ' success' : '');
}

function connectionProblem(response) {
  // 只接受后台规范化的数字状态和分类，不从异常正文中提取信息。
  const status = response?.statusCode;
  const http = Number.isInteger(status) && status >= 400 && status <= 599 ? '（HTTP ' + status + '）' : '';
  if (response?.failureCode === 'limited' || status === 429) return '请求受限' + http + '，请稍后重试';
  if (response?.failureCode === 'timeout') return '请求超时' + http + '，请稍后重试';
  if (response?.failureCode === 'network') return '请检查网络连接';
  if (status === 401 || status === 403) return '访问被拒绝' + http + '，请检查配置或权限';
  if (response?.failureCode === 'unavailable' || http) return '服务暂不可用' + http;
  return '请检查已保存配置、网络或服务状态';
}

// 测试只用已保存配置，不将输入框中的密钥发送给后台。
function testEngineConnection(combined) {
  if (engineSelect.disabled || engineTestBtn.disabled || checkRoutesBtn.disabled) return;
  const engine = engineSelect.value;
    if (!engine) return showEngineTestStatus('请先选择翻译引擎', true);
  if (!chrome.runtime?.id) {
    showEngineTestStatus('扩展连接已失效，请重新打开弹窗', true);
    return;
  }
  if (engine !== 'google_free') {
    if (!savedEngineKeys) {
      showEngineTestStatus('配置尚未读取，请稍后重试', true);
      return;
    }
    if (apiKeyInput.value.trim() !== (savedEngineKeys[ENGINE_KEY_MAP[engine]] || '') ||
        (engine === 'baidu' && baiduAppIdInput.value.trim() !== (savedEngineKeys.baidu_appid || ''))) {
      showEngineTestStatus('输入有未保存修改，请先保存再测试', true);
      return;
    }
    if (!apiKeyInput.value.trim() || (engine === 'baidu' && !baiduAppIdInput.value.trim())) {
      showEngineTestStatus('请先填写并保存 API Key 和所需配置', true);
      return;
    }
  }
  const generation = ++testGeneration;
  setEngineTestBusy(true, combined);
  const routes = combined ? [...new Set([engine, 'google_free', 'mymemory'])] : [engine];
  const labels = { google_free: 'Google 免费', mymemory: 'MyMemory' };
  const results = new Map();
  let failures = 0;
  const render = () => {
    const finished = results.size === routes.length;
    if (finished) setEngineTestBusy(false);
    const message = combined
      ? routes.map(id => (labels[id] || '当前引擎') + '：' + (results.get(id) || '检测中…')).join('\n')
      : results.get(engine) || '正在用已保存配置发送短句测试…';
    showEngineTestStatus(message, failures === routes.length, finished && !failures);
  };
  render();
  for (const id of routes) {
    const request = id === 'mymemory' ? { type: 'TEST_BACKUP_CONNECTION' } : { type: 'TEST_ENGINE_CONNECTION', engine: id };
    const finish = response => {
      if (generation !== testGeneration || engine !== engineSelect.value) return;
      const ok = response?.success === true && response.engine === id;
      if (!ok) failures++;
      results.set(id, ok ? (combined ? '连接成功' : '连接成功（仅验证本次短句请求）')
        : (combined ? '' : '连接失败，') + connectionProblem(response));
      render();
    };
    try {
      chrome.runtime.sendMessage(request, response => finish(chrome.runtime.lastError ? null : response));
    } catch {
      finish(null);
    }
  }
}

engineTestBtn.addEventListener('click', () => testEngineConnection(false));
checkRoutesBtn.addEventListener('click', () => testEngineConnection(true));

for (const input of [apiKeyInput, baiduAppIdInput]) {
  input.addEventListener('input', () => {
    apiKeySaveBtn.textContent = '保存';
    invalidateEngineTest();
    showEngineTestStatus('修改后请先保存再测试');
  });
}

// 各引擎对应的提示文字
const ENGINE_HINTS = {
  google_cloud: '请到 console.cloud.google.com 获取 API Key',
  deepl: '请到 deepl.com/pro-api 获取 API Key',
  baidu: '请到 fanyi-api.baidu.com 获取 APP ID 和密钥',
  openai: '请到 platform.openai.com 获取 API Key',
  claude: '请到 console.anthropic.com 获取 API Key',
  deepseek: '请到 platform.deepseek.com 获取 API Key',
  minimax: '请到 platform.minimaxi.com 获取 API Key',
  glm: '请到 open.bigmodel.cn 获取 API Key'
};

// 各引擎在 api_keys 中的存储键名
const ENGINE_KEY_MAP = {
  google_cloud: 'google_cloud',
  deepl: 'deepl',
  baidu: 'baidu_key',
  openai: 'openai',
  claude: 'claude',
  deepseek: 'deepseek',
  minimax: 'minimax',
  glm: 'glm'
};

function readEngineKeys(result) {
  if (!result) return null;
  const { api_keys: keys = {} } = result;
  if (!keys || typeof keys !== 'object' || Array.isArray(keys) ||
      Object.values(keys).some(value => typeof value !== 'string')) return null;
  return keys;
}

// 更新 API Key 面板显示状态
function updateApiKeyPanel(engine) {
  const generation = ++panelGeneration;
  invalidateEngineTest();
  savedEngineKeys = null;
  apiKeyInput.value = '';
  baiduAppIdInput.value = '';
  apiKeyInput.disabled = true;
  baiduAppIdInput.disabled = true;
  apiKeySaveBtn.disabled = true;
  apiKeySaveBtn.textContent = '保存';
  if (engine === 'google_free') {
    apiKeyPanel.style.display = 'none';
    return;
  }
  apiKeyPanel.style.display = 'block';
  // 百度翻译需要额外的 APP ID
  baiduAppIdRow.style.display = engine === 'baidu' ? 'flex' : 'none';
  // 更新提示文字
  apiKeyHint.textContent = ENGINE_HINTS[engine] || '';
  apiKeyHint.classList.toggle('error', false);
  // 从 storage 加载已保存的 key
  if (!chrome.runtime?.id) return showEngineTestStatus('扩展连接已失效，请重新打开弹窗', true);
  chrome.storage.local.get(['api_keys'], (result) => {
    const keys = chrome.runtime.lastError ? null : readEngineKeys(result);
    if (generation !== panelGeneration || engine !== engineSelect.value) return;
    if (!keys) {
      showEngineTestStatus('配置读取失败，请重新打开弹窗', true);
      return;
    }
    apiKeyInput.disabled = baiduAppIdInput.disabled = apiKeySaveBtn.disabled = false;
    savedEngineKeys = keys;
    const keyName = ENGINE_KEY_MAP[engine];
    apiKeyInput.value = keys[keyName] || '';
    if (engine === 'baidu') {
      baiduAppIdInput.value = keys.baidu_appid || '';
    }
    // 缺 Key 提示：未配置时翻译会临时回退免费 Google，明确告知用户避免"以为在用付费引擎"
    const hasKey = !!(keys[keyName] && keys[keyName].trim()) &&
                   (engine !== 'baidu' || !!(keys.baidu_appid && keys.baidu_appid.trim()));
    if (!hasKey) {
      apiKeyHint.textContent = '⚠ 未配置 API Key，翻译将临时使用免费 Google 翻译';
      apiKeyHint.classList.toggle('error', true);
    } else {
      apiKeyHint.textContent = ENGINE_HINTS[engine] || '';
      apiKeyHint.classList.toggle('error', false);
    }
  });
}

// 初始化：读取已保存的引擎选择
// 切换引擎
bindTranslationSetting(engineSelect, 'translate_engine', 'google_free', updateApiKeyPanel);

// 保存 API Key
apiKeySaveBtn.addEventListener('click', async () => {
  const engine = engineSelect.value;
  if (engineSelect.disabled || !Object.hasOwn(ENGINE_KEY_MAP, engine) || !chrome.runtime?.id) return;
  if (!savedEngineKeys) {
    showEngineTestStatus('配置尚未读取，请稍后重试', true);
    return;
  }

  const keyName = ENGINE_KEY_MAP[engine];
  const keyValue = apiKeyInput.value.trim();
  const appIdValue = baiduAppIdInput.value.trim();
  savingEngineKey = engineSelect.disabled = apiKeySaveBtn.disabled = true;
  apiKeySaveBtn.textContent = '保存';
  invalidateEngineTest();
  const generation = testGeneration;
  let failure = '配置读取失败，未保存，请重试';
  try {
    savedEngineKeys = await navigator.locks.request('yx-engine-keys', async () => {
      const keys = readEngineKeys(await chrome.storage.local.get(['api_keys']));
      if (!keys) throw new Error(failure);
      keys[keyName] = keyValue;
      // 百度翻译同时保存 APP ID
      if (engine === 'baidu') keys.baidu_appid = appIdValue;
      failure = '配置保存失败，请重试';
      await chrome.storage.local.set({ api_keys: keys });
      return keys;
    });
    // 保存后刷新面板，清除"未配置"红字提示
    apiKeyHint.textContent = keyValue && (engine !== 'baidu' || appIdValue) ? ENGINE_HINTS[engine] : '⚠ 未配置 API Key，翻译将临时使用免费 Google 翻译';
    apiKeyHint.classList.toggle('error', !keyValue || (engine === 'baidu' && !appIdValue));
    if (generation === testGeneration) apiKeySaveBtn.textContent = '已保存';
  } catch {
    apiKeySaveBtn.textContent = '失败';
    showEngineTestStatus(failure, true);
  } finally {
    savingEngineKey = engineSelect.disabled = apiKeySaveBtn.disabled = false;
    setEngineTestBusy(false);
    setTimeout(() => { apiKeySaveBtn.textContent = '保存'; }, 2000);
  }
});

// ========== 翻译完成消息监听 ==========
chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
    if (request.type === 'TRANSLATION_DONE' && sender.tab?.id === activeTabId) {
        if (request.targetLang && (request.targetLang !== targetLangSelect.value || request.engine !== engineSelect.value)) return;
        refreshTranslationStatus();
        // 页面合并 500ms 内的写入，等待本次落库再读取数量。
        setTimeout(updateCacheSize, 650);
        updateStats();
    }
});
