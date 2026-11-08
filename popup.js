let activeTabId = null;

function showTranslationOutcome(outcome) {
    const status = document.getElementById('status');
    const message = outcome.message || '翻译结束';
    const source = typeof outcome.sourceSummary === 'string' ? outcome.sourceSummary : '';
    status.textContent = source && !message.includes(source) ? `${message} · ${source}` : message;
    status.style.color = outcome.failed > 0 ? '#d93025' : '#188038';
    document.getElementById('retryBtn').hidden = !(outcome.failed > 0);
}

function saveTranslationSetting(key, value) {
    chrome.storage.local.set({ [key]: value }, () => {
        const status = document.getElementById('status');
        status.textContent = chrome.runtime.lastError ? '设置保存失败，请重试' : '设置已切换，请点击翻译';
        status.style.color = chrome.runtime.lastError ? '#d93025' : '#5f6368';
        if (!chrome.runtime.lastError) document.getElementById('retryBtn').hidden = true;
    });
}

function sendMessageToTab(message) {
    const statusDiv = document.getElementById('status');
    chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
        // 检查是否有有效的标签页
        if (tabs.length === 0) {
            statusDiv.textContent = "无法获取当前标签页";
            statusDiv.style.color = "#d93025";
            return;
        }

        const tab = tabs[0];

        // 检查 Tab ID 是否有效
        if (!tab.id || tab.id === chrome.tabs.TAB_ID_NONE) {
            statusDiv.textContent = "当前页面不支持";
            statusDiv.style.color = "#d93025";
            return;
        }

        // 检查是否为特殊页面（chrome://、edge:// 等）
        if (tab.url && (tab.url.startsWith('chrome://') ||
            tab.url.startsWith('chrome-extension://') ||
            tab.url.startsWith('edge://') ||
            tab.url.startsWith('about:'))) {
            statusDiv.textContent = "系统页面不支持翻译";
            statusDiv.style.color = "#d93025";
            return;
        }

        chrome.tabs.sendMessage(tab.id, message, (response) => {
            if (chrome.runtime.lastError) {
                console.warn('YX翻译: 消息发送失败', chrome.runtime.lastError.message);
                statusDiv.textContent = "当前页面不支持";
                statusDiv.style.color = "#d93025";
            } else {
                if (message.type === 'START_TRANSLATE') {
                    statusDiv.textContent = "翻译中，请稍候...";
                    statusDiv.style.color = "#188038";
                } else if (message.type === 'RESTORE_ORIGINAL') {
                    statusDiv.textContent = "已还原原文";
                    statusDiv.style.color = "#5f6368";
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

chrome.storage.local.get(['target_lang'], (result) => {
    if (chrome.runtime.lastError) return;
    if (result.target_lang) {
        targetLangSelect.value = result.target_lang;
    }
});

targetLangSelect.addEventListener('change', () => {
    saveTranslationSetting('target_lang', targetLangSelect.value);
});

// ========== 翻译模式 + 网站偏好 ==========
const translateModeSelect = document.getElementById('translateModeSelect');
const sitePrefStatus = document.getElementById('sitePreferenceStatus');
const sitePrefAutoBtn = document.getElementById('sitePrefAutoBtn');
const sitePrefNeverBtn = document.getElementById('sitePrefNeverBtn');
const sitePrefClearBtn = document.getElementById('sitePrefClearBtn');
const bilingualToggle = document.getElementById('bilingualToggle');
let currentHostname = '';
let siteIsSensitive = false; // 当前页是否敏感站（由 content 的 GET_SITE_STATUS 返回）

// 更新网站偏好 UI 状态
function updateSitePrefUI(pref) {
    // 敏感站（邮箱/网银/内网等）自动翻译被强制禁用，明示用户这是保护不是故障
    if (siteIsSensitive) {
        sitePrefStatus.textContent = '敏感站点 · 不自动翻译';
        sitePrefStatus.className = 'site-pref-status never';
        sitePrefAutoBtn.disabled = true;
        sitePrefAutoBtn.title = '敏感站点（邮箱/网银/内网等）为保护隐私不支持自动翻译，仍可手动翻译';
        return;
    }
    sitePrefStatus.textContent = pref === 'auto' ? '自动翻译'
        : pref === 'never' ? '从不翻译' : '跟随全局';
    sitePrefStatus.className = 'site-pref-status' + (pref ? ' ' + pref : '');
    sitePrefAutoBtn.classList.toggle('active', pref === 'auto');
    sitePrefNeverBtn.classList.toggle('active', pref === 'never');
}

// 保存网站偏好
function saveSitePreference(pref) {
    if (!currentHostname) return;
    chrome.storage.local.get(['site_preferences'], (result) => {
        if (chrome.runtime.lastError) return;
        const prefs = { ...(result.site_preferences || {}) };
        if (pref) {
            prefs[currentHostname] = pref;
        } else {
            delete prefs[currentHostname];
        }
        chrome.storage.local.set({ site_preferences: prefs });
        updateSitePrefUI(pref);
    });
}

// 加载当前标签页信息和设置
chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
    if (tabs.length === 0) return;
    try {
        const url = new URL(tabs[0].url);
        currentHostname = url.hostname;

        // 询问 content script 当前页是否敏感站（失败静默忽略，如系统页面）
        if (tabs[0].id) {
            activeTabId = tabs[0].id;
            chrome.tabs.sendMessage(activeTabId, { type: 'GET_TRANSLATION_STATUS' }, (resp) => {
                if (chrome.runtime.lastError || !resp) return;
                if (resp.running) document.getElementById('status').textContent = '翻译中，请稍候…';
                else if (resp.outcome) showTranslationOutcome(resp.outcome);
            });
            chrome.tabs.sendMessage(tabs[0].id, { type: 'GET_SITE_STATUS' }, (resp) => {
                if (chrome.runtime.lastError || !resp) return;
                if (resp.sensitive) {
                    siteIsSensitive = true;
                    updateSitePrefUI(null);
                }
            });
        }

        chrome.storage.local.get([
            'translate_mode', 'auto_translate_enabled',
            'site_preferences', 'bilingual_mode'
        ], (result) => {
            if (chrome.runtime.lastError) return;

            // 翻译模式（兼容旧版）
            if (result.translate_mode) {
                translateModeSelect.value = ['auto_all', 'whitelist', 'manual'].includes(result.translate_mode)
                    ? result.translate_mode : 'manual';
            } else {
                translateModeSelect.value = result.auto_translate_enabled === true ? 'auto_all' : 'manual';
            }
            updateWhitelistHint();

            // 网站偏好
            const sitePrefs = result.site_preferences || {};
            updateSitePrefUI(sitePrefs[currentHostname] || null);

            // 双语模式
            bilingualToggle.checked = result.bilingual_mode === true;
        });
    } catch (e) {
        // 特殊页面无法解析 URL
        sitePrefAutoBtn.disabled = true;
        sitePrefNeverBtn.disabled = true;
        sitePrefClearBtn.disabled = true;
    }
});

// 白名单模式说明：告诉用户"白名单"就是下方标了「自动」的网站
const whitelistHint = document.getElementById('whitelistHint');
function updateWhitelistHint() {
    whitelistHint.style.display = translateModeSelect.value === 'whitelist' ? 'block' : 'none';
}

// 翻译模式切换
translateModeSelect.addEventListener('change', () => {
    chrome.storage.local.set({ translate_mode: translateModeSelect.value });
    updateWhitelistHint();
});

// 网站偏好按钮
sitePrefAutoBtn.addEventListener('click', () => saveSitePreference('auto'));
sitePrefNeverBtn.addEventListener('click', () => saveSitePreference('never'));
sitePrefClearBtn.addEventListener('click', () => saveSitePreference(null));

// content 监听设置变化，只重绘已有译文，不重新请求翻译。
bilingualToggle.addEventListener('change', () => {
    chrome.storage.local.set({ bilingual_mode: bilingualToggle.checked }, () => {
        const statusDiv = document.getElementById('status');
        statusDiv.textContent = chrome.runtime.lastError ? '设置保存失败，请重试' : '双语显示已切换，无需重新翻译';
        statusDiv.style.color = chrome.runtime.lastError ? '#d93025' : '#5f6368';
    });
});

// 划词翻译开关（content script 监听 onChanged，即时生效）
const selectionToggle = document.getElementById('selectionToggle');
chrome.storage.local.get(['selection_translate_enabled'], (result) => {
    if (chrome.runtime.lastError) return;
    selectionToggle.checked = result.selection_translate_enabled !== false;
});
selectionToggle.addEventListener('change', () => {
    chrome.storage.local.set({ selection_translate_enabled: selectionToggle.checked });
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

function updateCacheSize() {
    chrome.runtime.sendMessage({ type: 'CACHE_COUNT' }, (response) => {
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
        chrome.runtime.sendMessage({ type: 'CACHE_CLEAR' }, (response) => {
            if (chrome.runtime.lastError || !response?.success) {
                clearCacheBtn.textContent = '失败';
                setTimeout(() => { clearCacheBtn.textContent = '清除'; }, 2000);
                return;
            }
            if (cacheSizeEl) cacheSizeEl.textContent = '0 条';
            clearCacheBtn.textContent = '已清除';
            setTimeout(() => { clearCacheBtn.textContent = '清除'; }, 2000);
        });
    });
}

// 导出缓存
document.getElementById('exportCacheBtn').addEventListener('click', () => {
    chrome.runtime.sendMessage({ type: 'CACHE_GET_ALL' }, (response) => {
        if (chrome.runtime.lastError || !response?.success) return;
        const cache = response.results || {};
        const blob = new Blob([JSON.stringify(cache, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'yx-translate-cache.json';
        a.click();
        URL.revokeObjectURL(url);
    });
});

// 导入缓存
document.getElementById('importCacheBtnTrigger').addEventListener('click', () => {
    document.getElementById('importCacheFile').click();
});

document.getElementById('importCacheFile').addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (evt) => {
        try {
            const imported = JSON.parse(evt.target.result);
            if (typeof imported !== 'object' || Array.isArray(imported)) {
                const statusDiv = document.getElementById('status');
                statusDiv.textContent = '无效的缓存文件格式';
                statusDiv.style.color = '#d93025';
                return;
            }
            chrome.runtime.sendMessage({ type: 'CACHE_PUT_BATCH', entries: imported }, (response) => {
                if (chrome.runtime.lastError || !response?.success) return;
                updateCacheSize();
                const statusDiv = document.getElementById('status');
                statusDiv.textContent = `已导入 ${Object.keys(imported).length} 条缓存`;
                statusDiv.style.color = '#188038';
                setTimeout(() => {
                    statusDiv.textContent = '准备就绪';
                    statusDiv.style.color = '#5f6368';
                }, 3000);
            });
        } catch (err) {
            const statusDiv = document.getElementById('status');
            statusDiv.textContent = '缓存文件解析失败';
            statusDiv.style.color = '#d93025';
        }
    };
    reader.readAsText(file);
    // 重置文件输入，允许重复选择同一文件
    e.target.value = '';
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
    if (glossaryPanel.classList.contains('show')) {
        loadGlossary();
    }
});

function loadGlossary() {
    chrome.storage.sync.get(['user_glossary'], (result) => {
        if (chrome.runtime.lastError) return;
        const list = result.user_glossary || [];
        renderGlossaryList(list);
    });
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
    if (![keyword, badWord, goodWord].every(value => value && value.length <= 200)) {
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
const engineTestStatus = document.getElementById('engineTestStatus');
let panelGeneration = 0;
let testGeneration = 0;
let savedEngineKeys = null;
let savingEngineKey = false;

function invalidateEngineTest() {
  testGeneration++;
  engineTestBtn.disabled = savingEngineKey;
  engineTestBtn.textContent = '测试连接';
  engineTestStatus.textContent = '';
}

function showEngineTestStatus(message, failed = false) {
  engineTestStatus.textContent = message;
  engineTestStatus.style.color = failed ? '#d93025' : '#5f6368';
}

// 测试只用已保存配置，不将输入框中的密钥发送给后台。
engineTestBtn.addEventListener('click', () => {
  if (engineTestBtn.disabled) return;
  const engine = engineSelect.value;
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
  engineTestBtn.disabled = true;
  engineTestBtn.textContent = '测试中…';
  showEngineTestStatus('正在用已保存配置发送短句测试…');
  const finish = response => {
    if (generation !== testGeneration || engine !== engineSelect.value) return;
    engineTestBtn.disabled = false;
    engineTestBtn.textContent = '测试连接';
    // 只显示固定文案和状态码，避免异常内容带回密钥或供应商响应正文。
    if (!chrome.runtime.lastError && response?.success && response.engine === engine) {
      showEngineTestStatus('连接成功（仅验证本次短句请求）');
      engineTestStatus.style.color = '#188038';
    } else {
      const code = String(response?.message || '').match(/\b(?:400|401|403|404|408|413|429|5\d\d)\b/)?.[0];
      showEngineTestStatus(code ? `连接失败（HTTP ${code}），请检查配置或服务状态` : '连接失败，请检查已保存配置、网络或服务状态', true);
    }
  };
  try {
    chrome.runtime.sendMessage({ type: 'TEST_ENGINE_CONNECTION', engine }, finish);
  } catch (error) {
    finish(null);
  }
});

for (const input of [apiKeyInput, baiduAppIdInput]) {
  input.addEventListener('input', () => {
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

// 更新 API Key 面板显示状态
function updateApiKeyPanel(engine) {
  const generation = ++panelGeneration;
  invalidateEngineTest();
  savedEngineKeys = null;
  apiKeyInput.value = '';
  baiduAppIdInput.value = '';
  apiKeyInput.disabled = true;
  baiduAppIdInput.disabled = true;
  if (engine === 'google_free') {
    apiKeyPanel.style.display = 'none';
    return;
  }
  apiKeyPanel.style.display = 'block';
  // 百度翻译需要额外的 APP ID
  baiduAppIdRow.style.display = engine === 'baidu' ? 'flex' : 'none';
  // 更新提示文字
  apiKeyHint.textContent = ENGINE_HINTS[engine] || '';
  // 从 storage 加载已保存的 key
  chrome.storage.local.get(['api_keys'], (result) => {
    if (generation !== panelGeneration || engine !== engineSelect.value) return;
    apiKeyInput.disabled = false;
    baiduAppIdInput.disabled = false;
    if (chrome.runtime.lastError) {
      showEngineTestStatus('配置读取失败，请重新打开弹窗', true);
      return;
    }
    const keys = result.api_keys || {};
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
      apiKeyHint.style.color = '#d93025';
    } else {
      apiKeyHint.textContent = ENGINE_HINTS[engine] || '';
      apiKeyHint.style.color = '';
    }
  });
}

// 初始化：读取已保存的引擎选择
chrome.storage.local.get(['translate_engine'], (result) => {
  if (chrome.runtime.lastError) return;
  const engine = result.translate_engine || 'google_free';
  engineSelect.value = engine;
  updateApiKeyPanel(engine);
});

// 切换引擎
engineSelect.addEventListener('change', () => {
  const engine = engineSelect.value;
  saveTranslationSetting('translate_engine', engine);
  updateApiKeyPanel(engine);
});

// 保存 API Key
apiKeySaveBtn.addEventListener('click', () => {
  const engine = engineSelect.value;
  if (engine === 'google_free' || savingEngineKey || !chrome.runtime?.id) return;
  if (!savedEngineKeys) {
    showEngineTestStatus('配置尚未读取，请稍后重试', true);
    return;
  }

  const keyName = ENGINE_KEY_MAP[engine];
  const keyValue = apiKeyInput.value.trim();
  const appIdValue = baiduAppIdInput.value.trim();
  const generation = panelGeneration;
  savingEngineKey = true;
  invalidateEngineTest();
  apiKeySaveBtn.disabled = true;

  chrome.storage.local.get(['api_keys'], (result) => {
    if (chrome.runtime.lastError) {
      savingEngineKey = false;
      apiKeySaveBtn.disabled = false;
      invalidateEngineTest();
      showEngineTestStatus('配置读取失败，未保存，请重试', true);
      return;
    }
    const keys = { ...(result.api_keys || {}) };
    keys[keyName] = keyValue;
    // 百度翻译同时保存 APP ID
    if (engine === 'baidu') {
      keys.baidu_appid = appIdValue;
    }
    chrome.storage.local.set({ api_keys: keys }, () => {
      savingEngineKey = false;
      apiKeySaveBtn.disabled = false;
      invalidateEngineTest();
      if (generation !== panelGeneration || engine !== engineSelect.value) return;
      if (chrome.runtime.lastError) {
        apiKeySaveBtn.textContent = '失败';
        setTimeout(() => { apiKeySaveBtn.textContent = '保存'; }, 2000);
        return;
      }
      apiKeySaveBtn.textContent = '已保存';
      setTimeout(() => { apiKeySaveBtn.textContent = '保存'; }, 2000);
      // 保存后刷新面板，清除"未配置"红字提示
      savedEngineKeys = keys;
      apiKeyHint.textContent = keyValue && (engine !== 'baidu' || appIdValue) ? ENGINE_HINTS[engine] : '⚠ 未配置 API Key，翻译将临时使用免费 Google 翻译';
      apiKeyHint.style.color = keyValue && (engine !== 'baidu' || appIdValue) ? '' : '#d93025';
    });
  });
});

// ========== 翻译完成消息监听 ==========
chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
    if (request.type === 'TRANSLATION_DONE' && sender.tab?.id === activeTabId) {
        if (request.targetLang && (request.targetLang !== targetLangSelect.value || request.engine !== engineSelect.value)) return;
        showTranslationOutcome(request);
        updateCacheSize();
        updateStats();
    }
});
