// 测试环境标记：Node require 时为真，浏览器中 module 未定义为假（不影响扩展运行）
const __TEST__ = (typeof module !== 'undefined' && module.exports);

// 基础配置
const MIN_TEXT_LENGTH = 2;
const MAX_CACHE_SIZE = 10000; // 缓存最大条目数（约占用 3-5MB 存储空间）
const MAX_TRANSLATION_TEXT_CHARS = 1500;
const MAX_TRANSLATION_BATCH_ITEMS = 200;
const MAX_TRANSLATION_BATCH_CHARS = 20000;
const DYNAMIC_TRANSLATION_BUDGET_WINDOW_MS = 60 * 1000;
const MAX_DYNAMIC_TRANSLATION_CHARS_PER_WINDOW = 50000;

// 可翻译的 HTML 属性列表
const TRANSLATABLE_ATTRS = ['placeholder', 'title', 'alt', 'aria-label'];

// 共享动画样式（只注入一次）
function injectSharedStyles() {
    if (document.getElementById('yx-shared-style')) return;
    const style = document.createElement('style');
    style.id = 'yx-shared-style';
    style.textContent = `
      @keyframes yx-spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
      }
    `;
    (document.head || document.documentElement).appendChild(style);
}

// ===== 功能1: 翻译进度条 =====
// 注入进度条样式
function injectProgressBarStyles() {
    if (document.getElementById('yx-progress-bar-style')) return;
    const style = document.createElement('style');
    style.id = 'yx-progress-bar-style';
    style.textContent = `
      #yx-progress-bar {
        position: fixed;
        top: 0;
        left: 0;
        width: 0%;
        height: 3px;
        background: linear-gradient(90deg, #1a73e8, #4fc3f7);
        z-index: 2147483647;
        transition: width 0.3s ease, opacity 0.4s ease;
        opacity: 1;
        pointer-events: none;
        box-shadow: 0 0 6px rgba(26, 115, 232, 0.5);
      }
      #yx-progress-bar.yx-progress-done {
        opacity: 0;
      }
    `;
    (document.head || document.documentElement).appendChild(style);
}

// 显示进度条
function showProgressBar() {
    injectProgressBarStyles();
    let bar = document.getElementById('yx-progress-bar');
    if (!bar) {
        bar = document.createElement('div');
        bar.id = 'yx-progress-bar';
        bar.dataset.yxUi = '';
        document.body.appendChild(bar);
    }
    bar.classList.remove('yx-progress-done');
    bar.style.width = '0%';
}

// 更新进度条百分比
function updateProgress(percent) {
    const bar = document.getElementById('yx-progress-bar');
    if (!bar) return;
    // 限制最大到 99%，完成时由 hideProgressBar 设为 100%
    bar.style.width = Math.min(percent, 99) + '%';
}

// 隐藏进度条（先到 100% 再渐隐）
function hideProgressBar() {
    const bar = document.getElementById('yx-progress-bar');
    if (!bar) return;
    bar.style.width = '100%';
    setTimeout(() => {
        bar.classList.add('yx-progress-done');
        // 渐隐动画完成后重置
        setTimeout(() => {
            bar.style.width = '0%';
            bar.classList.remove('yx-progress-done');
        }, 500);
    }, 300);
}

// ===== 功能3: 鼠标悬停显示原文 =====
let hoverTooltip = null;
let hoverTimer = null;
let hoverHideTimer = null;

// 注入悬停提示样式
function injectHoverTooltipStyles() {
    if (document.getElementById('yx-hover-tooltip-style')) return;
    const style = document.createElement('style');
    style.id = 'yx-hover-tooltip-style';
    style.textContent = `
      #yx-hover-tooltip {
        position: fixed;
        z-index: 2147483647;
        background: #f8f9fa;
        border: 1px solid #dadce0;
        border-radius: 6px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.12);
        padding: 6px 10px;
        max-width: min(280px, calc(100vw - 24px));
        max-height: calc(100vh - 24px);
        overflow-y: auto;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        font-size: 12px;
        line-height: 1.4;
        color: #5f6368;
        opacity: 0;
        transform: translateY(4px);
        transition: opacity 0.15s ease, transform 0.15s ease;
        pointer-events: none;
        word-break: break-word;
      }
      #yx-hover-tooltip[hidden] { display: none; }
      #yx-hover-tooltip button { font: inherit; color: #1a73e8; background: transparent; border: 1px solid #dadce0; border-radius: 5px; padding: 3px 8px; margin-top: 6px; cursor: pointer; }
      #yx-hover-tooltip button:focus-visible { outline: 2px solid #1a73e8; }
      #yx-hover-tooltip.show {
        pointer-events: auto;
        opacity: 1;
        transform: translateY(0);
      }
      @media (prefers-color-scheme: dark) {
        #yx-hover-tooltip {
          background: #2d2e31;
          border-color: #5f6368;
          color: #e8eaed;
        }
      }
    `;
    (document.head || document.documentElement).appendChild(style);
}

// 显示原文提示浮层
function showOriginalTooltip(text, x, y, node) {
    injectHoverTooltipStyles();
    if (!hoverTooltip?.isConnected) {
        hoverTooltip = document.createElement('div');
        hoverTooltip.id = 'yx-hover-tooltip';
        hoverTooltip.dataset.yxUi = '';
        hoverTooltip.setAttribute('role', 'region');
        hoverTooltip.setAttribute('aria-label', '原文与段落精译');
        hoverTooltip.addEventListener('mouseenter', () => clearTimeout(hoverHideTimer));
        hoverTooltip.addEventListener('focusin', () => clearTimeout(hoverHideTimer));
        hoverTooltip.addEventListener('mouseleave', () => {
            if (!hoverTooltip.contains(document.activeElement)) hideOriginalTooltip();
        });
        document.body.appendChild(hoverTooltip);
    }
    hoverTooltip.hidden = false;
    hoverTooltip.textContent = '';
    const original = document.createElement('div');
    original.textContent = text;
    hoverTooltip.appendChild(original);
    if (node) {
        const refine = document.createElement('button');
        refine.type = 'button';
        refine.textContent = '精译本段';
        refine.addEventListener('click', e => {
            if (e.isTrusted) showRefinementPopup(node, x, y);
        });
        hoverTooltip.appendChild(refine);
    }
    const rect = hoverTooltip.getBoundingClientRect();
    hoverTooltip.style.left = Math.max(12, Math.min(x, window.innerWidth - rect.width - 12)) + 'px';
    hoverTooltip.style.top = Math.max(12, Math.min(y + 10, window.innerHeight - rect.height - 12)) + 'px';
    requestAnimationFrame(() => {
        if (!hoverTooltip.hidden) hoverTooltip.classList.add('show');
    });
}

function hideOriginalTooltip() {
    clearTimeout(hoverHideTimer);
    if (hoverTimer) clearTimeout(hoverTimer);
    hoverTimer = null;
    if (hoverTooltip) {
        hoverTooltip.classList.remove('show');
        hoverTooltip.hidden = true;
    }
}

function initHoverOriginal() {
    document.addEventListener('mouseenter', e => {
        if (!isTranslated) return;
        const target = e.target;
        if (!target || target === document.documentElement || target.nodeType !== Node.ELEMENT_NODE || target.closest?.('[data-yx-ui]')) return;
        const walker = document.createTreeWalker(target, NodeFilter.SHOW_TEXT);
        let node;
        while ((node = walker.nextNode())) {
            if (renderedTextMap.get(node) === node.nodeValue && originalTextMap.get(node)?.trim() !== node.nodeValue.trim()) break;
        }
        if (!node) return;
        clearTimeout(hoverTimer);
        clearTimeout(hoverHideTimer);
        const sourceNode = node;
        hoverTimer = setTimeout(() => {
            if (sourceNode.isConnected && isTranslated && renderedTextMap.get(sourceNode) === sourceNode.nodeValue &&
                isAllowedArea(sourceNode.parentElement)) {
                showOriginalTooltip(originalTextMap.get(sourceNode).trim(), e.clientX, e.clientY, sourceNode);
            }
        }, 1000);
    }, true);
    document.addEventListener('mouseleave', e => {
        if (e.target?.closest?.('[data-yx-ui]') || hoverTooltip?.contains(e.relatedTarget)) return;
        if (e.target?.contains?.(e.relatedTarget)) return;
        if (hoverTimer) clearTimeout(hoverTimer);
        clearTimeout(hoverHideTimer);
        hoverHideTimer = setTimeout(() => {
            if (!hoverTooltip?.contains(document.activeElement)) hideOriginalTooltip();
        }, 300);
    }, true);
    document.addEventListener('scroll', e => {
        if (!hoverTooltip?.contains(e.target) && !selectionPopup?.contains(e.target)) hideOriginalTooltip();
    }, true);
}

// ===== 功能2: 视口内按需翻译 (IntersectionObserver) =====
let viewportObserver = null;

// 创建视口翻译观察器
function createViewportObserver() {
    if (viewportObserver) return viewportObserver;
    if (typeof IntersectionObserver === 'undefined') return null;

    const generation = translationGeneration;
    const session = new IntersectionObserver((entries) => {
        if (session !== viewportObserver || generation !== translationGeneration) return;
        const visible = [];
        for (const entry of entries) {
            if (entry.isIntersecting) {
                session.unobserve(entry.target);
                if (entry.target.isConnected) visible.push(entry.target);
            }
        }
        translateDynamicNodes(visible);
    }, {
        // 提前 200px 开始翻译，提升用户感知速度
        rootMargin: '200px 0px'
    });

    viewportObserver = session;
    return session;
}

function translateDynamicNodes(nodes) {
    if (!nodes.length || !observer || !chrome.runtime?.id) return;
    performTranslation(nodes, true, false, !!automaticSession).catch(() => { /* 动态内容失败时保留原文 */ });
}

// 对新增节点使用按需翻译（只翻译进入视口的块级元素）
function performViewportTranslation(nodes) {
    const obs = createViewportObserver();
    if (!obs) return translateDynamicNodes(nodes);
    const immediate = [];
    for (const node of nodes) {
        // 新增文本与已有文本的修改只处理该节点，以免重复扫整页。
        if (node.nodeType === Node.TEXT_NODE) {
            immediate.push(node);
            continue;
        }
        const display = window.getComputedStyle(node).display;
        if (['block', 'flex', 'grid', 'list-item', 'table', 'table-row', 'table-cell'].includes(display)) {
            obs.observe(node);
        } else {
            immediate.push(node);
        }
    }
    translateDynamicNodes(immediate);
}

// 划词翻译气泡样式
function injectSelectionPopupStyles() {
    if (document.getElementById('yx-selection-popup-style')) return;
    injectSharedStyles();
    const style = document.createElement('style');
    style.id = 'yx-selection-popup-style';
    style.textContent = `
      #yx-selection-trigger {
        all: initial;
        position: fixed;
        z-index: 2147483647;
        box-sizing: border-box;
        width: 32px;
        height: 32px;
        border: 1px solid #fff;
        border-radius: 8px;
        background: #1967d2;
        color: #fff;
        box-shadow: 0 2px 8px rgba(0,0,0,.2);
        text-align: center;
        font: 600 15px/30px system-ui, sans-serif;
        cursor: pointer;
        user-select: none;
      }
      #yx-selection-trigger:hover { background: #174ea6; }
      #yx-selection-trigger:focus-visible { outline: 2px solid #1967d2; outline-offset: 2px; }
      #yx-selection-popup {
        position: fixed;
        z-index: 2147483647;
        background: #fff;
        border-radius: 8px;
        box-shadow: 0 4px 16px rgba(0,0,0,0.15);
        padding: 10px 14px;
        max-width: 400px;
        box-sizing: border-box;
        width: min(400px, calc(100vw - 24px));
        max-height: calc(100vh - 24px);
        overflow-y: auto;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        font-size: 14px;
        line-height: 1.5;
        color: #333;
        opacity: 0;
        transform: translateY(8px);
        transition: opacity 0.2s, transform 0.2s;
        pointer-events: none;
      }
      #yx-selection-popup.show {
        opacity: 1;
        transform: translateY(0);
        pointer-events: auto;
      }
      #yx-selection-popup[hidden] { display: none; }
      #yx-selection-popup .yx-popup-loading {
        display: flex;
        align-items: center;
        gap: 8px;
        color: #666;
      }
      #yx-selection-popup .yx-popup-loading::before {
        content: '';
        width: 14px;
        height: 14px;
        border: 2px solid #e0e0e0;
        border-top-color: #1a73e8;
        border-radius: 50%;
        animation: yx-spin 0.8s linear infinite;
      }
      #yx-selection-popup .yx-popup-result {
        word-break: break-word;
      }
      #yx-selection-popup .yx-paragraph-card .yx-result-text {
        max-height: max(60px, calc(100vh - 140px));
        overflow-y: auto;
        overscroll-behavior: contain;
      }
      #yx-selection-popup .yx-paragraph-card > button { display: inline-block; width: auto; min-width: 0; }
      #yx-selection-popup button + button { margin-inline-start: 8px; }
      #yx-selection-popup button {
        border: 1px solid #dadce0;
        border-radius: 5px;
        padding: 3px 8px;
        margin: 6px 0;
        background: transparent;
        color: inherit;
        font: inherit;
        font-size: 12px;
        cursor: pointer;
      }
      #yx-selection-popup button:focus-visible, #yx-selection-popup input:focus-visible, #yx-selection-popup select:focus-visible { outline: 2px solid #1a73e8; }
      #yx-selection-popup input, #yx-selection-popup select { display: block; width: 100%; box-sizing: border-box; font: inherit; color: inherit; background: transparent; border: 1px solid #dadce0; border-radius: 5px; padding: 5px; margin: 4px 0 8px; }
      #yx-selection-popup .yx-popup-result { white-space: pre-wrap; }
      #yx-selection-popup .yx-popup-engine-label {
        font-size: 12px;
        color: #185abc;
        font-weight: 500;
        margin-bottom: 2px;
      }
      #yx-selection-popup .yx-popup-divider {
        border-top: 1px solid #eee;
        margin: 8px 0;
      }
      #yx-selection-popup .yx-popup-original {
        font-size: 12px;
        color: #5f6368;
        overflow-wrap: anywhere;
        margin-top: 6px;
        padding-top: 6px;
        border-top: 1px solid #eee;
      }
      @media (prefers-color-scheme: dark) {
        #yx-selection-trigger { background: #8ab4f8; color: #202124; border-color: #3c4043; }
        #yx-selection-trigger:hover { background: #aecbfa; }
        #yx-selection-trigger:focus-visible { outline-color: #8ab4f8; }
        #yx-selection-popup .yx-popup-engine-label { color: #8ab4f8; }
        #yx-selection-popup {
          background: #292a2d;
          color: #e8eaed;
          box-shadow: 0 4px 16px rgba(0,0,0,0.5);
        }
        #yx-selection-popup .yx-popup-loading { color: #9aa0a6; }
        #yx-selection-popup .yx-popup-divider { border-top-color: #3c4043; }
        #yx-selection-popup .yx-popup-original {
          color: #9aa0a6;
          border-top-color: #3c4043;
        }
      }
    `;
    (document.head || document.documentElement).appendChild(style);
}

// 划词翻译气泡
let selectionPopup = null;
let selectionPopupTimeout = null;
let selectionRequestId = 0;
let selectionTrigger = null;
let pendingSelection = null;
let paragraphTarget = null;
let selectionAnchor = { x: 12, y: 12 };
let refinementSession = null;

function positionSelectionPopup() {
    if (!selectionPopup) return;
    const rect = selectionPopup.getBoundingClientRect();
    const left = Math.max(12, Math.min(selectionAnchor.x, window.innerWidth - rect.width - 12));
    const top = Math.max(12, Math.min(selectionAnchor.y + 10, window.innerHeight - rect.height - 12));
    selectionPopup.style.left = left + 'px';
    selectionPopup.style.top = top + 'px';
}

function prepareSelectionPopup(x, y, label) {
    hideSelectionPopup();
    injectSelectionPopupStyles();

    if (!selectionPopup?.isConnected) {
        selectionPopup = document.createElement('div');
        selectionPopup.id = 'yx-selection-popup';
        selectionPopup.dataset.yxUi = '';
        selectionPopup.setAttribute('role', 'region');
        selectionPopup.setAttribute('aria-label', '划词翻译结果');
        document.body.appendChild(selectionPopup);
    }

    selectionPopup.setAttribute('aria-label', label);
    selectionPopup.hidden = false;
    selectionPopup.textContent = '';
    selectionPopup.scrollTop = 0;
    selectionAnchor = { x: x - window.scrollX, y: y - window.scrollY };
    requestAnimationFrame(() => {
        if (!selectionPopup.hidden) selectionPopup.classList.add('show');
    });
}

function showSelectionPopup(text, x, y) {
    prepareSelectionPopup(x, y, '划词翻译结果');
    // 显示加载状态（DOM API 避免 XSS）
    const loadingDiv = document.createElement('div');
    loadingDiv.className = 'yx-popup-loading';
    loadingDiv.textContent = '翻译中...';
    selectionPopup.appendChild(loadingDiv);

    positionSelectionPopup();

    // 调用翻译
    translateSelectedText(text, ++selectionRequestId);
    appendPopupClose(selectionPopup);
}

function hideSelectionPopup() {
    cancelRequests('selection');
    selectionTrigger?.remove();
    selectionTrigger = null;
    pendingSelection = null;
    paragraphTarget = null;
    clearTimeout(selectionPopupTimeout);
    selectionPopupTimeout = null;
    selectionRequestId++;
    refinementSession?.observer?.disconnect();
    refinementSession = null;
    if (selectionPopup) {
        selectionPopup.classList.remove('show');
        selectionPopup.hidden = true;
    }
}

// 渲染单个引擎翻译结果
function appendEngineResult(container, engineName, translatedText, error, originalText, sourceName) {
    const wrapper = document.createElement('div');
    wrapper.className = 'yx-popup-result';
    const label = document.createElement('div');
    label.className = 'yx-popup-engine-label';
    label.textContent = sourceName ? '实际来源：' + sourceName + (sourceName !== engineName ? '（所选：' + engineName + '）' : '') : engineName;
    wrapper.appendChild(label);
    const content = document.createElement('div');
    content.className = 'yx-result-text';
    if (error) {
        content.style.color = '#d93025';
        content.textContent = '翻译失败: ' + error;
    } else {
        content.textContent = translatedText;
    }
    wrapper.appendChild(content);
    if (!error && typeof translatedText === 'string') {
        const copy = document.createElement('button');
        copy.type = 'button';
        copy.textContent = '复制译文';
        copy.setAttribute('aria-label', '复制' + engineName + '译文');
        copy.addEventListener('click', async event => {
            if (!event.isTrusted) return;
            try {
                await navigator.clipboard.writeText(translatedText);
                copy.textContent = '已复制';
            } catch (e) {
                copy.textContent = '复制未获允许，请选中文字复制';
            }
            positionSelectionPopup();
        });
        wrapper.appendChild(copy);
        if (originalText) appendCorrectionEditor(wrapper, originalText, translatedText);
    }
    container.appendChild(wrapper);
    return wrapper;
}

// 仅展示本地固定提示，不把供应商正文或传输异常直接显示在网页上。
function translationProblem(code) {
    switch (code) {
        case 'limited': return '请求受限，请稍后重试';
        case 'timeout': return '请求超时，请稍后重试';
        case 'network': return '网络连接失败，请检查网络后重试';
        case 'unavailable': return '翻译服务暂不可用，请稍后重试或切换引擎';
        default: return '未取得译文，请重试';
    }
}

async function translateSelectedText(text, requestId) {
    if (!chrome.runtime?.id) return;
    let failure = '翻译失败，请重试';
    try {
        // 使用引擎对比翻译
        const response = await sendMessageWithRetry({
            type: 'TRANSLATE_COMPARE', text
        }, 2, () => requestId === selectionRequestId);

        if (requestId !== selectionRequestId) return;
        if (!response?.success) {
            if (response?.failureCode) failure = translationProblem(response.failureCode);
            throw new Error('翻译失败');
        }
        if (selectionPopup) {
            selectionPopup.textContent = '';
            const { primary, secondary } = response.results;

            // 主引擎结果
            appendEngineResult(selectionPopup, primary.engine, primary.text,
                primary.error ? translationProblem(primary.failureCode) : null, text, primary.sourceName);

            // 对比引擎结果（当前引擎非 google_free 时存在）
            if (secondary) {
                const divider = document.createElement('div');
                divider.className = 'yx-popup-divider';
                selectionPopup.appendChild(divider);
                appendEngineResult(selectionPopup, secondary.engine, secondary.text,
                    secondary.error ? translationProblem(secondary.failureCode) : null, text, secondary.sourceName);
            }

            // 原文
            if (primary.text !== text) {
                const origDiv = document.createElement('div');
                origDiv.className = 'yx-popup-original';
                origDiv.textContent = text;
                selectionPopup.appendChild(origDiv);
            }
            appendPopupClose(selectionPopup);
            positionSelectionPopup();
        }
    } catch (e) {
        if (selectionPopup && requestId === selectionRequestId) {
            selectionPopup.textContent = '';
            const errDiv = document.createElement('div');
            errDiv.className = 'yx-popup-result';
            errDiv.style.color = '#d93025';
            errDiv.textContent = failure;
            selectionPopup.appendChild(errDiv);
            appendPopupClose(selectionPopup);
            positionSelectionPopup();
        }
    }
}

function appendPopupClose(container, label = '关闭') {
    const close = document.createElement('button');
    close.type = 'button';
    close.textContent = label;
    close.addEventListener('click', hideSelectionPopup);
    container.appendChild(close);
    return close;
}

function appendCorrectionEditor(container, original, translated) {
    const edit = document.createElement('button');
    edit.type = 'button';
    edit.textContent = '纠错并记住术语';
    container.appendChild(edit);
    edit.addEventListener('click', e => {
        if (!e.isTrusted) return;
        if (container.querySelector?.('form')) return;
        const requestId = selectionRequestId;
        const form = document.createElement('form');
        const inputs = ['原文关键词', '需替换的旧译词', '正确译词'].map((labelText, i) => {
            const label = document.createElement('label');
            label.textContent = labelText;
            const input = document.createElement('input');
            input.type = 'text';
            input.required = true;
            input.maxLength = 200;
            input.value = i === 0 ? original.slice(0, 200) : i === 1 ? translated.slice(0, 200) : '';
            label.appendChild(input);
            form.appendChild(label);
            return input;
        });
        const notice = document.createElement('div');
        notice.className = 'yx-popup-original';
        notice.textContent = '仅用于中文译文的全局术语校对；保存到 Chrome 同步存储，会同步到 Google 账号。';
        form.appendChild(notice);
        const status = document.createElement('div');
        status.setAttribute('role', 'status');
        form.appendChild(status);
        const save = document.createElement('button');
        save.type = 'button';
        save.textContent = '确认保存并同步';
        form.appendChild(save);
        const cancel = document.createElement('button');
        cancel.type = 'button';
        cancel.textContent = '取消';
        cancel.addEventListener('click', () => { form.remove(); edit.hidden = false; positionSelectionPopup(); });
        form.appendChild(cancel);
        form.addEventListener('submit', e => e.preventDefault());
        save.addEventListener('click', async e => {
            if (!e.isTrusted) return;
            if (save.disabled || requestId !== selectionRequestId) return;
            const [keyword, badWord, goodWord] = inputs.map(input => input.value.trim());
            if ([keyword, badWord, goodWord].some(value => !value || value.length > 200)) {
                status.textContent = '请填写三项，每项最多200字';
                return;
            }
            save.disabled = true;
            cancel.disabled = true;
            status.textContent = '保存中…';
            try {
                const result = await sendMessageWithRetry({ type: 'SAVE_GLOSSARY_CORRECTION', keyword, badWord, goodWord });
                if (requestId !== selectionRequestId || !form.isConnected) return;
                if (!result?.success) throw new Error('save failed');
                status.textContent = '已保存。请在扩展弹窗点击「重新翻译」，让新术语生效（绕过旧缓存）。';
                save.hidden = true;
                cancel.textContent = '收起';
            } catch (error) {
                if (requestId !== selectionRequestId) return;
                status.textContent = '保存失败，请稍后重试；术语未确认保存';
            } finally {
                save.disabled = false;
                cancel.disabled = false;
                positionSelectionPopup();
            }
        });
        edit.hidden = true;
        container.appendChild(form);
        inputs[0].focus();
        positionSelectionPopup();
    });
}

function collectRefinementNodes(anchor) {
    const paragraph = anchor.parentNode?.closest?.('p,li,blockquote,h1,h2,h3,h4,h5,h6');
    const candidates = [];
    if (paragraph) {
        const walker = document.createTreeWalker(paragraph, NodeFilter.SHOW_TEXT);
        let node;
        while ((node = walker.nextNode())) candidates.push(node);
    } else candidates.push(anchor);
    let chars = 0;
    const nodes = [];
    for (const node of candidates) {
        const parent = node.parentNode;
        const source = currentSource(node);
        if (!isAllowedArea(parent) ||
            !isTextTranslatable(source, parent.tagName, parent.className, parent.isContentEditable)) continue;
        chars += source.length;
        if (chars > MAX_TRANSLATION_BATCH_CHARS) throw new Error('本段原文超过20000字，请选择较短段落');
        nodes.push({ node, parent, source, current: node.nodeValue, parts: splitTranslationText(source) });
    }
    if (!nodes.length) throw new Error('没有可精译的原文');
    return nodes;
}

function buildRefinementPreview(nodes, results) {
    return nodes.map(({ parts }) => parts.map(part => {
        const text = part.trim();
        if (!text) return part;
        if (!Object.hasOwn(results || {}, text) || typeof results[text] !== 'string' || !results[text].trim()) {
            throw new Error('精译未返回完整译文，已保留当前页面');
        }
        const [, prefix, , suffix] = part.match(/^(\s*)([\s\S]*?)(\s*)$/);
        return prefix + results[text].trim() + suffix;
    }).join(''));
}

function isRefinementCurrent(session) {
    const pending = session.observer?.takeRecords() || [];
    if (pending.some(record => record.type === 'childList' || session.nodes.some(item => item.node === record.target))) session.changed = true;
    return refinementSession === session && session.requestId === selectionRequestId &&
        session.generation === translationGeneration && !session.changed &&
        session.nodes.every(item => item.node.isConnected && item.node.nodeValue === item.current &&
            (!item.parent || (item.node.parentNode === item.parent && isAllowedArea(item.parent))));
}

async function showRefinementPopup(node, x, y) {
    hideOriginalTooltip();
    prepareSelectionPopup(x + window.scrollX, y + window.scrollY, '单段精译预览');
    const session = { requestId: selectionRequestId, generation: translationGeneration, nodes: [] };
    refinementSession = session;
    const title = document.createElement('div');
    title.className = 'yx-popup-engine-label';
    title.textContent = '单段精译 · 确认后才替换网页';
    selectionPopup.appendChild(title);
    const status = document.createElement('div');
    status.setAttribute('role', 'status');
    status.textContent = '正在读取已配置的 AI 引擎…';
    selectionPopup.appendChild(status);
    appendPopupClose(selectionPopup, '取消');
    positionSelectionPopup();
    try {
        session.nodes = collectRefinementNodes(node);
        if (typeof MutationObserver !== 'undefined') {
            session.observer = new MutationObserver(records => {
                if (records.some(record => record.type === 'childList' || session.nodes.some(item => item.node === record.target))) session.changed = true;
            });
            const root = node.parentNode?.closest?.('p,li,blockquote,h1,h2,h3,h4,h5,h6') || node;
            session.observer.observe(root, { subtree: true, childList: true, characterData: true });
        }
        const response = await sendMessageWithRetry({ type: 'GET_REFINEMENT_ENGINES' });
        if (!isRefinementCurrent(session)) {
            if (refinementSession === session) status.textContent = '页面内容已变化，请关闭后重新发起精译。';
            return;
        }
        if (!response?.success || !Array.isArray(response.engines)) throw new Error('无法读取精译引擎，请稍后重试');
        const engines = response.engines.filter(engine => engine.configured === true);
        if (!engines?.length) { status.textContent = '请先在扩展弹窗配置并保存一个 AI 引擎密钥，再回来精译。'; return; }
        const label = document.createElement('label');
        label.textContent = '精译引擎（原文将发送到该服务）';
        const select = document.createElement('select');
        for (const engine of engines) {
            const option = document.createElement('option');
            option.value = engine.id;
            option.textContent = engine.name;
            select.appendChild(option);
        }
        if (engines.some(engine => engine.id === response.selectedEngine)) select.value = response.selectedEngine;
        label.appendChild(select);
        selectionPopup.insertBefore(label, status);
        const preview = document.createElement('div');
        preview.className = 'yx-popup-result';
        selectionPopup.insertBefore(preview, status);
        const request = document.createElement('button');
        request.type = 'button';
        request.textContent = '生成精译预览';
        selectionPopup.insertBefore(request, status);
        const confirm = document.createElement('button');
        confirm.type = 'button';
        confirm.textContent = '确认替换本段';
        confirm.hidden = true;
        selectionPopup.insertBefore(confirm, status);
        let revision = 0;
        let translations;
        select.addEventListener('change', () => {
            revision++;
            translations = null;
            preview.textContent = '';
            confirm.hidden = true;
            request.disabled = false;
            status.textContent = '选择引擎后生成预览，页面暂不改变。';
        });
        request.addEventListener('click', async e => {
            if (!e.isTrusted || request.disabled) return;
            if (!isRefinementCurrent(session)) { status.textContent = '页面内容已变化，请关闭后重新发起精译。'; return; }
            const currentRevision = ++revision;
            const engine = select.value;
            request.disabled = true;
            confirm.hidden = true;
            translations = null;
            preview.textContent = '';
            status.textContent = '精译中…页面保持当前译文';
            try {
                if (isTranslating) throw new Error('整页翻译进行中，请稍后重试');
                if (!chrome.runtime?.id) throw new Error('扩展已更新，请刷新网页后重试');
                const settings = await chrome.storage.local.get(['target_lang']);
                const targetLang = settings.target_lang || 'zh-CN';
                if (currentRevision !== revision || refinementSession !== session) return;
                if (!isRefinementCurrent(session)) throw new Error('页面内容已变化，请关闭后重新精译');
                const texts = [...new Set(session.nodes.flatMap(item => item.parts.map(part => part.trim()).filter(Boolean)))];
                const results = Object.create(null);
                for (const chunk of chunkTranslationTexts(texts)) {
                    if (currentRevision !== revision || refinementSession !== session) return;
                    if (!isRefinementCurrent(session)) throw new Error('页面内容已变化，请关闭后重新精译');
                    const refined = await sendMessageWithRetry({ type: 'REFINE_TEXT', texts: chunk, targetLang, engine },
                        2, () => currentRevision === revision && isRefinementCurrent(session));
                    if (currentRevision !== revision || refinementSession !== session) return;
                    if (!isRefinementCurrent(session)) throw new Error('页面内容已变化，请关闭后重新精译');
                    if (!refined?.success || refined.engine !== engine || refined.targetLang !== targetLang) {
                        throw new Error(translationProblem(refined?.failureCode) + '，已保留原有译文');
                    }
                    Object.assign(results, refined.results);
                }
                translations = buildRefinementPreview(session.nodes, results);
                preview.textContent = translations.join('');
                status.textContent = '实际来源：' + translationSourceName(engine) + '；确认后按原节点替换本段';
                confirm.hidden = false;
            } catch (error) {
                if (refinementSession === session && currentRevision === revision) status.textContent = error.message;
            } finally {
                if (refinementSession === session && currentRevision === revision) { request.disabled = false; positionSelectionPopup(); }
            }
        });
        confirm.addEventListener('click', e => {
            if (!e.isTrusted) return;
            if (!translations || !isRefinementCurrent(session)) { status.textContent = '页面内容已变化，未替换，请关闭后重试。'; confirm.hidden = true; return; }
            session.observer?.disconnect();
            session.nodes.forEach((item, index) => {
                if (!originalTextMap.has(item.node)) originalTextMap.set(item.node, item.source);
                applyTextToNode(item.node, translations[index].trim());
            });
            hideSelectionPopup();
            showToast('已替换本段精译，可随时还原原文', 'success');
        });
        status.textContent = '选择引擎后生成预览，页面暂不改变。';
        select.focus();
        positionSelectionPopup();
    } catch (error) {
        if (refinementSession === session) { status.textContent = error.message || '无法读取精译配置'; positionSelectionPopup(); }
    }
}

function translationSourceName(engine) {
    return ({ google_free: 'Google 免费', google_cloud: 'Google Cloud', deepl: 'DeepL', baidu: '百度',
        openai: 'OpenAI', claude: 'Claude', deepseek: 'DeepSeek', minimax: 'MiniMax', glm: 'GLM',
        mymemory: 'MyMemory', local_cache: '本地缓存', unknown: '未知来源' })[engine] || '未知来源';
}

function summarizeTranslationSources(sources) {
    const counts = Object.create(null);
    for (const engine of sources.values()) counts[engine] = (counts[engine] || 0) + 1;
    return counts;
}

function automaticBlocked(settings) {
    const { hostname, protocol } = window.location;
    return isSensitiveHost(hostname, protocol) || sitePreferenceForHost(settings.site_preferences, hostname) === 'never';
}

function isChineseTarget(targetLang) {
    return typeof targetLang !== 'string' || /^zh(?:-|$)/i.test(targetLang);
}

// 输入框的选区在浏览器中可能指向外层文档，因此还要检查焦点、事件路径及选区内部。
const EDITABLE_SELECTOR = 'input, textarea, [role="textbox" i], [contenteditable]:not([contenteditable="false" i])';
function isPrivateSelectionTarget(element) {
    return element?.isContentEditable || element?.closest?.(EDITABLE_SELECTOR + ', [data-yx-ui]');
}

function readPageSelection(requestedText) {
    const selection = window.getSelection();
    if (!selection || selection.rangeCount !== 1 || selection.isCollapsed ||
        isPrivateSelectionTarget(document.activeElement)) return null;
    const text = selection.toString().trim();
    const outsideLimit = text.length < 2 || text.length > 500;
    if (outsideLimit && (!text || text !== requestedText)) return null;
    const range = selection.getRangeAt(0);
    const container = range.commonAncestorContainer;
    const parent = container.nodeType === Node.ELEMENT_NODE ? container : container.parentElement;
    if (!parent || isPrivateSelectionTarget(parent) || !isVisibleArea(parent)) return null;
    if (container.nodeType === Node.ELEMENT_NODE) {
        const visibility = new WeakMap();
        const walker = document.createTreeWalker(parent, NodeFilter.SHOW_ELEMENT, {
            acceptNode: element => range.intersectsNode(element) ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_REJECT
        });
        let element;
        while ((element = walker.nextNode())) {
            if (isPrivateSelectionTarget(element) || (!isVisibleArea(element, visibility) && element.textContent.trim())) return null;
        }
    }
    if (outsideLimit) {
        showToast('请选中 2–500 个字符再翻译', 'error');
        return null;
    }
    return { text, range };
}

function currentPendingSelection() {
    if (!pendingSelection) return null;
    const selected = readPageSelection();
    if (!selected || selected.text !== pendingSelection.text) return null;
    const range = selected.range;
    return range.startContainer === pendingSelection.start && range.startOffset === pendingSelection.from &&
        range.endContainer === pendingSelection.end && range.endOffset === pendingSelection.to ? selected : null;
}

function showSelectionTrigger(range, requestId) {
    injectSelectionPopupStyles();
    const bounds = range.getBoundingClientRect();
    const lines = Array.from(range.getClientRects());
    const rect = lines.at(-1) || bounds;
    const button = document.createElement('button');
    button.type = 'button';
    button.id = 'yx-selection-trigger';
    button.dataset.yxUi = '';
    button.textContent = '译';
    button.title = '翻译选中文字';
    button.setAttribute('aria-label', button.title);
    const center = (rect.top + rect.bottom) / 2;
    const caret = document.caretRangeFromPoint?.(rect.right + 30, center)?.getBoundingClientRect();
    const x = Math.max(6, Math.min(rect.right - 16, window.innerWidth - 38));
    const y = Math.max(6, Math.min(center - 16, window.innerHeight - 38));
    const choices = [[x, bounds.bottom + 6], [x, bounds.top - 38], [bounds.left - 40, y], [bounds.right + 8, y]];
    if (caret && caret.left <= rect.right + 3 && caret.top <= center && caret.bottom >= center) {
        choices.unshift([rect.right + 8, y]);
    }
    const [left, top] = choices.find(([l, t]) => l >= 6 && l + 38 <= window.innerWidth &&
        t >= 6 && t + 38 <= window.innerHeight && !lines.some(line =>
            l < line.right && l + 32 > line.left && t < line.bottom && t + 32 > line.top)) || [x, 6];
    button.style.left = left + 'px';
    button.style.top = top + 'px';
    button.addEventListener('mousedown', event => event.preventDefault());
    button.addEventListener('click', async event => {
        if (!event.isTrusted || button.disabled || button !== selectionTrigger || !chrome.runtime?.id) return;
        button.disabled = true;
        try {
            const settings = await chrome.storage.local.get(['selection_translate_mode', 'selection_translate_enabled', 'site_preferences']);
            if (requestId !== selectionRequestId) return;
            const current = currentPendingSelection();
            if (!button.isConnected || !current || resolveSelectionMode(settings) !== 'click' || automaticBlocked(settings)) {
                hideSelectionPopup();
                return;
            }
            const anchor = button.getBoundingClientRect();
            showSelectionPopup(current.text, anchor.left + window.scrollX, anchor.bottom + window.scrollY);
        } catch {
            if (requestId !== selectionRequestId) return;
            hideSelectionPopup();
            showToast('无法读取划词设置，请重试', 'error');
        }
    });
    selectionTrigger = button;
    document.body.appendChild(button);
}

const PARAGRAPH_STOP = 'ul,ol,hr,table,main,aside,header,footer,nav,form,button,select,[role="textbox"]';

function isParagraphBlock(element) {
    return element.matches('p,li,blockquote,h1,h2,h3,h4,h5,h6,dt,dd,td,th,figcaption,summary,[role="paragraph"],div,article,section') ||
        ['block', 'list-item', 'table-cell', 'flow-root', 'grid', 'flex'].includes(window.getComputedStyle(element).display);
}

function paragraphText(root, anchor, offset) {
    const visibility = new WeakMap();
    if (!root?.isConnected || !anchor || !root.contains(anchor) || !isAllowedArea(root, visibility)) return '';
    let source = '';
    let hit = -1;
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT | NodeFilter.SHOW_TEXT, {
        acceptNode(node) {
            if (node.nodeType === Node.TEXT_NODE) return NodeFilter.FILTER_ACCEPT;
            if (!isAllowedArea(node, visibility)) return NodeFilter.FILTER_REJECT;
            if (node.matches(PARAGRAPH_STOP) || isParagraphBlock(node)) {
                source += '\n\n';
                return NodeFilter.FILTER_REJECT;
            }
            return node.tagName === 'BR' ? NodeFilter.FILTER_ACCEPT : NodeFilter.FILTER_SKIP;
        }
    });
    let node;
    while ((node = walker.nextNode())) {
        if (node.nodeType !== Node.TEXT_NODE) {
            source += '\n';
            continue;
        }
        const text = currentSource(node);
        const preserve = /pre|break-spaces/.test(window.getComputedStyle(node.parentElement).whiteSpace);
        if (node === anchor) {
            if (preserve && text !== node.nodeValue && paragraphAt(text, -1) === '') return '';
            hit = source.length + (preserve ? Math.min(offset, text.length) : 0);
        }
        source += preserve ? text : text.replace(/[ \t\r\n\f]+/g, ' ');
        if (hit >= 0 && source.length - hit > MAX_TRANSLATION_BATCH_CHARS) break;
    }
    return paragraphAt(source, hit);
}

function paragraphAt(source, hit) {
    const boundary = /(?:\r\n|\r(?!\n)|[\n\u2028])(?:[ \t]*(?:\r\n|\r(?!\n)|[\n\u2028]))+|\u2029/g;
    let start = 0;
    let end = source.length;
    if (hit < 0) {
        const only = source.trim();
        if (boundary.test(only)) return '';
        return only.length > MAX_TRANSLATION_BATCH_CHARS ? null : only;
    }
    for (const match of source.matchAll(boundary)) {
        if (hit <= match.index) {
            end = match.index;
            break;
        }
        start = match.index + match[0].length;
        if (hit < start) return '';
    }
    const paragraph = source.slice(start, end).trim();
    return paragraph.length > MAX_TRANSLATION_BATCH_CHARS ? null : paragraph;
}

function rememberParagraph(event) {
    paragraphTarget = null;
    if (!chrome.runtime?.id || !event.isTrusted || event.composedPath().some(isPrivateSelectionTarget)) return;
    const target = event.target;
    if (!target?.closest || target.closest('button,select,[role="textbox"]') || !isAllowedArea(target)) return;
    let root = target;
    while (root && !root.matches(PARAGRAPH_STOP) && !isParagraphBlock(root)) root = root.parentElement;
    if (!root || root === document.body || root === document.documentElement || root.matches(PARAGRAPH_STOP)) return;
    const range = document.caretRangeFromPoint?.(event.clientX, event.clientY);
    const hit = range?.startContainer;
    const anchor = hit?.nodeType === Node.TEXT_NODE && target.contains(hit) ? hit : target;
    const offset = anchor === hit ? range.startOffset : 0;
    paragraphTarget = {
        root: new WeakRef(root), anchor: new WeakRef(anchor), offset, text: paragraphText(root, anchor, offset),
        x: event.clientX, y: event.clientY, time: Date.now()
    };
}

async function translateParagraph() {
    const target = paragraphTarget;
    paragraphTarget = null;
    const root = target?.root.deref();
    if (!root || Date.now() - target.time > 60000 || target.text === '') {
        showToast('请在要翻译的正文段落上点击右键', 'error');
        return;
    }
    if (target.text === null) {
        showToast('本段超过 20000 个字符，请选择较短段落', 'error');
        return;
    }
    const bounds = root.getBoundingClientRect();
    const y = bounds.bottom + 140 < window.innerHeight ? bounds.bottom : target.y;
    prepareSelectionPopup(target.x + window.scrollX, y + window.scrollY, '本段翻译');
    const requestId = selectionRequestId;
    const status = document.createElement('div');
    status.className = 'yx-popup-loading';
    status.setAttribute('role', 'status');
    status.textContent = '正在翻译本段…';
    selectionPopup.appendChild(status);
    appendPopupClose(selectionPopup);
    positionSelectionPopup();
    const current = () => requestId === selectionRequestId && paragraphText(root, target.anchor.deref(), target.offset) === target.text;
    let failure = '本段翻译失败，请重试';
    try {
        const settings = await chrome.storage.local.get(['target_lang', 'translate_engine']);
        const parts = splitTranslationText(target.text);
        const texts = [...new Set(parts.map(part => part.trim()).filter(Boolean))];
        const response = await sendMessageWithRetry({
            type: 'TRANSLATE_TEXT_BATCH', texts,
            targetLang: settings.target_lang || 'zh-CN', engine: settings.translate_engine || 'google_free'
        }, 2, current, 'selection');
        if (requestId !== selectionRequestId) return;
        if (!current()) {
            failure = '段落内容已变化，请重新右键翻译';
            throw new Error(failure);
        }
        if (!response?.success) {
            failure = translationProblem(response?.failureCode);
            throw new Error(failure);
        }
        failure = '未取得完整译文，请重新右键翻译';
        const [translation] = buildRefinementPreview([{ parts }], response.results);
        const sources = new Set(texts.map(text => translationSourceName(response.sources?.[text])));
        selectionPopup.textContent = '';
        const card = appendEngineResult(selectionPopup, '本段翻译 · ' + [...sources].join('、'), translation);
        card.classList.add('yx-paragraph-card');
        appendPopupClose(card);
    } catch {
        if (requestId !== selectionRequestId) return;
        status.className = 'yx-popup-result';
        status.textContent = failure;
    }
    positionSelectionPopup();
}

function initSelectionTranslate() {
    document.addEventListener('contextmenu', rememberParagraph, true);
    document.addEventListener('mouseup', (e) => {
        if (!chrome.runtime?.id || !e.isTrusted || e.button !== 0 ||
            e.composedPath().some(isPrivateSelectionTarget)) return;
        hideSelectionPopup();
        if (isSensitiveHost(window.location.hostname, window.location.protocol)) return;
        const selected = readPageSelection();
        if (!selected) return;
        const { startContainer: start, startOffset: from, endContainer: end, endOffset: to } = selected.range;
        pendingSelection = { text: selected.text, start, from, end, to };
        const requestId = selectionRequestId;
        selectionPopupTimeout = setTimeout(async () => {
            if (!chrome.runtime?.id || requestId !== selectionRequestId) return;
            try {
                const settings = await chrome.storage.local.get(['selection_translate_mode', 'selection_translate_enabled', 'site_preferences', 'target_lang']);
                if (requestId !== selectionRequestId) return;
                const mode = resolveSelectionMode(settings);
                if (!shouldHandleSelectionMouseup(e, mode !== 'off', automaticBlocked(settings))) return;
                const current = currentPendingSelection();
                if (!current) return;
                if (mode === 'click') return showSelectionTrigger(current.range, requestId);
                if (isChineseTarget(settings.target_lang) && /^[\u4e00-\u9fa5\u3000-\u303f\uff00-\uffef]+$/.test(current.text)) return;
                const rect = current.range.getBoundingClientRect();
                showSelectionPopup(current.text, rect.left + window.scrollX, rect.bottom + window.scrollY);
            } catch {
                // 设置或选区读取失败时不自动发送。
            } finally {
                if (requestId === selectionRequestId && !selectionTrigger) pendingSelection = null;
            }
        }, 200);
    });

    document.addEventListener('selectionchange', () => {
        if (pendingSelection && !currentPendingSelection()) hideSelectionPopup();
    });
    document.addEventListener('copy', () => {
        if (pendingSelection) hideSelectionPopup();
    }, true);

    // 点击其他地方隐藏气泡
    document.addEventListener('mousedown', (e) => {
        if (e.target !== selectionTrigger && !selectionPopup?.contains(e.target)) {
            hideSelectionPopup();
        }
    });

    // 滚动时隐藏气泡
    document.addEventListener('scroll', (e) => {
        if (!selectionPopup?.contains(e.target)) hideSelectionPopup();
    }, true);
    document.addEventListener('keydown', e => {
        if (e.key === 'Escape') { hideSelectionPopup(); hideOriginalTooltip(); }
    });
}

// Toast UI Implementation
function injectToastStyles() {
    if (document.getElementById('yx-clean-translate-toast-style')) return;
    injectSharedStyles();
    const style = document.createElement('style');
    style.id = 'yx-clean-translate-toast-style';
    style.textContent = `
      #yx-toast-container {
        position: fixed;
        bottom: 24px;
        right: 24px;
        z-index: 2147483647;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
        pointer-events: none;
        transition: opacity 0.3s ease, transform 0.3s ease;
        opacity: 0;
        transform: translateY(20px);
      }
      #yx-toast-container.show {
        opacity: 1;
        transform: translateY(0);
      }
      .yx-toast-message {
        background: rgba(32, 33, 36, 0.9);
        color: white;
        padding: 12px 18px;
        border-radius: 8px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 13px;
        font-weight: 500;
        backdrop-filter: blur(4px);
        letter-spacing: 0.3px;
      }
      .yx-toast-icon {
        width: 14px;
        height: 14px;
        border: 2px solid rgba(255,255,255,0.3);
        border-top: 2px solid white;
        border-radius: 50%;
        animation: yx-spin 1s linear infinite;
      }
      .yx-toast-icon.success {
        border: none;
        animation: none;
        background: none;
        width: auto;
        height: auto;
        color: #81c995;
        font-size: 16px;
      }
      .yx-toast-icon.error {
        border: none;
        animation: none;
        background: none;
        width: auto;
        height: auto;
        color: #f28b82;
        font-size: 16px;
      }
    `;
    (document.head || document.documentElement).appendChild(style);
}

function showToast(message, type = 'loading') {
    if (!document.body) return;
    injectToastStyles();
    let container = document.getElementById('yx-toast-container');

    if (!container) {
        container = document.createElement('div');
        container.id = 'yx-toast-container';
        container.dataset.yxUi = '';
        document.body.appendChild(container);
    }

    // 使用 DOM API 构建，避免 XSS
    container.textContent = '';
    const msgDiv = document.createElement('div');
    msgDiv.className = 'yx-toast-message';
    if (type === 'success') {
        const icon = document.createElement('div');
        icon.className = 'yx-toast-icon success';
        icon.textContent = '\u2713';
        msgDiv.appendChild(icon);
    } else if (type === 'restore') {
        const icon = document.createElement('div');
        icon.className = 'yx-toast-icon success';
        icon.textContent = '\u21BA';
        msgDiv.appendChild(icon);
    } else if (type === 'error') {
        const icon = document.createElement('div');
        icon.className = 'yx-toast-icon error';
        icon.textContent = '\u2715';
        msgDiv.appendChild(icon);
    } else {
        const icon = document.createElement('div');
        icon.className = 'yx-toast-icon';
        msgDiv.appendChild(icon);
    }
    const span = document.createElement('span');
    span.textContent = message;
    msgDiv.appendChild(span);
    container.appendChild(msgDiv);

    const generation = translationGeneration;
    requestAnimationFrame(() => {
        if (generation === translationGeneration && container.contains(msgDiv)) container.classList.add('show');
    });

    if (type !== 'loading') {
        setTimeout(() => {
            if (container.contains(msgDiv)) container.classList.remove('show');
        }, 3000);
    }
}

// 取消时同步终止本地重试和后台排队、退避中的网络请求。
const pageId = globalThis.crypto?.getRandomValues(new Uint8Array(16))
    .reduce((id, value) => id + value.toString(16).padStart(2, '0'), '');
let nextJobId = 0;
const pendingRequests = new Map();

function cancelRequests(scope) {
    for (const [jobId, pendingScope] of pendingRequests) {
        if (scope !== pendingScope) continue;
        pendingRequests.delete(jobId);
        sendMessageWithRetry({ type: 'CANCEL_TRANSLATION', jobId, pageId }, 0).catch(() => {});
    }
}

async function sendMessageWithRetry(message, maxRetries = 2, isCurrent = null, batchScope = 'page') {
    const scope = message.type === 'TRANSLATE_TEXT_BATCH' ? batchScope :
        ['TRANSLATE_COMPARE', 'REFINE_TEXT'].includes(message.type) ? 'selection' : null;
    if (!scope) return sendWithRetry(message, maxRetries, isCurrent);
    const jobId = ++nextJobId;
    pendingRequests.set(jobId, scope);
    try {
        return await sendWithRetry({ ...message, jobId, pageId }, maxRetries,
            () => pendingRequests.has(jobId) && (!isCurrent || isCurrent()));
    } finally {
        pendingRequests.delete(jobId);
    }
}

// 后台重启时短暂重试，重新发送前必须仍属于当前任务。
async function sendWithRetry(message, maxRetries, isCurrent) {
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
        try {
            if (!chrome.runtime?.id) {
                throw new Error('Extension context invalidated');
            }
            if (isCurrent && !isCurrent()) return;
            const response = await chrome.runtime.sendMessage(message);
            return response;
        } catch (e) {
            const msg = e.message || '';
            const isDisconnected = msg.includes('Extension context invalidated') ||
                                   msg.includes('Could not establish connection') ||
                                   msg.includes('Receiving end does not exist') ||
                                   msg.includes('message port closed');
            if (isDisconnected && attempt < maxRetries) {
                // Service Worker 可能被终止了，等待后重试（发消息会唤醒 SW）
                await new Promise(r => setTimeout(r, 500 * (attempt + 1)));
                continue;
            }
            throw e;
        }
    }
}

// 状态管理
let isTranslated = false;
let isTranslating = false; // 翻译锁，防止并发执行
// 翻译代际令牌：还原 / 切换语言时自增，使在途的旧翻译响应回写失效（防 stale 结果覆盖已还原内容）
let translationGeneration = 0;
let observer = null;
let mutationDebounceTimer = null; // 防抖计时器
let cacheSaveTimer = null; // 缓存保存防抖计时器
let pendingCacheUpdates = {}; // 待保存的缓存更新
let dynamicTranslationBudgetStartedAt = 0;
let dynamicTranslationBudgetChars = 0;
let originalTextMap = new WeakMap();
let renderedTextMap = new WeakMap(); // 插件最后一次写入的完整内容，含空白和双语排版
let translatedTextMap = new WeakMap(); // 独立保存译文，双语开关只重绘，不请求网络
const translationCache = new Map();    // 内存缓存: String -> String（使用 LRU 策略）
const MAX_PENDING_NODES = 100; // MutationObserver 最大待处理节点数

function resolveTranslateMode(mode, legacyEnabled) {
    if (mode === 'auto_all' || mode === 'whitelist' || mode === 'manual') return mode;
    return mode === undefined && legacyEnabled === true ? 'auto_all' : 'manual';
}

function shouldHandleSelectionMouseup(event, enabled, sensitive) {
    return event?.isTrusted === true && enabled === true && sensitive === false;
}

function resetDynamicTranslationBudget() {
    dynamicTranslationBudgetStartedAt = 0;
    dynamicTranslationBudgetChars = 0;
}

function consumeDynamicTranslationBudget(chars, now = Date.now()) {
    if (!Number.isFinite(chars) || chars < 0) return false;
    if (!dynamicTranslationBudgetStartedAt ||
        now - dynamicTranslationBudgetStartedAt >= DYNAMIC_TRANSLATION_BUDGET_WINDOW_MS) {
        dynamicTranslationBudgetStartedAt = now;
        dynamicTranslationBudgetChars = 0;
    }
    if (dynamicTranslationBudgetChars + chars > MAX_DYNAMIC_TRANSLATION_CHARS_PER_WINDOW) {
        return false;
    }
    dynamicTranslationBudgetChars += chars;
    return true;
}

function chunkTranslationTexts(texts) {
    const chunks = [];
    let chunk = [];
    let chars = 0;
    for (const text of texts) {
        if (typeof text !== 'string' || !text.trim() || text.length > MAX_TRANSLATION_TEXT_CHARS) continue;
        if (chunk.length >= MAX_TRANSLATION_BATCH_ITEMS ||
            (chunk.length > 0 && chars + text.length > MAX_TRANSLATION_BATCH_CHARS)) {
            chunks.push(chunk);
            chunk = [];
            chars = 0;
        }
        chunk.push(text);
        chars += text.length;
    }
    if (chunk.length > 0) chunks.push(chunk);
    return chunks;
}

// 翻译 document.title
let titleSnapshot = null;

// 只跟踪实际写过的文本和属性。即使节点暂时离开页面，仍可还原，且不会阻止回收。
let originalAttrMap = new WeakMap();
let translatedRefs = [];
let trackedNodes = new WeakSet();
const COMPACT_INTERVAL = 5000;
let nextCompaction = COMPACT_INTERVAL;

function recordTranslatedNode(node) {
    if (trackedNodes.has(node)) return;
    trackedNodes.add(node);
    translatedRefs.push(new WeakRef(node));
    if (translatedRefs.length >= nextCompaction) {
        translatedRefs = translatedRefs.filter(ref => ref.deref() !== undefined);
        nextCompaction = translatedRefs.length + COMPACT_INTERVAL;
    }
}

function currentSource(node) {
    if (renderedTextMap.has(node) && renderedTextMap.get(node) !== node.nodeValue) {
        // 网页复用了同一个节点，新文本成为新的原文。
        originalTextMap.delete(node);
        renderedTextMap.delete(node);
        translatedTextMap.delete(node);
    }
    return originalTextMap.get(node) ?? node.nodeValue;
}

// 翻译统计
const translateStats = { totalTranslated: 0, cacheHits: 0, apiCalls: 0 };

// 双语对照模式
let bilingualMode = false;
let bilingualRevision = 0;

let pageOutcome = null;
let retryCacheBypass = new Set(); // 强制重译失败后，重试不能拿旧缓存冒充成功
let pageRetryState = null; // 仅保留未完成整页任务的成功结果，备用译文不混入引擎缓存
let pageRetryRevision = 0; // 清缓存后，在途任务不得恢复旧的重试暂存

// 与后台持久化的清除次数同步，防止其他标签页继续使用清除前的缓存。
let cacheGeneration = 0;

// LRU 缓存辅助函数：访问时移动到末尾
function cacheGet(key) {
    if (translationCache.has(key)) {
        const value = translationCache.get(key);
        // 移动到末尾以标记为最近使用
        translationCache.delete(key);
        translationCache.set(key, value);
        return value;
    }
    return undefined;
}

// LRU 缓存辅助函数：添加时检查大小限制
function cacheSet(key, value) {
    // 如果已存在，先删除（以便移动到末尾）
    if (translationCache.has(key)) {
        translationCache.delete(key);
    }
    translationCache.set(key, value);
    // 超出限制时删除最旧的条目
    if (translationCache.size > MAX_CACHE_SIZE) {
        const firstKey = translationCache.keys().next().value;
        translationCache.delete(firstKey);
    }
}

// Elements to ignore
const IGNORED_TAGS = new Set([
    'SCRIPT', 'STYLE', 'NOSCRIPT', 'TEXTAREA', 'INPUT', 'PRE', 'CODE',
    'KBD', 'SAMP', 'VAR', 'IFRAME', 'IMG', 'SVG', 'PATH', 'METADATA'
]);

// 纯文本可翻译判定（无 DOM 依赖，便于测试）。参数：文本、父标签名、父 class 字符串、是否可编辑
function isTextTranslatable(text, parentTagName, parentClassName, isEditable) {
    if (IGNORED_TAGS.has(parentTagName)) return false;
    if (isEditable) return false;

    // Check parent classes for icon indicators
    if (parentClassName && typeof parentClassName === 'string') {
        const cls = parentClassName.toLowerCase();
        if (cls.includes('material-icons') || cls.includes('material-symbols') ||
            cls.includes('fa-') || cls.includes('icon') || cls.includes('glyph')) {
            return false;
        }
    }

    const trimmed = (text || '').trim();
    if (trimmed.length < MIN_TEXT_LENGTH) return false;

    if (/^\d+$/.test(trimmed)) return false;
    if (/^[^\p{L}]+$/u.test(trimmed)) return false;
    // JSON-like or Caps-constants
    if (/^\{.*\}$/.test(trimmed) || /^[A-Z0-9_]+$/.test(trimmed)) return false;

    // Ignore snake_case strings often used for ligatures (e.g. keyboard_arrow_down)
    if (/^[a-z0-9]+(_[a-z0-9]+)+$/.test(trimmed)) return false;

    return true;
}

// 同一轮遍历复用祖先的判断；每次异步返回后重新判断，避免使用已经过时的可见性。
function isVisibleArea(element, memo = new WeakMap()) {
    if (!element || element.isConnected === false) return false;
    if (memo.has(element)) return memo.get(element);
    for (let closed = element.closest?.('details:not([open])'); closed;
        closed = closed.parentElement?.closest('details:not([open])')) {
        if (!closed.querySelector(':scope > summary')?.contains(element)) return false;
    }
    const path = [];
    let visible = true;
    for (let el = element; el; el = el.parentElement) {
        if (memo.has(el)) { visible = memo.get(el); break; }
        path.push(el);
        if (el.hidden || el.getAttribute?.('aria-hidden') === 'true') {
            visible = false;
            break;
        }
        const style = window.getComputedStyle?.(el);
        if (style && (style.display === 'none' || style.visibility === 'hidden' || style.visibility === 'collapse' ||
            style.contentVisibility === 'hidden' || style.opacity === '0')) {
            visible = false;
            break;
        }
    }
    for (const el of path) {
        if (el.tagName === 'DETAILS' && !el.open && el !== element) continue;
        memo.set(el, visible);
    }
    return visible;
}

const IGNORED_SELECTOR = Array.from(IGNORED_TAGS, tag => tag.toLowerCase()).join(',') +
    ',[data-yx-ui],' + EDITABLE_SELECTOR;

function isAllowedArea(element, memo) {
    return !!element && !element.isContentEditable && !element.closest?.(IGNORED_SELECTOR) &&
        isVisibleArea(element, memo);
}

function isTranslatable(node, memo) {
    const parent = node.parentNode;
    return !!parent && isTextTranslatable(currentSource(node), parent.tagName, parent.className, parent.isContentEditable) &&
        isAllowedArea(parent, memo);
}

function getTextNodes(root = document.body, memo = new WeakMap()) {
    if (root.nodeType === Node.TEXT_NODE) return isTranslatable(root, memo) ? [root] : [];
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const nodes = [];
    let node;
    while ((node = walker.nextNode())) {
        if (isTranslatable(node, memo)) nodes.push(node);
    }
    return nodes;
}

function getTranslatableAttrs(root = document.body, targetLang = 'zh-CN', memo = new WeakMap()) {
    const results = [];
    if (root.nodeType === Node.TEXT_NODE) return results;
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_ELEMENT);
    for (let el = walker.currentNode; el; el = walker.nextNode()) {
        for (const attr of TRANSLATABLE_ATTRS) {
            const current = el.getAttribute(attr);
            if (!current) continue;
            const saved = originalAttrMap.get(el)?.[attr];
            const original = saved?.rendered === current ? saved.original : current;
            const text = original.trim();
            if (text.length < MIN_TEXT_LENGTH || !/\p{L}/u.test(text)) continue;
            if (isChineseTarget(targetLang) && /^[\u4e00-\u9fa5]+$/.test(text)) continue;
            if (isAllowedArea(el, memo)) results.push({ element: el, attr, text, current, original });
        }
    }
    return results;
}

// 新命名空间不读取旧的无语言/引擎缓存；旧记录保留，仍按现有 TTL 淘汰。
function translationCacheKey(text, targetLang, engine) {
    // 旧版多行译文可能仅保存了首行，保留单行缓存并避开旧的多行结果。
    const version = /[\r\n\u2028\u2029]/.test(text) ? 3 : 2;
    return JSON.stringify([version, targetLang, engine, text]);
}

function splitTranslationText(text) {
    // 超大单节点不无限拆包；明确计为失败，后台单条/单批/每分钟限额继续生效。
    if (text.length > 250000) return [];
    const parts = [];
    let start = 0;
    while (start < text.length) {
        let end = Math.min(start + MAX_TRANSLATION_TEXT_CHARS, text.length);
        if (end < text.length) {
            const slice = text.slice(start, end);
            const sentence = [...slice.matchAll(/[.!?](?:\s+|$)|[。！？]\s*/g)].at(-1);
            const last = sentence && sentence.index + sentence[0].length >= slice.length / 2
                ? sentence : [...slice.matchAll(/\s+/g)].at(-1);
            if (last && last.index + last[0].length >= slice.length / 2) end = start + last.index + last[0].length;
            if (/[\uD800-\uDBFF]/.test(text[end - 1])) end--;
        }
        parts.push(text.slice(start, end));
        start = end;
    }
    return parts;
}

async function loadCacheEntries(texts, targetLang, engine, revision, generation) {
    const hits = new Map();
    for (const chunk of chunkTranslationTexts(texts)) {
        if (!chrome.runtime?.id || generation !== translationGeneration || revision !== pageRetryRevision) break;
        try {
            const response = await sendMessageWithRetry({ type: 'CACHE_GET_BATCH', texts: chunk, targetLang, engine });
            if (!response?.success || revision !== pageRetryRevision || generation !== translationGeneration) break;
            for (const text of chunk) {
                const value = response.results?.[text];
                if (typeof value !== 'string' || !value.trim()) continue;
                cacheSet(translationCacheKey(text, targetLang, engine), value);
                hits.set(text, value);
            }
        } catch {
            // 本地缓存不可用时仍可进行正常翻译。
            break;
        }
    }
    return hits;
}

// 缓存保存（带防抖，合并多次调用，写入 background IndexedDB）
function saveCache(newTranslations) {
    if (!chrome.runtime?.id) return;

    // 先更新内存缓存
    for (const [k, v] of Object.entries(newTranslations)) {
        cacheSet(k, v);
        pendingCacheUpdates[k] = v;
    }

    if (Object.keys(newTranslations).length === 0) return;
    const generation = cacheGeneration;
    // 防抖：500ms 内的多次保存合并为一次
    if (cacheSaveTimer) {
        clearTimeout(cacheSaveTimer);
    }

    cacheSaveTimer = setTimeout(() => {
        if (!chrome.runtime?.id || generation !== cacheGeneration) return;
        cacheSaveTimer = null;
        const updates = { ...pendingCacheUpdates };
        pendingCacheUpdates = {};
        // 发消息到 background 写入 IndexedDB
        sendMessageWithRetry({
            type: 'CACHE_PUT_BATCH', generation,
            entries: updates
        }).catch(e => console.warn('YX翻译: 缓存保存失败', e));
    }, 500);
}

// 后台负责清空持久层，当前页面只处理本地状态，避免循环广播。
function clearCache() {
    clearTimeout(cacheSaveTimer);
    cacheSaveTimer = null;
    pendingCacheUpdates = {};
    translationCache.clear();
    pageRetryState = null;
    retryCacheBypass.clear();
    pageRetryRevision++;
}

function syncCacheGeneration(value) {
    if (!Number.isSafeInteger(value) || value <= cacheGeneration) return;
    cacheGeneration = value;
    clearCache();
}

function stopDynamicTranslation() {
    cancelRequests('page');
    clearTimeout(mutationDebounceTimer);
    mutationDebounceTimer = null;
    observer?.disconnect();
    observer = null;
    viewportObserver?.disconnect();
    viewportObserver = null;
}

function restoreOriginal(silent = false) {
    hideSelectionPopup();
    // 作废所有在途翻译：之后回来的 chunk 响应会因代际不符被丢弃，不会覆盖已还原内容
    translationGeneration++;
    if (!silent) showToast('正在还原原文...', 'loading');
    else document.getElementById('yx-toast-container')?.classList.remove('show');
    hideProgressBar();
    hideOriginalTooltip();
    stopDynamicTranslation();
    autoTranslateTriggered = true;
    automaticSession = null;
    resetDynamicTranslationBudget();

    // 不重新按译文筛选节点。网页自行更新的内容保留原样，不能把新状态退回旧快照。
    for (const ref of translatedRefs) {
        const node = ref.deref();
        if (!node) continue;
        if (renderedTextMap.has(node) && node.nodeValue === renderedTextMap.get(node)) {
            node.nodeValue = originalTextMap.get(node);
        }
        const stored = originalAttrMap.get(node);
        if (!stored) continue;
        for (const [attr, snapshot] of Object.entries(stored)) {
            if (node.getAttribute(attr) === snapshot.rendered) node.setAttribute(attr, snapshot.original);
        }
    }
    if (titleSnapshot && document.title === titleSnapshot.rendered) document.title = titleSnapshot.original;
    titleSnapshot = null;
    translatedRefs = [];
    trackedNodes = new WeakSet();
    nextCompaction = COMPACT_INTERVAL;
    renderedTextMap = new WeakMap();
    originalTextMap = new WeakMap();
    originalAttrMap = new WeakMap();

    isTranslated = false;
    isTranslating = false;
    pageOutcome = null;
    pageRetryState = null;
    retryCacheBypass.clear();
    translatedTextMap = new WeakMap();
    if (!silent) showToast('已还原原文', 'restore');
}

async function performTranslation(root = document.body, isDynamic = false, force = false, automatic = false) {
    const ownsPageLock = root === document.body;
    // 防止并发执行（但允许子树翻译）
    if (isTranslating && ownsPageLock) {
        console.log('YX翻译: 翻译正在进行中，跳过重复请求');
        return { cancelled: true };
    }

    if (ownsPageLock) {
        isTranslating = true;
    }

    // 每次翻译用独立的命中 key 集合：多条翻译链（整页 + 视口子树）并发时互不清空
    const touchedKeys = new Set();
    const generation = translationGeneration;
    try {
        const result = await _doTranslation(root, touchedKeys, isDynamic, force, automatic);
        if (ownsPageLock && generation === translationGeneration && root !== document.body && !result.cancelled) {
            stopDynamicTranslation();
            return { failed: 1, completed: 0, failureReason: '网页内容已更新，请重试' };
        }
        return result;
    } finally {
        if (ownsPageLock && generation === translationGeneration) {
            isTranslating = false;
        }
        // 兜底：异常退出时也要把已收集的 touch keys 发出去（_doTranslation 内已 flush 则此处为空操作）
        flushCacheTouches(touchedKeys);
    }
}

// 把传入的 cache 命中 key 集合异步发到 background 更新 lastAccess；不 await，失败忽略
function flushCacheTouches(keysSet) {
    if (!keysSet || keysSet.size === 0 || !chrome.runtime?.id) return;
    const keys = Array.from(keysSet);
    keysSet.clear();
    sendMessageWithRetry({ type: 'CACHE_TOUCH', keys })
        .catch(() => { /* 忽略 touch 失败 */ });
}

async function _doTranslation(root = document.body, touchedKeys = new Set(), isDynamic = false, force = false, automatic = false) {
    const myGen = translationGeneration;
    const displayRevision = bilingualRevision;
    if (!chrome.runtime?.id) return { cancelled: true };
    const settings = await chrome.storage.local.get(['target_lang', 'translate_engine', 'bilingual_mode',
        'cache_generation', 'site_preferences', ...AUTO_SETTING_KEYS]);
    if (myGen !== translationGeneration || (isDynamic && automaticBlocked(settings)) ||
        (automatic && !canAutoTranslate(settings))) return { cancelled: true };
    syncCacheGeneration(settings.cache_generation);
    const retryRevision = pageRetryRevision;
    const targetLang = settings.target_lang || 'zh-CN';
    const engine = settings.translate_engine || 'google_free';
    if (displayRevision === bilingualRevision) bilingualMode = settings.bilingual_mode === true;

    const textNodeMap = new Map();
    const add = (text, item) => {
        if (!text.trim()) return;
        if (!textNodeMap.has(text)) textNodeMap.set(text, []);
        textNodeMap.get(text).push(item);
    };
    const isFullPage = !isDynamic && (root === document.body || root === document.documentElement);
    if (isFullPage && automatic) automaticSession = settings;
    if (isFullPage && typeof MutationObserver !== 'undefined' && !automaticBlocked(settings)) {
        // 先开始收集变化，避免首批网络请求期间插入的内容丢失。
        enableAutoTranslate();
    }
    const visibility = new WeakMap();
    const snapshots = new Map();
    for (const subtree of Array.isArray(root) ? root : [root]) {
        for (const node of getTextNodes(subtree, visibility)) {
            if (snapshots.has(node) || (isDynamic && renderedTextMap.get(node) === node.nodeValue)) continue;
            const original = currentSource(node);
            snapshots.set(node, { original, current: node.nodeValue, parent: node.parentNode, translation: translatedTextMap.get(node) });
            add(original.trim(), node);
        }
        for (const item of getTranslatableAttrs(subtree, targetLang, visibility)) {
            if (isDynamic && originalAttrMap.get(item.element)?.[item.attr]?.rendered === item.current) continue;
            add(item.text, { __isAttr: true, ...item });
        }
    }
    if (isFullPage) {
        const current = document.title;
        const original = titleSnapshot?.rendered === current ? titleSnapshot.original : current;
        if (original.trim().length >= MIN_TEXT_LENGTH) add(original.trim(), { __isTitle: true, current, original });
    }

    const plans = new Map();
    const retry = isFullPage && !force && pageRetryState?.targetLang === targetLang && pageRetryState.engine === engine
        ? pageRetryState : null;
    if (isFullPage) pageRetryState = null;
    const received = new Map();
    const receivedSources = new Map();
    const retryResults = new Map();
    const missing = new Set();
    if (force) retryCacheBypass.clear();
    const keyFor = text => translationCacheKey(text, targetLang, engine);
    for (const source of textNodeMap.keys()) {
        const parts = splitTranslationText(source);
        plans.set(source, parts);
        for (const part of parts) {
            const text = part.trim();
            if (!text) continue;
            if (retry?.results.has(text)) {
                received.set(text, retry.results.get(text));
                receivedSources.set(text, retry.sources?.get(text) || 'unknown');
                retryResults.set(text, retry.results.get(text));
                continue;
            }
            const key = keyFor(text);
            if (force) retryCacheBypass.add(key);
            const cached = retryCacheBypass.has(key) ? undefined : cacheGet(key);
            if (cached !== undefined) {
                received.set(text, cached);
                receivedSources.set(text, 'local_cache');
                touchedKeys.add(key);
            } else {
                missing.add(text);
            }
        }
    }

    if (missing.size && !force) {
        const lookup = [...missing].filter(text => !retryCacheBypass.has(keyFor(text)));
        const hits = await loadCacheEntries(lookup, targetLang, engine, retryRevision, myGen);
        if (myGen !== translationGeneration) return { cancelled: true };
        if (retryRevision === pageRetryRevision) {
            for (const [text, value] of hits) {
                missing.delete(text);
                received.set(text, value);
                receivedSources.set(text, 'local_cache');
                touchedKeys.add(keyFor(text));
            }
        }
    }

    // 保留片段到原文的映射，在等待缓存、限流重试后复核网页是否还允许发送。
    const owners = new Map();
    for (const [source, parts] of plans) {
        const needed = new Set(parts.map(part => part.trim()).filter(text => missing.has(text)));
        if (!needed.size) continue;
        if (isDynamic) {
            const chars = [...needed].reduce((sum, text) => sum + (owners.has(text) ? 0 : text.length), 0);
            if (!consumeDynamicTranslationBudget(chars)) continue;
        }
        for (const text of needed) {
            if (!owners.has(text)) owners.set(text, []);
            owners.get(text).push(source);
        }
    }
    const eligible = (text, memo) => owners.get(text).some(source =>
        textNodeMap.get(source).some(item => isCurrentItem(item, snapshots, memo)));
    const applied = new Set();
    // 整段必须拿齐译文再回写；保留切分处的空格，失败时保留完整原文。
    const applyReady = () => {
        const ready = Object.create(null);
        for (const [source, parts] of plans) {
            if (applied.has(source) || !parts.length) continue;
            if (!parts.every(part => !part.trim() || received.has(part.trim()))) continue;
            ready[source] = parts.map(part => {
                if (!part.trim()) return part;
                const match = part.match(/^(\s*)([\s\S]*?)(\s*)$/);
                return match[1] + received.get(part.trim()).trim() + match[3];
            }).join('');
        }
        const previous = applied.size;
        applyBatchTranslations(ready, textNodeMap, snapshots, applied);
        translateStats.totalTranslated += applied.size - previous;
    };
    applyReady();
    translateStats.cacheHits += applied.size;
    const chunks = chunkTranslationTexts([...owners.keys()]);

    if (isFullPage && chunks.length) {
        showProgressBar();
        showToast('翻译中，请稍候…', 'loading');
    }
    let failedBatches = 0;
    let rateLimited = false;
    let fallbackUsed = retryResults.size > 0 && retry?.fallbackUsed === true;
    let failureReason = [...plans.values()].some(parts => !parts.length) ? '单段内容过长，超出安全处理上限' : '';
    for (let i = 0; i < chunks.length; i += 3) {
        if (myGen !== translationGeneration || !chrome.runtime?.id) return { cancelled: true };
        const memo = new WeakMap();
        const results = await Promise.all(chunks.slice(i, i + 3).map(async chunk => {
            const texts = chunk.filter(text => eligible(text, memo));
            if (!texts.length) return { texts };
            try {
                const response = await sendMessageWithRetry({
                    type: 'TRANSLATE_TEXT_BATCH', texts, targetLang, engine
                }, 2, () => {
                    const current = new WeakMap();
                    return myGen === translationGeneration && texts.every(text => eligible(text, current));
                });
                return { response, texts };
            } catch (error) {
                return { texts };
            }
        }));
        if (myGen !== translationGeneration) return { cancelled: true };
        let batchSuccess = 0;
        for (const { response, texts } of results) {
            rateLimited ||= response?.rateLimited === true;
            if (response?.error === 'translation rate limit exceeded') failureReason = '请求较多，请稍后重试';
            else if (response?.failureCode && !failureReason) failureReason = translationProblem(response.failureCode);
            if (!response?.success || response.targetLang !== targetLang || response.engine !== engine) continue;
            fallbackUsed ||= response.fallbackUsed === true;
            const cacheEntries = Object.create(null);
            for (const text of texts) {
                const translated = response.results?.[text];
                if (!Object.hasOwn(response.results || {}, text) || typeof translated !== 'string' || !translated.trim()) continue;
                received.set(text, translated);
                receivedSources.set(text, typeof response.sources?.[text] === 'string' ? response.sources[text] : 'unknown');
                batchSuccess++;
                if (Object.hasOwn(response.cacheableResults || {}, text) && (!response.sources || response.sources[text] === engine)) {
                    cacheEntries[keyFor(text)] = translated;
                    retryCacheBypass.delete(keyFor(text));
                } else {
                    retryResults.set(text, translated);
                }
            }
            if (retryRevision === pageRetryRevision) saveCache(cacheEntries);
            translateStats.apiCalls++;
        }
        applyReady();
        failedBatches = batchSuccess ? 0 : failedBatches + 1;
        if (isFullPage) {
            updateProgress(plans.size ? Math.round(applied.size / plans.size * 100) : 0);
            showToast('已翻译 ' + applied.size + '/' + plans.size + ' 条', 'loading');
        }
        if (failedBatches >= 2) break;
    }
    if (isFullPage) hideProgressBar();
    isTranslated = isTranslated || applied.size > 0;
    flushCacheTouches(touchedKeys);
    if (isFullPage && retryRevision === pageRetryRevision && applied.size < plans.size && retryResults.size) {
        pageRetryState = { results: retryResults, sources: new Map([...receivedSources].filter(([text]) => retryResults.has(text))), targetLang, engine, fallbackUsed };
    }
    const sourceCounts = summarizeTranslationSources(receivedSources);
    const sourceSummary = Object.entries(sourceCounts).length
        ? '本次来源：' + Object.entries(sourceCounts).map(([id, count]) => translationSourceName(id) + ' ' + count + ' 片段').join('、') : '';
    return { total: plans.size, completed: applied.size, failed: plans.size - applied.size, fallbackUsed, failureReason, rateLimited,
        targetLang, engine, sourceSummary, sourceCounts, sources: Object.fromEntries(receivedSources) };
}

function applyTextToNode(node, translatedText) {
    const originalText = currentSource(node);
    if (!originalText) return;
    recordTranslatedNode(node);
    originalTextMap.set(node, originalText);
    translatedTextMap.set(node, translatedText);
    const [, prefix, source, suffix] = originalText.match(/^(\s*)([\s\S]*?)(\s*)$/);
    const body = bilingualMode && translatedText.trim() !== source
        ? translatedText + '\n' + source : translatedText;
    const rendered = prefix + body + suffix;
    renderedTextMap.set(node, rendered);
    if (node.nodeValue !== rendered) node.nodeValue = rendered;
}

// 开关只重绘已翻译节点；不调用网络、不依赖缓存是否仍存在。
function updateBilingualMode(enabled) {
    bilingualRevision++;
    bilingualMode = enabled === true;
    for (const ref of translatedRefs) {
        const node = ref.deref();
        if (node && translatedTextMap.has(node) && renderedTextMap.get(node) === node.nodeValue &&
            !isPrivateSelectionTarget(node.parentElement)) {
            applyTextToNode(node, translatedTextMap.get(node));
        }
    }
}

function isCurrentItem(item, snapshots, visibility) {
    if (item.__isTitle) return document.title === item.current;
    if (item.__isAttr) {
        return item.element.getAttribute(item.attr) === item.current && isAllowedArea(item.element, visibility);
    }
    const snapshot = snapshots.get(item);
    if (!snapshot || item.isConnected === false || item.parentNode !== snapshot.parent) return false;
    if (translatedTextMap.get(item) !== snapshot.translation) return false;
    // 允许同一原文在等待期间切换双语排版，不能覆盖网站自己的更新。
    if (item.nodeValue !== snapshot.current &&
        (renderedTextMap.get(item) !== item.nodeValue || originalTextMap.get(item) !== snapshot.original)) return false;
    return !snapshot.parent || isAllowedArea(snapshot.parent, visibility);
}

function applyBatchTranslations(results, textNodeMap, snapshots, applied) {
    const visibility = new WeakMap();
    for (const [original, translated] of Object.entries(results)) {
        for (const item of textNodeMap.get(original) || []) {
            if (!isCurrentItem(item, snapshots, visibility)) continue;
            if (item.__isTitle) {
                document.title = translated;
                titleSnapshot = { original: item.original, rendered: document.title };
            } else if (item.__isAttr) {
                const { element, attr } = item;
                recordTranslatedNode(element);
                if (!originalAttrMap.has(element)) originalAttrMap.set(element, {});
                originalAttrMap.get(element)[attr] = { original: item.original, rendered: translated };
                if (item.current !== translated) element.setAttribute(attr, translated);
            } else {
                applyTextToNode(item, translated);
            }
            applied.add(original);
        }
    }
}

function enableAutoTranslate() {
    if (observer) return;
    const generation = translationGeneration;
    const pendingNodes = new Set();
    const active = () => observer === session && generation === translationGeneration && chrome.runtime?.id;
    function flush() {
        if (!active()) return;
        mutationDebounceTimer = null;
        if (isTranslating) {
            mutationDebounceTimer = setTimeout(flush, 200);
            return;
        }
        const nodes = [...pendingNodes].filter(node => document.body.contains(node));
        pendingNodes.clear();
        if (!nodes.length) return;
        if (!isTranslated && pageOutcome?.total === 0) {
            // 首屏为空时重新判断页面语言和站点设置，支持很晚才加载正文的页面。
            autoTranslateTriggered = false;
            checkAutoTranslate();
        } else if (isTranslated) {
            performViewportTranslation(nodes);
        }
    }
    const session = new MutationObserver(mutations => {
        if (!active()) return;
        const add = node => {
            if (pendingNodes.size >= MAX_PENDING_NODES) return;
            if (node.nodeType === Node.TEXT_NODE) {
                if (node.nodeValue === renderedTextMap.get(node) || !node.nodeValue?.trim()) return;
            } else if (node.nodeType !== Node.ELEMENT_NODE) return;
            const element = node.nodeType === Node.TEXT_NODE ? node.parentElement : node;
            if (!element || element.closest(IGNORED_SELECTOR)) return;
            pendingNodes.add(node);
        };
        for (const mutation of mutations) {
            if (mutation.type === 'attributes' && TRANSLATABLE_ATTRS.includes(mutation.attributeName)) {
                const { target, attributeName } = mutation;
                const value = target.getAttribute(attributeName);
                if (!value || value === originalAttrMap.get(target)?.[attributeName]?.rendered) continue;
            }
            if (mutation.type === 'characterData' || mutation.type === 'attributes') add(mutation.target);
            else mutation.addedNodes.forEach(add);
        }
        // 连续变化也每 200ms 处理一次；还原时取消定时器并断开本次会话。
        if (pendingNodes.size && !mutationDebounceTimer) mutationDebounceTimer = setTimeout(flush, 200);
    });
    observer = session;
    observer.observe(document.body, {
        childList: true, characterData: true, subtree: true,
        attributeFilter: ['open', 'hidden', 'aria-hidden', 'style', 'class', ...TRANSLATABLE_ATTRS]
    });
}

// 检测页面语言是否与目标语言相同（相同则跳过翻译）
function detectPageLanguage(targetLang = 'zh-CN') {
    const htmlLang = (document.documentElement.lang || '').toLowerCase();
    const targetPrefix = targetLang.split('-')[0].toLowerCase(); // 'zh-CN' -> 'zh'

    // 1. 先检查 html lang 属性
    if (htmlLang && htmlLang.startsWith(targetPrefix)) {
        return 'target'; // 页面语言与目标语言相同，应跳过
    }

    // 2. 对中文目标语言，抽样检测中文字符占比
    if (targetPrefix === 'zh') {
        const sampleTexts = [];
        const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
        let node;
        let count = 0;

        const visibility = new WeakMap();
        while ((node = walker.nextNode()) && count < 50) {
            const text = node.nodeValue.trim();
            if (text.length >= 10 && isTranslatable(node, visibility)) {
                sampleTexts.push(text);
                count++;
            }
        }

        if (sampleTexts.length === 0) return 'unknown';

        const allText = sampleTexts.join('');
        const chineseChars = allText.match(/[\u4e00-\u9fa5]/g) || [];
        const ratio = chineseChars.length / allText.length;

        // 中文字符超过 30% 视为中文页面
        return ratio > 0.3 ? 'target' : 'other';
    }

    // 3. 非中文目标语言，仅依靠 html lang 判断
    return 'other';
}

let automaticSession = null;
let autoTranslateTriggered = false; // 防止重复触发

// 触发自动翻译
async function startPageTranslation(force = false, autoSettings = null) {
    if (isTranslating) return;
    automaticSession = autoSettings;
    const automatic = !!autoSettings;
    hideSelectionPopup();
    hideOriginalTooltip();
    stopDynamicTranslation();
    const generation = ++translationGeneration;
    resetDynamicTranslationBudget();
    pageOutcome = null;
    showToast('开始分析页面…', 'loading');
    try {
        const outcome = await performTranslation(document.body, false, force, automatic);
        if (generation !== translationGeneration) return;
        if (!outcome || outcome.cancelled || !chrome.runtime?.id) {
            restoreOriginal(true);
            return;
        }
        if (!isTranslated && (outcome.failed || !automatic)) stopDynamicTranslation();
        let message = outcome.failed
            ? (outcome.completed ? '部分完成：' + outcome.completed + '/' + outcome.total + ' 条；可重试未完成内容'
                : outcome.failureReason ? '翻译失败' : '翻译失败，请重试')
            : (outcome.total ? '翻译完成' : '没有需要翻译的内容');
        if (outcome.failed && outcome.failureReason) message += '；' + outcome.failureReason;
        if (outcome.fallbackUsed && outcome.completed) {
            message += outcome.rateLimited && !outcome.failed ? '（遇到限流，已使用备用引擎）' : '（使用了备用引擎）';
        }
        if (outcome.sourceSummary) message += '；' + outcome.sourceSummary;
        pageOutcome = { ...outcome, message };
        if (outcome.failed) autoTranslateTriggered = true; // 不因切回标签页静默重试失败请求
        showToast(message, outcome.failed ? 'error' : 'success');
    } catch (e) {
        if (generation !== translationGeneration) return;
        hideProgressBar();
        stopDynamicTranslation();
        pageOutcome = { failed: 1, completed: 0, message: '翻译失败，请重试' };
        showToast(pageOutcome.message, 'error');
    }
    sendMessageWithRetry({ type: 'TRANSLATION_DONE', ...pageOutcome }, 2,
        () => generation === translationGeneration).catch(() => {});
}

function triggerAutoTranslate(settings) {
    const targetLang = typeof settings.target_lang === 'string' ? settings.target_lang : 'zh-CN';
    if (detectPageLanguage(targetLang) !== 'target') {
        autoTranslateTriggered = true;
        startPageTranslation(false, settings);
    }
}

const AUTO_SETTING_KEYS = ['translate_mode', 'auto_translate_enabled', 'whitelist_domains', 'excluded_domains'];

function shouldAutoTranslate(mode, sitePref, inWhitelist, excluded, sensitive = false) {
    if (sensitive || sitePref === 'never') return false;
    if (sitePref === 'auto') return true;
    return (mode === 'auto_all' && !excluded) || (mode === 'whitelist' && inWhitelist);
}

function canAutoTranslate(settings) {
    const { hostname, protocol } = window.location;
    return shouldAutoTranslate(
        resolveTranslateMode(settings.translate_mode, settings.auto_translate_enabled),
        sitePreferenceForHost(settings.site_preferences, hostname),
        Array.isArray(settings.whitelist_domains) && settings.whitelist_domains.includes(hostname),
        Array.isArray(settings.excluded_domains) && (settings.excluded_domains.includes(hostname) ||
            settings.excluded_domains.includes(alternateSiteHost(hostname))),
        isSensitiveHost(hostname, protocol)
    );
}

async function checkAutoTranslate() {
    if (autoTranslateTriggered || isTranslated || isTranslating || !chrome.runtime?.id) return;
    const generation = translationGeneration;
    try {
        const settings = await chrome.storage.local.get([...AUTO_SETTING_KEYS, 'site_preferences', 'target_lang']);
        if (generation !== translationGeneration || autoTranslateTriggered || isTranslated || isTranslating) return;
        if (canAutoTranslate(settings)) triggerAutoTranslate(settings);
    } catch {
        // 无法确认自动翻译偏好时不发送页面内容。
    }
}

// 初始化
function init() {
    initSelectionTranslate();
    initHoverOriginal();

    // 立即尝试一次
    checkAutoTranslate();

    // 延迟重试：SPA 页面内容可能异步加载，document_idle 时 body 可能还是空的
    setTimeout(() => checkAutoTranslate(), 1000);
    setTimeout(() => checkAutoTranslate(), 3000);
}

// 后退/前进缓存恢复时重新检测
window.addEventListener('pageshow', (e) => {
    if (e.persisted) {
        autoTranslateTriggered = false;
        checkAutoTranslate();
    }
});

// 后台标签页切到前台时重新检测
document.addEventListener('visibilitychange', () => {
    if (document.visibilityState === 'visible' && !isTranslated) {
        checkAutoTranslate();
    }
});

// 测试环境下不触发页面初始化（init 会操作 DOM / 注册观察器）
if (!__TEST__) {
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
}

chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {
    if (!chrome.runtime?.id) return;

    if (request.type === 'START_TRANSLATE') {
        startPageTranslation(request.force === true);
        sendResponse({ status: 'started' });
    } else if (request.type === 'GET_TRANSLATION_STATUS') {
        sendResponse({ running: isTranslating, outcome: pageOutcome });
    } else if (request.type === 'RESTORE_ORIGINAL') {
        restoreOriginal();
        sendResponse({ status: 'restored' });
    } else if (request.type === 'TRANSLATE_PARAGRAPH') {
        if (sender?.id !== chrome.runtime.id || sender.tab) return;
        translateParagraph();
        sendResponse({ status: 'ok' });
    } else if (request.type === 'TRANSLATE_SELECTION') {
        // 右键菜单触发的选中文本翻译
        const text = typeof request.text === 'string' ? request.text.trim() : '';
        const selected = readPageSelection(text);
        if (selected && selected.text === text) {
            const rect = selected.range.getBoundingClientRect();
            showSelectionPopup(text, rect.left + window.scrollX, rect.bottom + window.scrollY);
        }
        sendResponse({ status: 'ok' });
    } else if (request.type === 'GET_TRANSLATE_STATS') {
        sendResponse(translateStats);
    } else if (request.type === 'GET_SITE_STATUS') {
        // popup 用于显示"敏感站点，已禁用自动翻译"提示
        sendResponse({ hostname: window.location.hostname, sensitive: isSensitiveHost(window.location.hostname, window.location.protocol) });
    }
});

chrome.storage.onChanged.addListener((changes, area) => {
    if (area !== 'local' || !chrome.runtime?.id) return;
    if (changes.cache_generation) syncCacheGeneration(changes.cache_generation.newValue);
    if (changes.selection_translate_enabled || changes.selection_translate_mode) hideSelectionPopup();
    const siteChange = changes.site_preferences;
    const host = window.location?.hostname;
    const newlyBlocked = siteChange && sitePreferenceForHost(siteChange.newValue, host) === 'never' &&
        sitePreferenceForHost(siteChange.oldValue, host) !== 'never';
    if (automaticSession) {
        for (const key of [...AUTO_SETTING_KEYS, 'site_preferences']) {
            if (changes[key]) automaticSession[key] = changes[key].newValue;
        }
    }
    if (newlyBlocked || (automaticSession && !canAutoTranslate(automaticSession))) {
        restoreOriginal(true);
    }
    if (changes.target_lang || changes.translate_engine) {
        // 立即作废旧请求，避免设置切换后在途译文继续回写或写错缓存。
        if (isTranslated || isTranslating || observer) restoreOriginal(true);
        else { translationGeneration++; hideSelectionPopup(); hideOriginalTooltip(); }
        pageOutcome = null;
        autoTranslateTriggered = true;
    }
    if (changes.api_keys) { hideSelectionPopup(); hideOriginalTooltip(); }
    if (changes.bilingual_mode && document.body) { hideSelectionPopup(); hideOriginalTooltip(); updateBilingualMode(changes.bilingual_mode.newValue); }
});

// ===== 测试导出（仅 Node 环境；浏览器中 module 未定义，不影响运行）=====
if (__TEST__) {
    module.exports = {
        isTextTranslatable,
        cacheGet,
        cacheSet,
        translationCache,
        MAX_CACHE_SIZE,
        resolveTranslateMode,
        shouldHandleSelectionMouseup,
        shouldAutoTranslate,
        chunkTranslationTexts,
        consumeDynamicTranslationBudget,
        resetDynamicTranslationBudget,
    };
}
