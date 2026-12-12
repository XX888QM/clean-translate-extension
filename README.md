# YX Clean Translator (YX 纯净网页翻译)

<div align="center">
  <img src="icons/icon128.png" alt="Logo" width="100"/>
  <h3>A clean, fast, and crash-free webpage translator for Chrome.</h3>
  <p>专为极致阅读体验设计的 Chrome 网页翻译插件。无侵入式文本替换，完美解决 React/Vue 页面翻译崩溃问题。</p>
</div>

---

## ✨ Features (功能亮点)

- 🚀 **Crash-Free Translation / 零崩溃翻译**
  Uses non-invasive text node replacement to safely translate complex web apps (React, Vue, SPA) without breaking the DOM.
  采用 `TreeWalker` 逐节点替换 `nodeValue`，不触碰 `innerHTML`，完美兼容 React / Vue / 任意 SPA 框架。

- 🌐 **9 Translation Engines / 9 大翻译引擎**
  Google Free（默认，免配置）、Google Cloud、DeepL（自动识别 Free / Pro）、百度、OpenAI、Anthropic Claude、DeepSeek、MiniMax、智谱 GLM。失败自动回退到 Google Free。

- ⚡ **Smart Caching / 智能缓存**
  内存 LRU + IndexedDB 双层缓存；30 天未访问自动过期，总量超过 50 MB 自动按访问时间淘汰，永远不会撑爆磁盘。

- 🎯 **Per-Site Preferences / 网站偏好**
  默认手动翻译；支持「自动翻译全部 / 仅白名单 / 全部手动」三种模式，展开「网站偏好列表」可切换各网站的「自动」「从不」，或清除单个网站的偏好。「从不」会关闭自动翻译与自动划词，仍可手动翻译。

- 🤖 **AI Glossary / AI 术语校对**
  内置 420+ AI/ML 专有术语词表，翻译为中文时自动校正常见错译（如 "Agent" → 智能体、"Token" → Token），支持用户自定义术语。

- 🪟 **Selection Comparison / 划词多引擎对比**
  右键选中文本可同时获得当前引擎和 Google Free 的翻译，对比择优。

- **单段精译与术语纠错（v1.5.6）**
  翻译后悬停译文，点「精译本段」，使用已配置的 AI 引擎生成预览，确认后才按原文本节点替换；取消或失败保留当前内容。划词结果可「纠错并记住术语」，明确确认后保存至 Chrome 同步存储；中文译文的 AI 引擎同样应用术语。修改术语后点「重新翻译」绕过旧缓存。

- **引擎连接测试与实际来源**
  「测试连接」只检测当前引擎。「检测主备连接」分别检查当前引擎、Google 免费和 MyMemory。检测只发送固定短词 `Hello`，不发送网页内容，不写翻译缓存。翻译完成及划词结果显示实际来源，区分本地缓存、所选引擎、Google 免费与 MyMemory。

- 🔒 **Privacy-First / 隐私优先**
  无自建服务器；API 密钥仅存 `chrome.storage.local`，不上云；`<input>` / `<textarea>` / contenteditable 元素绝不进入翻译请求。

## 🛠 Installation (安装指南)

### From Chrome Web Store
Visit [YX 纯净网页翻译 on Chrome Web Store](https://chromewebstore.google.com/detail/okfdjffkhcmpffhomalofdpaknnpjjbm) and click "Add to Chrome". The store provides the latest approved version.

### Manual Installation (开发版安装)
1. Clone this repository:
   ```bash
   git clone https://github.com/XX888QM/clean-translate-extension.git
   ```
2. Open Chrome and navigate to `chrome://extensions/`.
3. Enable **Developer mode** (top right corner).
4. Click **Load unpacked** and select the directory.
5. （可选）在扩展弹窗里选择翻译引擎并填入对应的 API Key。

## ⌨️ Shortcuts (快捷键)

| 操作 | 默认 |
|---|---|
| 翻译当前页面 | `Alt + T` |
| 还原原文 | `Alt + R` |

## 📦 Project Structure

```
.
├── manifest.json       # Manifest V3 配置（permissions / commands / icons）
├── background.js       # Service Worker：9 引擎路由、IDB 缓存、缓存淘汰、术语校对
├── site-policy.js      # 弹窗和网页共用的敏感站点判断
├── content.js          # Content Script：DOM 遍历、内存缓存、UI 交互
├── popup.html / .js    # 弹窗 UI：引擎切换、API Key、翻译模式、网站偏好
├── icons/              # 应用图标
├── tests/             # 纯函数与翻译链路边界回归（Node.js 跑）
├── CLAUDE.md           # Claude Code 用项目说明
├── AGENTS.md           # Codex CLI 用项目说明（与 CLAUDE.md 同步）
└── PRIVACY_POLICY.md   # 双语隐私政策
```

## 🔐 Permissions (权限说明)

| 权限 | 用途 |
|---|---|
| `activeTab` | 当前 Tab 内容访问 |
| `storage` | 保存设置、API Key、翻译缓存 |
| `contextMenus` | "翻译选中文本" / "翻译整个页面" 右键菜单 |
| `alarms` | 每日定时清理 IndexedDB 缓存中过期条目 |
| `<all_urls>` content script | 翻译脚本注入任意网页；默认手动，未触发且未开启自动翻译时不发送页面文本 |

详见 [Privacy Policy](PRIVACY_POLICY.md)。

## 🧪 Development

```bash
# 跑测试（纯函数与模拟浏览器边界回归，不能代替实际扩展验收）
node tests/run-tests.js

# 可选浏览器验收，需本机可解析 playwright 并已安装完整 Chromium。使用临时配置和模拟网络。
node tests/browser-regressions.js
# 也可追加解压后的商店包目录，直接验收待上传的文件。

# 加载扩展：chrome://extensions/ → 开发者模式 → 加载未打包 → 选择本目录
# 修改源码后：在该扩展卡片上点击刷新按钮
```

更多开发细节（架构、消息协议、安全机制）见 [CLAUDE.md](CLAUDE.md)。

## 📝 Changelog

### v1.5.8

- 修正 MyMemory 自动识别源语言的参数，长文本按 500 个 UTF-8 字节以内分段。只有全部分段成功才替换对应原文。
- Google 免费翻译受限时按服务提示退避，持续受限时切换到备用服务。超时保留同组内已完成的条目。
- 分别提示限流、网络异常、超时和服务不可用。弹窗增加「检测主备连接」，划词对比复用同一次备用请求。
- 展开「网站偏好列表」可查看、修改或清除已保存的域名和旧名单记录。敏感站点仍禁止自动翻译。

### v1.5.7

- 输入框、富文本和隐藏区域不参与自动翻译，整页翻译跳过嵌套代码。敏感站和标记为「从不」的网站仅在明确操作时翻译一次。
- 还原支持单字和全大写译文，保留网站更新后的文字、属性和标题。还原或撤销自动翻译时取消对应任务。
- 支持空首屏、后加载正文、原节点文本更新及折叠展开。中文划词和中文标签可译为其他语言。
- 各标签页、引擎和备用请求共享 8 个网络名额。限流先退避，多行文本按行校验，缺行保留原文。
- 缓存按需读取。清除后所有打开的页面停用旧缓存和待写入结果。旧记录补记一次访问时间后按期清理。
- 浏览器未给弹窗提供网址时，仍可显示翻译结果和管理当前网站偏好。

### v1.5.6
- 单段精译：悬停译文选择 AI 引擎，先预览，确认后按原文本节点替换；取消、失败及过期请求保留当前内容
- 划词纠错可保存为术语，明确同步告知；所有术语增删共用后台队列，避免并发覆盖，AI 中文译文同样应用校对
- 弹窗新增已保存配置的连接测试，无备用服务和缓存；拦截未保存修改，净化错误提示
- 页面与划词显示实际翻译来源，区分本地缓存、所选引擎、Google 免费和 MyMemory
- 修复正确术语重复扩写，兼容缩短替换；回归测试151项，另通过12项真实浏览器交互检查（付费服务使用受控网络边界）

### v1.5.5
- 翻译结果区分完成、部分完成和失败；支持重试未完成内容、忽略缓存重新翻译
- 缓存按语言和引擎隔离，失败结果及跨引擎降级结果不写入该引擎缓存
- 长段落分片后完整回写，保留原有请求与速率限额；过长内容明确提示
- 双语开关立即重绘已有译文，不重复请求；语言/引擎切换时作废旧结果
- 划词译文可复制，气泡支持关闭、Esc 和内部滚动

### v1.5.4
- 安全：划词只接受真实用户事件；动态网页翻译增加每分钟字符预算，阻止恶意页面持续刷付费 API
- 安全：background 校验 content sender、单条 1500 字、单批 200 条 / 20000 字及每标签页请求预算
- 隐私：新安装默认手动翻译；旧版明确开启自动翻译的用户升级后保留原偏好
- 隐私：手动翻译不再暗中把当前网站改成自动翻译
- 隐私政策：补全 Google 划词对比、Google 回退及 MyMemory 回退的真实接收方
- 测试 85 → 92，新增安全边界回归用例

### v1.5.3
- 划词翻译：弹窗新增开关（关闭立即生效）；敏感站（邮箱/网银/内网等）选中文本不再自动外发翻译接口，右键菜单显式翻译不受限
- 敏感站透明化：弹窗"当前网站"显示"敏感站点 · 不自动翻译"并禁用「自动」按钮，明示保护而非故障
- 白名单模式救活：选项改名"仅翻译标「自动」的网站"并附操作提示（原"白名单"无任何添加入口，选了等于全部不翻）
- 目标语言 5 种 → 15 种（法/德/西/俄/葡/巴葡/意/阿/泰/越），与后端白名单一致性由测试锁定
- 修复报错提示打绿勾：error toast 图标改红色，熔断提示改 error 类型
- 快捷键提示新增"修改"入口，一键跳转 Chrome 快捷键设置页
- 页内浮层（悬停原文 / 划词气泡）支持深色模式
- 细节：双语开关提示"重新翻译后生效"；开关/下拉/术语删除按钮补 aria-label；"翻译统计"更名"本页统计"
- 测试 83 → 85（新增 popup 与 background 语言/引擎选项一致性锁定）

### v1.5.2
- 隐私：敏感域名（邮箱/网银/本机/私网/内网/`file://`）默认不自动翻译，堵住 whitelist 模式与历史 `auto` 偏好等绕过路径；敏感站手动翻译不再静默记为长期自动外发
- 可靠性：翻译代际令牌，「还原 / 切换语言」后丢弃在途结果，杜绝译文回冒；视口子树翻译用独立 touch 集合避免并发互相清空；熔断改为批级（间歇失败不再永远攒不到阈值）；IndexedDB 不可用时优雅降级
- 性能：术语校对 `refineTranslation` 预编译短路正则，整页中文校对实测快 16~42x（行为零变化）
- 重构：目标语言表（`LANGS`）与翻译引擎表（`ENGINE_REGISTRY`）改为单一真相源派生，消除 4 张语言表 / 6 处引擎元数据分散
- 体验：付费引擎未配置 API Key 时弹提示（不再静默回退免费 Google）；LLM 提示词补全 ar/th/vi/pt-BR 等语言名；`translateBulk` 组内去重省重复请求
- 测试：改为 `require` 真源码（不再测复制粘贴副本，曾因此漏过崩溃 bug），用例 29 → 83
- 工程：统一行尾为 LF + `.gitattributes`；删除操作废弃 storage 键的死代码消息

### v1.5.1
- fetch 全链路 AbortController + 15s 超时取消，杜绝请求悬空
- IDB 缓存升级 schema v2：`lastAccess` 字段 + 30 天过期 + 50 MB 上限
- 缓存清理改用 `chrome.alarms`（daily + 写后一次性 alarm），SW 休眠也可靠
- `SAVE/GET_ENGINE_CONFIG` 严格限定扩展页调用，content script 无法读写 API Key
- `translatedAttrRefs` 加 WeakSet 去重 + 失效引用清理，SPA 长跑无内存泄漏
- 子树翻译复用内存缓存，不再每次 dump 全量 IDB
- Google Cloud / DeepL / 百度的术语校对改并行 (`Promise.all`)
- `target_lang` / `engine` 强制白名单校验，API 错误响应不再透传细节
- 自定义术语按内容签名删除，连点不再删错
- 隐私政策补齐 9 引擎说明 + storage.sync 透明声明
- manifest 补 `author` / `homepage_url` / `minimum_chrome_version`

### v1.5.0
- 翻译核心与 UI 大幅重构，新增 9 引擎（含 OpenAI / Claude / DeepL / 百度等）
- 引入 IndexedDB 持久缓存与内存 LRU 双层缓存
- 翻译模式（auto_all / whitelist / manual）与网站偏好

### v1.2.2
- 限流保护与自动重试
- AI 术语表扩充至 420+
- 修复并发翻译竞态

## 🤝 Contributing

Contributions welcome. PRs should keep `node tests/run-tests.js` green and follow the conventions in `CLAUDE.md`.

## 📄 License

MIT — see [LICENSE](LICENSE).
