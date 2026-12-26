<p align="center">
  <img src="icons/icon128.png" width="80" height="80" alt="YX">
</p>

# YX 纯净网页翻译 · YX Clean Translator

[中文](#中文) · [English](#english) · [Chrome Web Store](https://chromewebstore.google.com/detail/okfdjffkhcmpffhomalofdpaknnpjjbm) · [下载 ZIP / Download ZIP · v1.6.0](https://github.com/XX888QM/clean-translate-extension/releases/download/v1.6.0/YX-Clean-Translator-v1.6.0.zip) · [MIT](LICENSE)

## 中文

在 Chrome 里翻译整页、选中的一句话，或对照原文阅读。支持 **15 种目标语言、9 个翻译引擎**。默认使用 Google 免费翻译，无需填写密钥。

### 安装

- **商店安装**　打开 [Chrome 应用商店](https://chromewebstore.google.com/detail/okfdjffkhcmpffhomalofdpaknnpjjbm)，点击「添加至 Chrome」。适合需要自动更新的用户。
- **手动安装**　下载 [v1.6.0 扩展包](https://github.com/XX888QM/clean-translate-extension/releases/download/v1.6.0/YX-Clean-Translator-v1.6.0.zip)，可在[发布页](https://github.com/XX888QM/clean-translate-extension/releases/tag/v1.6.0)核对校验值。解压后打开 `chrome://extensions/`，启用「开发者模式」，点击「加载已解压的扩展程序」，选择**直接包含 `manifest.json` 的文件夹**。保留这个文件夹，手动安装的版本需要自行更新。

需要 Chrome 102 或更高版本。主分支可能包含商店版尚未发布的改动。

### 常用操作

| 想做什么 | 怎么操作 |
| --- | --- |
| 翻译当前页 | 点击「翻译当前页面」或按 `Alt+T`。按 `Alt+R` 还原原文。快捷键冲突时，点击弹窗底部的「修改」。 |
| 对照阅读 | 开启「双语对照模式」。已有译文会立即重排，无需重新请求。悬停在译文上也能查看原文。 |
| 按需翻译选中文字 | 在「划词翻译」选择“点击「译」翻译”。选中 2–500 个字符后，点「译」才发起划词翻译。换选区、复制或按 Esc 会收起按钮。 |
| 只翻译一段 | 在正文上右键选择「翻译本段」，无需先选中文字。译文会显示在可复制的浮层里，原文和链接保持不变。单段最多 20,000 个字符。 |
| 只让部分网站自动翻译 | 将模式设为 **仅翻译标「自动」的网站**，在目标网站点击「自动」。在「网站偏好列表」中修改或清除记录。 |
| 精译一段文字 | 先在弹窗中保存语言模型服务的密钥。悬停在译文上，点击「精译本段」，选择该服务，预览后再决定是否替换。 |
| 修正反复出现的错译 | 在划词结果中点击「纠错并记住术语」。保存后点击「重新翻译」绕过旧缓存。术语校对仅用于中文译文。 |

「默认手动」保留已标为「自动」的网站。要让这些网站也改为手动，请在「网站偏好列表」中清除对应记录。

中文译文使用内置技术术语表校对。除默认的 Google 免费翻译外，还可配置 Google Cloud、DeepL、百度翻译或五种语言模型服务。DeepL 会根据密钥自动选择 Free 或 Pro 接口。

### 翻译失败时

「测试连接」只检查当前引擎。「检测主备连接」分别检查当前引擎、Google 免费翻译和 MyMemory。两种检测都只发送固定短词 `Hello`，不发送网页内容，也不写入翻译缓存。

如果部分内容失败，点「重试未完成内容」即可。Google 免费翻译受限时，扩展会尝试备用服务。翻译结果会标明实际来源，备用译文不会写入所选引擎的缓存。

### 隐私与设置

- 整页翻译默认手动启动。划词可选「选中即翻译」“点击「译」翻译”或「关闭」。新安装默认选中即翻译，升级保留原开关设置。敏感站点和设为「从不」的网站不会自动翻译或显示「译」按钮。关闭划词后仍可右键选择「翻译选中文本」或「翻译本段」。
- 文本直接发给翻译服务。划词对比或失败重试时，Google 免费翻译或 MyMemory 也可能收到文本。扩展跳过输入框和可编辑区域，但网页正文仍可能包含个人信息。
- 密钥只保存在本机，仅发送给对应服务。自定义术语可通过 Chrome 同步到 Google 账号。缓存保存在本地，导出的缓存文件含原文和译文。详见[隐私政策](PRIVACY_POLICY.md)。

[开发与测试](#development) · [更新记录](#changelog) · [English](#english)

## English

Translate a page, look up a selected sentence, or read the original and translation together in Chrome. Choose from **15 target languages and 9 engines**. The default Google Translate service requires no API key.

### Install

- **Chrome Web Store** · Open the [store listing](https://chromewebstore.google.com/detail/okfdjffkhcmpffhomalofdpaknnpjjbm) and click **Add to Chrome** for automatic updates.
- **Manual install** · Download the [v1.6.0 extension ZIP](https://github.com/XX888QM/clean-translate-extension/releases/download/v1.6.0/YX-Clean-Translator-v1.6.0.zip) and verify its SHA-256 hash on the [release page](https://github.com/XX888QM/clean-translate-extension/releases/tag/v1.6.0). Extract the ZIP, open `chrome://extensions/`, enable **Developer mode**, and click **Load unpacked**. Select the **folder that directly contains `manifest.json`**. Keep that folder in place and update it manually.

Requires Chrome 102 or later. The main branch may include changes that have yet to reach the store.

### Quick start

The popup uses Chinese labels. The table shows what to click.

| Task | Steps |
| --- | --- |
| Translate or restore a page | Click **翻译当前页面** or press `Alt+T`. Press `Alt+R` to restore the original. Click **修改** at the bottom of the popup to change shortcuts. |
| Read both languages | Turn on **双语对照模式**. Existing translations appear alongside the originals without another request. You can also hover over a translation to see the source. |
| Translate on click | In **划词翻译**, choose **点击「译」翻译**. Select 2–500 characters, then click **译** to send the selection. Copy the selection, change it, or press Esc to dismiss the button. |
| Translate one paragraph | Right-click the paragraph and choose **翻译本段**. You can copy the result from the popup. The page and its links stay intact. The limit is 20,000 characters per paragraph. |
| Translate only certain sites automatically | Choose **仅翻译标「自动」的网站**, then click **自动** on each site. Manage or clear saved choices under **网站偏好列表**. |
| Refine one paragraph | Save an API key for a language model service in the popup. Hover over the translation, click **精译本段**, choose that service, and preview the result before applying it. |
| Fix a recurring mistranslation | Click **纠错并记住术语** in a selection result. Save the correction and click **重新翻译** to bypass cached translations. Glossary corrections apply to Chinese output only. |

**默认手动** (manual by default) preserves automatic translation for sites marked **自动**. Clear those entries under **网站偏好列表** to switch them to manual translation too.

A built-in technical glossary helps correct Chinese translations. Alongside Google Translate (Free), you can configure Google Cloud, DeepL, Baidu Translate, or five language model services. DeepL keys automatically select the Free or Pro endpoint.

### Troubleshooting

**测试连接** checks the selected engine. **检测主备连接** checks that engine, Google Translate (Free), and MyMemory separately. Both checks send only the word `Hello`, exclude page content, and leave the translation cache unchanged.

Click **重试未完成内容** to retry only the parts that failed. When Google rate-limits requests, the extension can use a fallback service. Results identify the actual provider. Fallback translations stay out of the selected engine’s cache.

### Privacy and settings

- Full-page translation starts manually by default. Choose automatic selection translation, click to translate, or off. New installations default to automatic selection translation. Updates preserve your previous choice. Sensitive sites and sites marked **从不** disable automatic translation and the **译** button. Right-click commands for a selection or paragraph remain available when selection translation is off.
- The extension sends text directly to translation providers. Comparison and retries may also send text to Google Translate (Free) or MyMemory. The extension skips input fields and editable areas. Ordinary page text can still contain personal information.
- Keys stay on your device and go only to the corresponding provider. Chrome Sync can sync custom glossary entries to your Google account. The local cache and its exported files contain source text and translations. See the [privacy policy](PRIVACY_POLICY.md).

## Development

**开发与测试** · [更新记录 / Changelog](#changelog)

原生 JavaScript 和 Manifest V3，无需构建。克隆后按上面的手动安装步骤加载项目根目录。修改后在扩展管理页点「重新加载」，再刷新测试网页。从 1.5.9 起，点击弹窗底部的「去 GitHub 查看」即可在新标签页打开项目仓库。

The extension uses plain JavaScript and Manifest V3. No build step is required. Load the cloned directory as an unpacked extension. After editing, reload the extension and refresh the test page. Starting with v1.5.9, click **去 GitHub 查看** at the bottom of the popup to open the project on GitHub in a new tab.

```sh
git clone https://github.com/XX888QM/clean-translate-extension.git
cd clean-translate-extension
node tests/run-tests.js
```

可选的浏览器测试需要本机已安装 Playwright 和完整 Chromium。测试使用临时浏览器配置和模拟网络。可在命令后追加解压后的扩展目录。

The optional browser suite requires Playwright and a full Chromium installation. It uses a temporary profile and simulated network responses. To test a release ZIP, extract it and pass the extension directory as an argument.

```sh
node tests/browser-regressions.js
```

| 文件 / File | 用途 | Purpose |
| --- | --- | --- |
| [manifest.json](manifest.json) | 扩展入口、权限和快捷键 | Entry points, permissions, and shortcuts |
| [content.js](content.js) | 遍历文本节点、还原原文、处理动态网页 | Walk text nodes, restore originals, and track page updates |
| [background.js](background.js) | 调用引擎、管理缓存和校对术语 | Route requests, maintain the cache, and apply glossary corrections |
| [site-policy.js](site-policy.js) | 识别敏感网站 | Identify sensitive sites |
| [popup.html](popup.html) · [popup.js](popup.js) | 弹窗界面与设置 | Popup controls and preferences |
| [tests/](tests/) | 回归测试 | Regression tests |

### 权限与存储 / Permissions and storage

| 权限 / Permission | 用途 | Purpose |
| --- | --- | --- |
| `activeTab` | 操作当前标签页 | Work with the active tab |
| `storage` | 保存设置、密钥和术语 | Store preferences, credentials, and glossary entries |
| `contextMenus` | 添加整页、段落和划词翻译菜单 | Add page, paragraph, and selection commands to the context menu |
| `alarms` | 定期清理缓存 | Schedule cache cleanup |
| `<all_urls>` | 在允许的网页上加载内容脚本 | Load the content script on eligible pages |

扩展按需读取内存和 IndexedDB 缓存。清理时先移除超过 30 天未使用的记录，再按最近使用时间淘汰超出约 50 MB 的部分。

The extension reads from memory and IndexedDB on demand. Cleanup removes entries unused for more than 30 days, then evicts the least recently used entries until the cache fits within roughly 50 MB.

## Changelog

[更新记录 / Releases](https://github.com/XX888QM/clean-translate-extension/releases) · [中文](#中文) · [English](#english)

### v1.6.0

- 新增点击「译」才发起划词翻译的模式，以及右键「翻译本段」。两种方式均可使用默认免费引擎。
- 保护隐藏文字、编辑区和已设为「从不」的网站。网页更换正文后，悬停查看原文和划词翻译仍可用。
- 改进残缺译文检测、缓存导入、术语校对和多窗口设置保存。术语表支持键盘操作。

- Added click-to-translate and a paragraph command in the context menu. Both work with the default free engine.
- Improved handling of hidden content, editable areas, and sites marked **从不**. Hover and selection tools keep working when a page replaces its body.
- Improved detection of incomplete translations, cache imports, glossary corrections, and settings saved across windows. The glossary is now keyboard accessible.

### v1.5.9

- 在弹窗底部新增「去 GitHub 查看」链接，提高浅色和深色模式下提示文字的对比度。
- 修复翻译过程中网页替换正文后无法重试的问题。缓存导入会显示实际写入和跳过的条数。
- 「全部手动」改为「默认手动」，明确提示网站例外。右键翻译时，选区过短或过长会提示字数范围。

- Added a keyboard-accessible GitHub link and improved text contrast in light and dark modes.
- Fixed retries when a page replaces its body during translation. Cache imports now report how many entries were saved and skipped.
- Clarified site exceptions in manual mode. The context menu now explains the selection length limit when it applies.

### v1.5.8

- 修复 MyMemory 自动识别源语言的问题。长文本按每段不超过 500 个 UTF-8 字节拆分，所有分段成功后再替换原文。
- Google 免费翻译受限时会等待重试或使用备用服务。超时保留同组已完成的条目，划词对比复用备用结果。
- 新增「检测主备连接」和「网站偏好列表」，分别提示限流、网络错误、超时和服务不可用。敏感站点仍禁用自动翻译。

- Fixed source-language detection in MyMemory. Long text is split into segments of up to 500 UTF-8 bytes. The original stays in place until all segments succeed.
- Added backoff and fallback for Google rate limits. A timeout preserves completed items in the batch. Selection comparisons reuse fallback results.
- Added connection diagnostics and a site preference list. Errors distinguish rate limits, network problems, timeouts, and service outages. Automatic translation stays off on sensitive sites.

<details>
<summary>历史版本 / Earlier versions</summary>

### v1.5.7

- 自动翻译跳过输入框、富文本和隐藏区域，整页翻译跳过嵌套代码。还原时取消任务，保留网页后来更新的文字、属性和标题，修复单字及全大写译文还原遗漏。
- 支持空首屏、后加载正文、原节点更新、折叠展开，以及将中文选区和标签译为其他语言。弹窗缺少网址时也能管理当前网站偏好。
- 所有标签页共享 8 个网络请求名额，多行文本逐行校验。缓存按需读取，清除操作让所有标签页中的旧缓存和待写结果失效。旧记录补记一次访问时间后正常过期。

- Skipped editable and hidden content during automatic translation and nested code during page translation. Restoring the original cancels pending work, handles single characters and uppercase text, and preserves newer page edits.
- Added support for delayed content, updates to existing nodes, expanded sections, and translating Chinese selections and labels into other languages. Site preferences work even when the popup cannot access the tab URL.
- Limited network requests to eight across tabs, validated multi-line responses line by line, and loaded cache entries on demand. Clearing the cache invalidates pending writes across tabs. Older entries receive a timestamp once so they can expire.

### v1.5.6

- 支持单段精译预览、划词纠错和术语同步提示。术语修改依次保存，修正重复扩写和缩短替换问题。
- 可测试已保存的引擎配置，查看整页和划词结果的实际来源。测试不使用备用服务或缓存，错误提示会隐藏服务响应正文。

- Added paragraph previews, selection corrections, and a sync notice. Glossary edits are saved in order, with fixes for repeated and shortened replacements.
- Added direct tests for saved credentials and provider labels for page and selection results. Tests bypass fallback services and caches. Errors omit provider response bodies.

### v1.5.5

- 区分成功、部分完成和失败，支持重试未完成内容或绕过缓存重新翻译。缓存按语言和引擎隔离，排除失败结果及备用译文。
- 长段落分片翻译后完整回写。切换双语模式直接重绘，切换语言或引擎作废旧结果。划词气泡支持复制、滚动和按 Esc 关闭。

- Added partial results, targeted retries, and a cache bypass. Caches are separate for each language and engine and exclude failures and fallback results.
- Reassembled long paragraphs before displaying them. Bilingual mode reuses existing translations. Changing languages or engines invalidates old results. Selection popups support copying, scrolling, and Esc to close.

### v1.5.4

- 新安装默认手动翻译，保留升级前明确设置的自动翻译偏好。手动翻译不再修改站点偏好。隐私政策补充划词对比和备用服务的数据流向。
- 自动划词仅接受真实用户操作。后台校验发送方，限制每条 1,500 个字符、每批 200 条和 20,000 个字符，并限制各标签页的请求量与动态文本量。

- Made manual translation the default for new installs, preserved existing automatic preferences, and separated manual actions from site settings. Updated privacy disclosures for comparisons and fallbacks.
- Required user input for automatic selection translation. Added sender validation, per-tab budgets, and limits of 1,500 characters per item, 200 items and 20,000 characters per batch.

### v1.5.3

- 新增划词开关，敏感站点暂停自动划词并说明原因。更新自动翻译名单操作提示，目标语言从 5 种扩展到 15 种。
- 支持修改快捷键和深色浮层，修正错误图标，改进控件的无障碍标签和本页统计。

- Added a selection toggle, disabled automatic selection on sensitive sites, clarified site controls, and expanded target languages from 5 to 15.
- Added a shortcut settings link and dark overlays. Fixed error icons and improved accessibility labels and page statistics.

### v1.5.2

- 敏感站点保护优先于历史自动翻译偏好。还原或切换语言后丢弃旧请求结果。浏览器存储不可用时仍可继续翻译。
- 预编译术语规则，统一语言和引擎配置，合并重复请求。缺少密钥时给出提示，回归测试改为调用实际源码。

- Gave sensitive-site protection priority over saved preferences. Discarded stale responses after restore or language changes. Translation can continue when persistent storage is unavailable.
- Precompiled glossary rules, centralized engine and language settings, removed duplicate requests, and added missing-key notices. Regression tests now exercise the implementation directly.

### v1.5.1

- 新增 15 秒请求超时和取消。缓存按最近访问时间清理，保留 30 天和约 50 MB 的限制，定时任务负责清理。
- 限制引擎配置访问，校验语言和引擎，隐藏错误正文。优化动态页面的内存与缓存复用，支持并行术语校对，修复连续删除术语时的错删。

- Added a 15-second timeout and request cancellation. Scheduled cleanup uses last access times, a 30-day retention period, and a cache budget of roughly 50 MB.
- Restricted engine settings access, validated languages and engines, and hid error bodies. Improved memory and cache reuse on dynamic pages, parallelized glossary corrections, and fixed rapid deletion of glossary entries.

### v1.5.0

- 重构翻译核心和弹窗，支持 9 个引擎、内存与 IndexedDB 两级缓存、三种翻译模式和网站偏好。
- Reworked translation and the popup with nine engines, memory and IndexedDB caches, three translation modes, and site preferences.

### v1.2.2

- 增加限流保护和自动重试，扩充技术术语表，修复并发翻译问题。
- Added rate-limit handling and retries, expanded the technical glossary, and fixed concurrent translation issues.

</details>

## 参与贡献 / Contributing

欢迎通过 [Issues](https://github.com/XX888QM/clean-translate-extension/issues) 报告问题。请附上 Chrome 版本、复现步骤和预期结果，去除网页隐私内容与密钥。提交改动前请运行回归测试。

Report problems in [Issues](https://github.com/XX888QM/clean-translate-extension/issues) with your Chrome version, steps to reproduce, and expected result. Remove private page content and credentials. Run the regression suite before submitting changes.

## 许可 / License

本项目采用 [MIT 许可证](LICENSE)。This project is licensed under the [MIT License](LICENSE).
