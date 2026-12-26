# Privacy Policy for YX Clean Translator / YX 纯净网页翻译隐私政策

**Last updated / 最后更新日期:** December 26, 2026

---

## English Version

YX Clean Translator ("we", "our", or "us") is committed to protecting your privacy. This Privacy Policy explains how our Chrome extension handles your information.

### 1. Data Collection and Usage

**We do not operate any server, and we do not collect, store, or transmit any of your personal data to our own infrastructure.**

*   **No Personal Information:** We do not collect your name, email address, or any other personally identifiable information.
*   **No General Browsing History:** We do not build or share a history of the websites you visit. If you explicitly set a per-site preference, that domain and your `auto` / `never` choice are stored locally so the preference can work.
*   **Local Processing:** Most extension settings (translate mode, engine choice, API keys, site preferences, translation cache) are stored locally on your device using Chrome's `storage.local` API and IndexedDB. This data never leaves your browser, except for the third-party translation requests described in Section 2.

Chrome Web Store data categories handled by the extension are **authentication information** (API keys), **website content** (translatable page text, the page title, and supported label or hint attributes), and **web history** (domains explicitly saved in per-site preferences). These items are used only to provide the extension's translation and preference features.

### 2. Third-Party Translation Services

To provide translation functionality, **text content from the webpages you translate** is sent to the selected translation engine. Depending on the enabled comparison and fallback behavior, the same text may also be sent to Google Translate (Free) and, if Google fails, MyMemory:

| Engine | Endpoint | When data is sent |
|---|---|---|
| **Google Translate (Free)** *(default engine)* | `translate.googleapis.com` | When selected, for comparison with another engine, as a fallback, or when you run the combined connection test |
| **Google Cloud Translation** | `translation.googleapis.com` | Only if you provide a Google Cloud API key and select this engine |
| **DeepL** | `api-free.deepl.com` / `api.deepl.com` | Only if you provide a DeepL API key and select this engine |
| **Baidu Translate** | `fanyi-api.baidu.com` | Only if you provide a Baidu AppID + key and select this engine |
| **OpenAI** | `api.openai.com` | Only if you provide an OpenAI API key and select this engine |
| **Anthropic Claude** | `api.anthropic.com` | Only if you provide a Claude API key and select this engine |
| **DeepSeek** | `api.deepseek.com` | Only if you provide a DeepSeek API key and select this engine |
| **MiniMax** | `api.minimax.chat` | Only if you provide a MiniMax API key and select this engine |
| **Zhipu GLM** | `open.bigmodel.cn` | Only if you provide a GLM API key and select this engine |
| **MyMemory** *(fallback)* | `api.mymemory.translated.net` | When Google Free translation fails or is rate-limited, or when you run the combined connection test |

When you select an engine other than Google Translate (Free), selection comparison sends the selected text to both services. If your chosen engine fails, the extension may retry page text with Google Translate (Free). If Google Translate (Free) fails or is rate-limited, page text or selected text may go to MyMemory in segments of up to 500 UTF-8 bytes each. The extension never forwards API keys to fallback services.

In click-to-translate mode, selecting text only displays a button. The extension checks that the selection is still current before sending it when you click the button. Opening the context menu does not send text for paragraph translation. Choosing **翻译本段** sends the visible text of the current paragraph (up to 20,000 characters) through the selected engine and the fallback path described above. If the extension has already translated that paragraph, it uses the original text. The result appears in a popup without replacing the page or adding an entry to the translation cache.

What is sent to the selected engine:

*   The **translatable page text, page title, and supported label or hint attributes** of pages you choose to translate (or pages auto-translated according to your settings).
*   Your **API key** for the selected engine (sent to that engine only, transmitted over HTTPS).
*   The extension does not attach the website's cookies or your account identifier. The text itself may contain personal information.

Text typed into `<input>` / `<textarea>` controls and editable text inside `contenteditable` elements is excluded from translation requests. Labels or hint attributes on otherwise supported elements may still be translated. You should remain cautious on pages that display sensitive information as ordinary page text (e.g., personal data or financial details); sites recognized as sensitive by the extension are not auto-translated, and you can set any site to "never" in site preferences.

The single connection test sends only the word `Hello` to the selected engine. The combined test checks the selected engine, Google Translate (Free) and MyMemory separately, without duplicating a service. Both tests use the same fixed word, send no webpage text and do not write to the translation cache. Only the selected engine receives its own saved credentials if required. MyMemory receives no credentials.

Paragraph refinement sends the selected paragraph's original text to the AI engine you explicitly choose; it previews results before you confirm replacing page text and does not use fallback services. Saving a correction as a glossary entry requires explicit confirmation and uses Chrome Sync as described below.

Each third-party service has its own privacy policy that governs how they process the data you send through this extension. Please consult their respective policies:

*   [Google Privacy Policy](https://policies.google.com/privacy)
*   [DeepL Privacy Policy](https://www.deepl.com/privacy)
*   [Baidu Translate Privacy Policy](https://fanyi.baidu.com/static/translation/widget/help.html)
*   [OpenAI Privacy Policy](https://openai.com/policies/privacy-policy)
*   [Anthropic Privacy Policy](https://www.anthropic.com/legal/privacy)
*   [DeepSeek Privacy Policy](https://www.deepseek.com/privacy)
*   [MiniMax Privacy Policy](https://www.minimaxi.com/privacy)
*   [Zhipu AI Privacy Policy](https://open.bigmodel.cn/usercenter/agreement)
*   [MyMemory Privacy Policy](https://mymemory.translated.net/doc/usagelimits.php)

### 3. Local Data Storage

*   **`chrome.storage.local`** stores the page and selection translation modes, target language, selected engine, API keys, site preferences (domain plus `auto` / `never` choice), a local cache version number, and migrated legacy settings. This data stays on your device.
*   **IndexedDB (`yx-translate-cache`)** stores source text fragments, target language, engine, translations and last access times to reduce repeat requests. Entries unused for 30 days and the oldest entries above a combined size of about 50 MB are removed during cleanup. Clearing the cache or importing valid entries invalidates older in-memory results and pending writes in open tabs. If you export the cache, the downloaded JSON file contains original text and translations. Clearing the cache does not delete files you exported.
*   **`chrome.storage.sync`** is used for **user-defined glossary entries only** (`user_glossary`). Because this uses Chrome Sync, those glossary entries will be synchronized to your Google account if you are signed in to Chrome with sync enabled, and may be transmitted to and stored on Google's servers as part of Chrome Sync. If you do not want your custom glossary synced, sign out of Chrome Sync or disable the "Extensions" category in Chrome Sync settings. **No API keys or browsing data are stored in `chrome.storage.sync`.**

### 4. Permissions

Our extension requests the following permissions:

*   **`activeTab`**: Access to the current tab's content when you initiate a translation or open the popup.
*   **`storage`**: Save your preferences, API keys, glossary, and translation cache.
*   **`contextMenus`**: Add commands for translating a selection, a paragraph, or a full page.
*   **`alarms`**: Run a daily background task that cleans up expired cache entries.
*   **`<all_urls>` content script**: The script runs on matching webpages to read local settings and decide whether translation is enabled. By default, opening a page does not start a full-page translation. Selection translation has three modes. Automatic mode sends eligible selections to the services listed in Section 2 and is the default for new installations. Click mode requires a click on the translation button. Off disables both behaviors. Updates preserve the earlier selection preference. When you start a page translation or enable automatic page translation, new or updated content on that page can also be translated until you restore the original. On sensitive sites and sites marked "never", the extension disables automatic page, selection and dynamic translation, and hides the selection button. You can still explicitly translate the page once, or right-click a paragraph or selection outside an editor.

### 5. Limited Use

We use and transfer data only as needed to provide the extension's translation, comparison, fallback, storage, and preference features. We do not sell user data, use it for advertising or credit decisions, or allow our staff to read it. The use of information received from Google APIs will adhere to the Chrome Web Store User Data Policy, including Limited Use requirements.

### 6. Changes to This Policy

We may update our Privacy Policy from time to time. We will notify you of any changes by posting the new Privacy Policy on this page.

### 7. Contact Us

If you have any questions about this Privacy Policy, please contact us through: https://github.com/XX888QM/clean-translate-extension/issues

---

## 中文版 (Chinese Version)

YX 纯净网页翻译（以下简称"我们"）致力于保护您的隐私。本隐私政策说明了我们的 Chrome 扩展程序如何处理您的信息。

### 1. 数据收集与使用

**我们不运营任何服务器，也不会向自己的基础设施收集、存储或传输您的任何个人数据。**

*   **无个人信息**：我们不会收集您的姓名、电子邮件地址或任何其他个人身份信息。
*   **无通用浏览记录**：我们不会建立或共享您的网站访问历史。只有当您明确设置单站偏好时，该域名及 `自动` / `从不` 选项才会保存在本地，以便偏好生效。
*   **本地处理**：扩展的大部分设置（翻译模式、引擎选择、API 密钥、网站偏好、翻译缓存）均通过 Chrome 的 `storage.local` 与 IndexedDB 存储在您的设备本地。除第 2 节描述的第三方翻译请求外，这些数据不会离开您的浏览器。

按照 Chrome 应用商店的数据分类，本扩展会处理**身份验证信息**（API 密钥）、**网站内容**（可翻译的页面文本、页面标题及受支持的标签或提示属性）和**网络记录**（明确保存为单站偏好的域名）。这些数据仅用于提供翻译与偏好功能。

### 2. 第三方翻译服务

为了提供翻译功能，**您选择翻译的网页文本**会发送给所选翻译引擎。根据已启用的对比和回退行为，同一文本还可能发送给 Google 免费翻译；若 Google 也失败，则可能发送给 MyMemory：

| 引擎 | 接口域名 | 何时发送数据 |
|---|---|---|
| **Google 翻译（免费版）**（默认引擎） | `translate.googleapis.com` | 选中时使用，也用于划词对比、翻译回退和您主动发起的主备连接检测 |
| **Google Cloud 翻译** | `translation.googleapis.com` | 仅在您提供 Google Cloud API 密钥并选择此引擎时 |
| **DeepL** | `api-free.deepl.com` / `api.deepl.com` | 仅在您提供 DeepL API 密钥并选择此引擎时 |
| **百度翻译** | `fanyi-api.baidu.com` | 仅在您提供百度 AppID 与密钥并选择此引擎时 |
| **OpenAI** | `api.openai.com` | 仅在您提供 OpenAI API 密钥并选择此引擎时 |
| **Anthropic Claude** | `api.anthropic.com` | 仅在您提供 Claude API 密钥并选择此引擎时 |
| **DeepSeek** | `api.deepseek.com` | 仅在您提供 DeepSeek API 密钥并选择此引擎时 |
| **MiniMax** | `api.minimax.chat` | 仅在您提供 MiniMax API 密钥并选择此引擎时 |
| **智谱 GLM** | `open.bigmodel.cn` | 仅在您提供 GLM API 密钥并选择此引擎时 |
| **MyMemory**（备选） | `api.mymemory.translated.net` | Google 免费翻译失败或受限时使用，也用于您主动发起的主备连接检测 |

选择 Google 免费翻译以外的引擎时，划词对比会把所选文本同时发送给该引擎与 Google 免费翻译。所选引擎失败后，扩展可能将网页文本交给 Google 免费翻译重试。Google 免费翻译失败或受限时，网页或划词文本可能分段发送给 MyMemory，每段最多 500 个 UTF-8 字节。扩展不会向备用服务转发 API 密钥。

在点击翻译模式下，选中文字只会显示「译」按钮。点击后，扩展会重新核对选区，再发送划词翻译请求。打开右键菜单不会发送段落翻译请求。选择「翻译本段」后，扩展会把当前段落的可见文字（最多 20,000 个字符）交给所选引擎，失败时可能使用上文列出的备用服务。如果该段已由扩展翻译，则使用原文。译文仅在浮层中显示，不替换网页内容，也不写入翻译缓存。

发送给所选引擎的内容：

*   您选择翻译的页面上的**可翻译文本、页面标题及受支持的标签或提示属性**（或根据您的设置被自动翻译的页面）。
*   所选引擎对应的 **API 密钥**（仅发送给该引擎，全程 HTTPS 传输）。
*   扩展不会额外附加原网站的 Cookie 或您的账号标识。待翻译的文字本身可能含有个人信息。

用户在 `<input>` / `<textarea>` 中输入的内容，以及 `contenteditable` 元素内的可编辑文本**不会**进入翻译请求；其他受支持元素的标签或提示属性仍可能被翻译。对于以普通页面文本形式显示的敏感信息（例如个人资料、财务数据等），您仍应谨慎；被扩展识别为敏感的站点不会自动翻译，也可通过“网站偏好”将任意站点设为“从不翻译”。

「测试连接」只检测所选引擎。「检测主备连接」分别检测所选引擎、Google 免费翻译和 MyMemory，相同服务只检测一次。两种检测都使用固定短词 `Hello`，不发送网页内容，也不写入翻译缓存。只有需要凭证的所选引擎会收到它自己的已保存凭证，MyMemory 不会收到任何凭证。

「精译本段」会将该段原文发送至您明确选择的 AI 引擎，先预览、确认后才替换网页，不使用备用服务。将纠错保存为术语需要明确确认，并按下文说明使用 Chrome 同步存储。

各第三方服务有各自的隐私政策，您发送的数据由其自行处理，请分别参考：

*   [Google 隐私政策](https://policies.google.com/privacy)
*   [DeepL 隐私政策](https://www.deepl.com/privacy)
*   [百度翻译使用说明](https://fanyi.baidu.com/static/translation/widget/help.html)
*   [OpenAI 隐私政策](https://openai.com/policies/privacy-policy)
*   [Anthropic 隐私政策](https://www.anthropic.com/legal/privacy)
*   [DeepSeek 隐私政策](https://www.deepseek.com/privacy)
*   [MiniMax 隐私政策](https://www.minimaxi.com/privacy)
*   [智谱 AI 用户协议](https://open.bigmodel.cn/usercenter/agreement)
*   [MyMemory 使用条款](https://mymemory.translated.net/doc/usagelimits.php)

### 3. 本地数据存储

*   **`chrome.storage.local`**：存储整页和划词翻译模式、目标语言、所选引擎、API 密钥、网站偏好（域名及 `自动` / `从不` 选项）、本地缓存版本号以及旧版兼容设置。数据仅保留在您的设备本地。
*   **IndexedDB（`yx-translate-cache`）**：存储原文片段、目标语言、引擎、译文和最近访问时间，减少重复请求。清理时移除超过 30 天未访问的条目，总体积超过约 50 MB 时优先移除最久未访问的条目。清除缓存或导入有效记录时，已打开标签页中的旧内存缓存和待写入的旧结果会失效。手动导出的 JSON 文件含有原文和译文，清除缓存不会删除已经导出的文件。
*   **`chrome.storage.sync`** **仅**用于您自定义的术语表（`user_glossary`）。由于该 API 会通过 Chrome Sync 同步，如果您当前已登录 Chrome 并开启了同步功能，您自定义的术语条目会被同步到您的 Google 账号，并可能作为 Chrome Sync 数据被传输并存储在 Google 服务器上。如果您不希望同步术语表，请退出 Chrome Sync 或在 Chrome 同步设置中关闭"扩展程序"分类。**API 密钥和浏览数据不会写入 `chrome.storage.sync`。**

### 4. 权限说明

本扩展程序申请以下权限：

*   **`activeTab`**：在您启动翻译或打开 popup 时访问当前标签页内容。
*   **`storage`**：保存偏好、API 密钥、术语表与翻译缓存。
*   **`contextMenus`**：在右键菜单中添加「翻译选中文本」「翻译本段」和「翻译整个页面」选项。
*   **`alarms`**：每天后台执行一次过期缓存清理任务。
*   **`<all_urls>` 内容脚本**：脚本会在匹配网页上读取本地设置并判断是否启用翻译。默认打开页面时不会自动翻译整页。划词翻译有三种模式。新安装默认「选中即翻译」，普通网页上符合条件的选中文字可能发送给第 2 节所列服务。点击模式仅在点击「译」后发起划词请求。「关闭」会停用这两种行为。升级会保留先前的划词偏好。您手动翻译整页或开启自动翻译后，在还原前，页面新出现或更新的可翻译内容也可能被翻译。在敏感站点和设为“从不”的网站，整页、划词及动态内容的自动翻译均停用，也不会显示「译」按钮。您仍可明确发起一次整页翻译，或通过右键菜单翻译编辑区外的段落或选中文字。

### 5. 有限使用

我们仅在提供本扩展的翻译、对比、回退、存储与偏好功能所必需的范围内使用和传输数据。我们不会出售用户数据，不会将其用于广告或信用判断，也不会允许我们的工作人员读取这些数据。通过 Google API 获得的信息将遵守 Chrome 应用商店用户数据政策，包括有限使用要求。

### 6. 政策变更

我们可能会不时更新本隐私政策。如有更改，我们将在本页面发布新的隐私政策以通知您。

### 7. 联系我们

如果您对本隐私政策有任何疑问，请通过以下地址联系我们：https://github.com/XX888QM/clean-translate-extension/issues
