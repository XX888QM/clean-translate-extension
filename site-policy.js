// 敏感域名/协议判定（纯函数，便于测试）：本地文件、本机、私网、含敏感关键词的 host
// 默认不【自动】翻译，避免把网银/邮箱/内网后台等明文内容自动外发第三方接口；用户仍可手动翻译
function isSensitiveHost(hostname, protocol) {
    if (protocol === 'file:') return true;
    if (!hostname) return false;
    const host = hostname.toLowerCase().replace(/\.$/, '');
    if (!host.includes('.') && !host.includes(':')) return true;
    if (host === '[::]' || host === 'home.arpa' || host.endsWith('.home.arpa')) return true;
    const mapped = host.match(/^\[::ffff:([a-f\d]{1,4}):([a-f\d]{1,4})\]$/);
    if (mapped) {
        const high = parseInt(mapped[1], 16);
        const low = parseInt(mapped[2], 16);
        return isSensitiveHost([high >> 8, high & 255, low >> 8, low & 255].join('.'), protocol);
    }
    // 本机 / 环回
    if (host === 'localhost' || host.endsWith('.localhost')) return true;
    if (host === '0.0.0.0') return true;
    if (/^127\./.test(host)) return true;                  // 127.0.0.0/8 整段环回
    if (host === '::1' || host === '[::1]') return true;
    // 内网保留域名
    if (host.endsWith('.local') || host.endsWith('.internal') || host.endsWith('.lan')) return true;
    // 私有 / 链路本地 IPv4 段
    if (/^10\.\d+\.\d+\.\d+$/.test(host)) return true;                  // 10.0.0.0/8
    if (/^192\.168\.\d+\.\d+$/.test(host)) return true;                // 192.168.0.0/16
    if (/^172\.(1[6-9]|2\d|3[01])\.\d+\.\d+$/.test(host)) return true;  // 172.16.0.0/12
    if (/^169\.254\.\d+\.\d+$/.test(host)) return true;                // 169.254.0.0/16 链路本地
    // 私有 / 链路本地 IPv6（hostname 带方括号）：ULA fc00::/7、link-local fe80::/10
    if (/^\[f[cd]/.test(host)) return true;
    if (/^\[fe[89ab]/.test(host)) return true;
    // 含敏感关键词的域名（网银/登录/账户/后台/钱包/支付/邮箱）
    const SENSITIVE_KEYWORDS = [
        'bank', 'login', 'signin', 'account', 'admin', 'wallet', 'payment', 'paypal',
        'mail', 'email', 'webmail', 'inbox', 'outlook', 'proton'
    ];
    return SENSITIVE_KEYWORDS.some(kw => host.includes(kw));
}

function alternateSiteHost(hostname) {
    return hostname.endsWith('.') ? hostname.slice(0, -1) : hostname + '.';
}

function sitePreferenceForHost(preferences, hostname) {
    if (!preferences || !hostname) return;
    const read = key => preferences instanceof Map ? preferences.get(key) :
        Object.hasOwn(preferences, key) ? preferences[key] : undefined;
    return read(alternateSiteHost(hostname)) === 'never' ? 'never' : read(hostname);
}

function resolveSelectionMode({ selection_translate_mode: mode, selection_translate_enabled: enabled }) {
    if (mode === 'click') return 'click';
    if (mode !== undefined && mode !== 'auto') return 'off';
    return enabled === undefined || enabled === true ? 'auto' : 'off';
}

if (typeof module !== "undefined" && module.exports) module.exports = { isSensitiveHost, sitePreferenceForHost, alternateSiteHost, resolveSelectionMode };
