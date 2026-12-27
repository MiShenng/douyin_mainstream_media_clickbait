(profile, action) => {
    const [mode, anchor] = action.split(":");
    const stop = message => JSON.stringify({stop: message});
    if (location.origin + location.pathname.replace(/\/$/, "") !== profile ||
        new URL(location.href).searchParams.has("modal_id") ||
        !document.title.includes("人民日报")) return stop("目标主页不符，未读取其他页面");
    const visible = el => el && el.getClientRects().length > 0;
    const text = el => (el?.innerText || "").trim();
    const prompt = [...document.querySelectorAll(
        '[role="dialog"], [data-e2e="login-modal"], #captcha_container, iframe[src*="captcha"]'
    )].find(visible);
    if (prompt || /安全验证|访问过于频繁|验证码/.test(document.title))
        return stop("页面有弹窗或验证，请在 Edge 核对");
    if (action !== "inspect" && document.visibilityState === "hidden")
        return JSON.stringify({hidden: true});
    const list = document.querySelector('[data-e2e="user-post-list"]');
    const author = document.querySelector('[data-e2e="user-info"], [data-e2e="user-detail"], [data-e2e="user-unique-id"]');
    const handle = /抖音号[：:]\s*rmrbxmt\b/i.test(text(author));
    let links = list ? [...list.querySelectorAll('a[href]')].filter(a =>
        a.origin === location.origin && /^\/(video|note|slides)\/\d+\/?$/.test(a.pathname)) : [];
    if (!handle || !list) return stop("未识别人民日报抖音号或作品列表");
    const notices = [...(list?.querySelectorAll(
        ':scope > div, :scope > span, :scope > p, :scope > button, :scope > a, :scope > footer, [role="alert"]'
    ) || [])].filter(e => visible(e) && !e.querySelector('a[href*="/video/"],a[href*="/note/"],a[href*="/slides/"]'));
    if (notices.some(e => /^(?:请先登录|登录后.{0,10}(?:更多|作品)|访问频繁|操作过于频繁|安全验证|请完成验证)/.test(text(e))))
        return stop("列表出现登录、验证或访问限制");
    if (list && !links.some(visible)) {
        const info = text(list);
        if (/验证|访问受限|频繁|稍后再试/.test(info)) return stop("列表提示验证、访问受限或稍后再试");
        if (/登录/.test(info)) return stop("列表提示需要登录");
        if (/网络不佳|网络异常|网络错误|网络开小差|检查网络/.test(info)) return stop("列表提示网络异常");
        if (/异常|重试|加载失败/.test(info)) return stop("列表提示加载失败或重试，未提供明确原因");
    }
    if (anchor) {
        const index = links.findLastIndex(a => a.pathname === anchor);
        if (mode === "scroll") {
            if (index >= 0 && visible(links[index])) {
                let container = list;
                while (container && !(container.scrollHeight > container.clientHeight &&
                    /^(auto|scroll)$/.test(getComputedStyle(container).overflowY))) {
                    container = container.parentElement;
                }
                if (container && index === links.length - 1) {
                    container.scrollTo({top: container.scrollHeight, behavior: "instant"});
                } else {
                    links[index].scrollIntoView({block: "end", behavior: "instant"});
                }
                return JSON.stringify({scrolled: true});
            }
            return stop("上批滚动锚点消失，已保存当前进度");
        }
        if (index >= 0 && links.findIndex(a => a.pathname === anchor) === index)
            links = links.slice(Math.max(0, index - 4));
    }
    links = links.filter(visible);
    const sample = links.find(a => a.pathname.startsWith("/video/"));
    function cardNode(link) {
        const li = link?.closest("li");
        return li && list.contains(li) ? li : link;
    }
    const first = cardNode(sample);
    if (action === "inspect") {
        const attrs = [...(first?.querySelectorAll("[data-e2e]") || [])].map(e => e.dataset.e2e);
        const scroll = [];
        for (let p = list; p; p = p.parentElement) {
            if (p.scrollHeight > p.clientHeight + 1)
                scroll.push([p.tagName, getComputedStyle(p).overflowY, p.scrollTop, p.clientHeight, p.scrollHeight]);
        }
        const path = first?.querySelector("svg path");
        const shape = [];
        if (path?.getTotalLength) {
            const length = path.getTotalLength();
            for (let i = 0; i < 16; i++) {
                const p = path.getPointAtLength(length * i / 16);
                shape.push([Math.round(p.x), Math.round(p.y)]);
            }
        }
        const area = list;
        const statuses = [...area.querySelectorAll('div, span, button, a, p')]
            .filter(e => !e.children.length && !e.closest("li") && visible(e))
            .map(e => text(e).match(/^(?:登录后.{0,6}(?:更多|作品)|加载更多|查看更多|展开更多|下一页|暂时没有更多|没有更多|加载中|网络异常|加载失败|点击重试|重试|请先登录|访问频繁|操作过于频繁|安全验证|到底了)/)?.[0])
            .filter(Boolean).map(t => t.startsWith("登录后") ? "需要登录" : t).slice(0, 10);
        return JSON.stringify({handle, list: !!list, links: links.length, attrs,
            visibility: document.visibilityState, statuses, focus: document.hasFocus(),
            anchorCount: list.querySelectorAll("a[href]").length,
            itemCount: list.querySelectorAll("li").length,
            imageCount: list.querySelectorAll("img").length,
            posting: !!list.querySelector('[data-e2e="user-post-item"]'),
            requiresLogin: /登录后|请先登录/.test(text(list)),
            loadError: /异常|重试|网络不佳|加载失败|操作频繁/.test(text(list)),
            sibling: list.nextElementSibling?.tagName, children: list.childElementCount,
            listBottom: list.getBoundingClientRect().bottom,
            scroll, shape, viewport: innerHeight, lastBottom: links.at(-1)?.getBoundingClientRect().bottom,
            hasTitle: !!sample?.title, hasImageAlt: !!first?.querySelector("img[alt]")?.alt,
            lines: text(first).split("\n").map(t => t.length)});
    }
    if (!handle || !list || !links.length) return stop("未识别人民日报抖音号或作品列表");
    if (mode !== "read") return stop("未知操作");
    const cards = [];
    for (const link of links) {
        const path = link.pathname;
        if (!path.startsWith("/video/")) {
            cards.push({path});
            continue;
        }
        const item = cardNode(link);
        const heading = item.querySelector('[data-e2e="video-desc"], [data-e2e="video-title"]');
        const alt = item.querySelector("img[alt]")?.alt || "";
        const title = text(heading) || link.title || alt.replace(/^人民日报[：:]\s*/, "");
        const card = {path, title, date: text(item.querySelector('[data-e2e="video-publish-time"], time'))};
        const firstLine = text(item).split("\n")[0].trim();
        if (item.querySelector("svg") && /^\d[\d,]*(?:\.\d+)?[万亿]?\+?$/.test(firstLine))
            card.profile_count_raw = firstLine;
        const metrics = {likes: "点赞", comments: "评论", favorites: "收藏",
            shares: "分享", forwards: "转发", plays: "播放"};
        for (const [field, label] of Object.entries(metrics)) {
            const metric = item.querySelector('[data-e2e="video-' + field.replace(/s$/, "") + '-count"]');
            const value = text(metric);
            if (/^\d[\d,]*(?:\.\d+)?[万亿]?\+?$/.test(value)) card[field] = value;
            else {
                const labeled = item.querySelector('[aria-label^="' + label + '"]');
                const found = labeled?.getAttribute("aria-label").slice(label.length)
                    .match(/^[：:\s]*(\d[\d,]*(?:\.\d+)?[万亿]?\+?)$/);
                if (found) card[field] = found[1];
            }
        }
        cards.push(card);
    }
    const end = [...list.querySelectorAll('footer, [data-e2e="list-end"], :scope > div, :scope > span')]
        .some(el => !el.children.length && visible(el) && /^(?:暂时)?没有更多(?:作品|内容)?了?[~～。！!]*$/.test(text(el)));
    return JSON.stringify({cards, end});
}
