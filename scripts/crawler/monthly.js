(target, action, month, origin, anchor) => {
    const started = performance.now();
    const result = obj => JSON.stringify({origin:performance.timeOrigin, ...obj});
    const stop = reason => result({stop:reason});
    const seen = el => el && el.getClientRects().length > 0;
    const text = el => (el?.innerText || "").trim();
    if (location.href.replace(/\/$/, "") !== target.profile || (origin && origin !== performance.timeOrigin))
        return stop("目标页面已变化");
    const guards = '[role="dialog"],#captcha_container,[id*="verify-center"],iframe[src*="captcha"],iframe[src*="verify"],[data-e2e="login-modal"]';
    if (/验证|访问过于频繁/.test(document.title) || [...document.querySelectorAll(guards)].some(seen))
        return stop("遇到验证或弹窗");
    const lists = document.querySelectorAll('[data-e2e="user-post-list"]');
    if (lists.length !== 1) return stop("公开作品列表不唯一");
    const list = lists[0];
    const bar = [...list.parentElement.children].find(x => x !== list);
    if (!seen(bar) || !text(bar).startsWith("作品")) return stop("未选中作品栏");
    const find = re => [...bar.querySelectorAll("div,span,button")].filter(
        el => !el.children.length && seen(el) && re.test(text(el)));
    const buttons = find(/^日期筛选$|^20\d\d年\d{2}月$/);
    if (buttons.length !== 1) return stop("日期按钮不唯一");
    const selected = text(buttons[0]);
    const [year, mm] = month.split("-");
    const label = year+"年"+mm+"月";
    const years = find(/^20\d\d年$/);
    const warning = /请先登录|登录后查看|操作频繁|访问频繁|访问过于频繁|验证|网络异常|加载失败|点击重试|稍后再试|访问受限|服务异常|重新刷新拉取数据/;
    const root = list.firstElementChild;
    if (!root) return result({pending:true});
    const notices = document.createTreeWalker(list,NodeFilter.SHOW_TEXT);
    for (let n=notices.nextNode();n;n=notices.nextNode()) {
        if (!warning.test(n.nodeValue)) continue;
        const link=n.parentElement.closest("a[href]");
        if (link && /^\/(video|note|slides|article)\/\d+\/?$/.test(link.pathname)) continue;
        if (seen(n.parentElement)) return stop("列表有访问限制或加载异常");
    }
    if (action === "identity") {
        if (selected !== "日期筛选") return result({filtered:true});
        const head = document.querySelector('[data-e2e="user-info"],[data-e2e="user-detail"],[data-e2e="user-unique-id"]');
        const summary = text(head).slice(0,500);
        const id = summary.match(/抖音号[：:]\s*([A-Za-z0-9._-]+)/)?.[1];
        if (!id) return result({pending:true});
        if (id !== target.handle || !summary.includes(target.name)) return stop("公开抖音号或名称不符");
        return result({verified:true});
    }
    if (action === "open") {
        if (!years.length) buttons[0].click();
        return result({opened:true});
    }
    if (action === "reset") {
        const all = find(/^全部$/);
        if (!years.length || all.length !== 1) return stop("无法复原测试窗日期菜单");
        all[0].click();
        return result({cleared:true});
    }
    if (action === "options") {
        if (!years.length) return stop("日期菜单未展开");
        return result({years:years.map(el=>text(el).slice(0,4)),
                       months:find(/^(0[1-9]|1[0-2])月$/).map(el=>text(el).slice(0,2))});
    }
    if (action === "year") {
        const option = years.filter(el => text(el) === year+"年");
        if (option.length !== 1) return stop("日期菜单没有指定年份");
        option[0].dispatchEvent(new MouseEvent("mouseover",{view:window,bubbles:true}));
        return result({years:years.map(text)});
    }
    if (action === "month") {
        const option = find(/^\d{2}月$/).filter(el => text(el) === mm+"月");
        if (!years.length || option.length !== 1) return stop("日期菜单没有指定月份");
        option[0].click();
        return result({requested:month});
    }
    if (!["read","next","retry"].includes(action)) return stop("未知操作");
    if (selected !== label || years.length) return result({pending:true});
    const groups = [];
    for (const child of root.children) {
        const links = [...child.querySelectorAll("a[href]")];
        if (!links.length) continue;
        const h = text(child.firstElementChild).match(/^(20\d\d)年(0?[1-9]|1[0-2])月$/);
        if (!h || !seen(child.firstElementChild)) return result({pending:true});
        const date = h[1]+"-"+h[2].padStart(2,"0");
        if (groups.length && groups.at(-1).month <= date) return stop("月份未按时间倒序排列");
        groups.push({month:date,links});
    }
    if (groups.reduce((n,g)=>n+g.links.length,0) !== list.querySelectorAll("a[href]").length)
        return stop("分组外存在未知链接");
    const where = groups.findIndex(g => g.month === month);
    if (where < 0) {
        const older = groups.findIndex(g => g.month < month);
        if (action !== "read" || anchor.length || older < 1) return result({pending:true});
        const bounds = groups.slice(older-1, older+1);
        if (bounds.some(g => g.links.some(a => !seen(a) || a.origin !== location.origin ||
            !/^\/(video|note|slides|article)\/\d+\/?$/.test(a.pathname))))
            return stop("相邻分组链接不可核对");
        return result({pending:true, gap:bounds.map(g => g.month)});
    }
    const links = groups[where].links;
    if (links.some(a => !seen(a) || a.origin !== location.origin ||
        !/^\/(video|note|slides|article)\/\d+\/?$/.test(a.pathname))) return stop("卡片链接不可核对");
    const paths = links.map(a=>a.pathname);
    if (anchor.length > paths.length || anchor.some((p,i)=>p!==paths[i]))
        return stop("本月已读卡片位置改变");
    const before = groups[where-1]?.month || null;
    const after = groups[where+1]?.month || null;
    if (action !== "read") {
        if (!anchor.length || paths.length !== anchor.length || after) return result({changed:true});
        let container = list.parentElement;
        while (container && !(container.scrollHeight>container.clientHeight &&
               /^(auto|scroll)$/.test(getComputedStyle(container).overflowY))) container=container.parentElement;
        if (!container) return stop("未找到作品滚动区域");
        if (action === "retry") container.scrollBy({top:-Math.min(280,container.clientHeight),behavior:"instant"});
        container.scrollTo({top:container.scrollHeight,behavior:"instant"});
        if (document.visibilityState==="hidden") container.dispatchEvent(new Event("scroll"));
        return result({scrolled:true});
    }
    // Check all links on every pass. Read all fields again at both boundary checks.
    const offset = after || target.firstMonth === month ? 0 : anchor.length;
    const cards = links.slice(offset).map((a,i) => {
        const card = {month,path:paths[offset+i]};
        if (!card.path.startsWith("/video/")) return card;
        const alt = a.querySelector("img[alt]")?.alt || "";
        const altTitle = alt.startsWith(target.name+"：") || alt.startsWith(target.name+":") ?
            alt.slice(target.name.length+1).trimStart() : "";
        const title = text(a.querySelector('[data-e2e="video-desc"],[data-e2e="video-title"]')) ||
            a.title || altTitle || [...a.querySelectorAll("p")].filter(seen).map(text)
            .find(s=>s && !/^\d[\d,]*(?:\.\d+)?[万亿]?\+?$/.test(s)) || "";
        const count = text(a).split("\n")[0].trim();
        card.title = title;
        const row=a.parentElement.querySelectorAll("a[href]").length===1?a.parentElement:a;
        card.date = text(row.querySelector('[data-e2e="video-publish-time"],time'));
        if (a.querySelector("svg") && /^\d[\d,]*(?:\.\d+)?[万亿]?\+?$/.test(count))
            card.profile_count_raw=count;
        for (const [field,tag] of Object.entries({likes:"点赞",comments:"评论",favorites:"收藏",shares:"分享",forwards:"转发",plays:"播放"})) {
            const n = a.querySelector('[aria-label^="'+tag+'"]')?.getAttribute("aria-label")?.slice(tag.length);
            const value = text(a.querySelector('[data-e2e="video-'+field.replace(/s$/,"")+'-count"]')) ||
                n?.replace(/^[：:\s]*/,"");
            if (value && /^\d[\d,]*(?:\.\d+)?[万亿]?\+?$/.test(value)) card[field]=value;
        }
        return card;
    });
    let endLabel = "";
    if (!after && target.firstMonth === month) {
        const last = links.at(-1);
        const footer = [...list.querySelectorAll("div,span,p")].find(n =>
            !n.children.length && seen(n) && !n.closest("a,li") &&
            (last.compareDocumentPosition(n) & Node.DOCUMENT_POSITION_FOLLOWING) &&
            /^(暂时没有更多了|没有更多了|没有更多作品了|已到底部|已经到底了|已经到底啦)[～~！!]?$/.test(text(n)));
        if (footer) endLabel = text(footer);
    }
    return result({month,before,after,cards,endLabel,offset,paths,domMs:performance.now()-started});
}
