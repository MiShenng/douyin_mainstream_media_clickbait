"""Offline recoding and blind validation of explicit information gaps."""
import argparse
import json
import re

import numpy as np
import pandas as pd

import gap_implicit as i
import gap_answer as a
from gap_implicit import b, g
from gap_reliability import read_lines, escape_text

OUT = i.OUT.parent / "七家悬念识别_201901-202611"
SEED = 483170
N = 1680
BLOCKS = 6
PER_BLOCK = 1900
N_DEV = 3113
EVAL = ("A", "B")
GUIDE = "编码手册.md"


def save(frame, name):
    frame.to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig", float_format="%.12g")


def sign(files):
    return {p: g.digest(OUT / p) for p in files}


def lock(name, files, **data):
    path = OUT / (name + ".json")
    with path.open("x", encoding="utf-8") as f:
        json.dump(dict(files=sign(files), **data), f, indent=2, ensure_ascii=False)
    print(name, g.digest(path), flush=True)


def verify(name):
    spec = json.loads((OUT / (name + ".json")).read_text())
    if spec["files"] != sign(spec["files"]):
        raise ValueError(f"Changed {name} files")
    return spec


def write_batch(name, captions):
    path = OUT / (name + ".tsv")
    with path.open("x", encoding="utf-8") as f:
        for j, t in enumerate(captions, 1):
            f.write(f"{j}\t{t}\n")
    if read_lines(path, len(captions)) != list(captions):
        raise ValueError("Failed blind text export")


def training_blocks():
    return [f"材料{j+1}" for j in range(BLOCKS)]


def parse(path, n):
    codes = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        start, *part = line.split()
        if (not part or int(start) != len(codes) + 1 or len(part) != min(10, n - len(codes))
                or not all(re.fullmatch(r"0|[12][RQST]", x) for x in part)):
            raise ValueError(f"Invalid coding block {len(codes)+1} in {path.name}")
        codes.extend(part)
    if len(codes) != n:
        raise ValueError("Incomplete ratings")
    return np.array(codes)


def history():
    d, u = i.previous()
    parts = [u[["row", "source"]]]
    for name, path in [("sup1", i.OUT / "增补索引.csv"), ("sup2", i.OUT / "增补二索引.csv"),
                       ("review1", i.OUT / "留出索引.csv"), ("review2", a.OUT / "冻结预测.csv")]:
        h = pd.read_csv(path, dtype={"video_id": str})
        if not np.array_equal(h.video_id, d.loc[h.row, "video_id"]):
            raise ValueError("Previous material mismatch")
        parts.append(h[["row"]].assign(source=name))
    h = pd.concat(parts, ignore_index=True)
    h["role"] = np.where(h.source.isin(["review1", "review2", "old770", "old663"]), "dev", "fit")
    if not h.row.is_unique or len(h) != 9861 or h.role.eq("dev").sum() != N_DEV:
        raise ValueError("Previous count mismatch")
    return d, h


def split(d, h, rng, per=30, total=BLOCKS * PER_BLOCK):
    # Keep the first occurrence in the development set ahead of training duplicates.
    x = h.sort_values("role", kind="stable").copy()
    seen = set()
    kept = []
    for j, row in x.row.items():
        ks = d.at[row, "keys"], d.at[row, "loose"]
        if all(ks) and seen.isdisjoint(ks):
            kept.append(j)
        seen.update(ks)
    used = x.loc[kept].copy()
    pool = d[~d["keys"].isin(seen) & ~d.loose.isin(seen) & d["keys"].ne("") & d.loose.ne("")]
    candidate = pool[["account", "month", "loose"]].rename(columns={"loose": "keys"})
    reserved = i.reserve(candidate, seen, rng, per)
    if len(reserved) != N or d.loc[reserved, "keys"].duplicated().any():
        raise ValueError("Wrong size or repeated evaluation text")
    seen.update(d.loc[reserved, "keys"])
    pool = pool[~pool["keys"].isin(seen) & ~pool.loose.isin(seen)].drop_duplicates("loose").drop_duplicates("keys")
    want = total - len(used)
    extra = []
    cues = {
        "回应": r"回应|答复|表态|答记者问|作出回[应答]|通报|表示[：:]|发声",
        "指代": r"这么[说做答]|这样[说做回答]|这[一两几种个些类]|[一这][招番句]|一个动作|举动|只[做说]了|[他她]的反应",
        "后续": r"随后|后续|下一秒|接下来|反转|真相|原来是|结果却|没想到|结局|亮了|…|\.{3,}|竟是",
        "求解": r"[?？]|究竟|到底|为何|如何|什么|怎么|能否|哪[些个]|谁是|是谁",
        "常规": r"教程|提醒|这些|清单|盘点|措施|节目|看点|重点|事项|建议|发布|一幕|太暖|来啦|细节|小妙招",
    }
    for j, (source, pattern) in enumerate(cues.items()):
        idx = pool.index[pool.caption.str.contains(pattern) & ~pool.index.isin([r[0] for r in extra])]
        count = (want - len(extra)) // (len(cues) - j)
        extra.extend((row, source) for row in rng.choice(idx, count, replace=False))
    add = pd.DataFrame(extra, columns=["row", "source"]).assign(role="fit")
    learn = pd.concat([used, add], ignore_index=True)
    learn = learn.iloc[rng.permutation(len(learn))].reset_index(drop=True)
    blank = pd.DataFrame(dict(row=reserved, source="unseen", role="test"))
    return pd.concat([learn, blank], ignore_index=True)


def validate(tab):
    if (not tab.row.is_unique or not tab.video_id.is_unique or not tab["keys"].is_unique
            or not tab.loose.is_unique or tab.loose.eq("").any() or tab["keys"].eq("").any()):
        raise ValueError("Repeated, empty or overlapping captions")
    test = tab[tab.role == "test"]
    cells = test.groupby(["account", test.month.str[:4]]).size()
    if len(test) != N or len(cells) != 56 or not cells.eq(30).all():
        raise ValueError("Invalid sample sizes")
    if (len(tab) != N + PER_BLOCK * BLOCKS or not tab.role.iloc[-N:].eq("test").all()
            or tab.role.eq("dev").sum() != N_DEV
            or not tab.role.eq("dev").equals(tab.source.isin(["review1", "review2", "old770", "old663"]))
            or not tab.role.isin(["fit", "dev", "test"]).all()):
        raise ValueError("Invalid split")


def check_tokens(tab, d, h):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(b.r.CHECKPOINT, local_files_only=True)
    raw = tab.caption.tolist() + d.loc[h.row, "caption"].tolist()
    tok_ids = tok([i.words(x) for x in raw], truncation=True, max_length=160)["input_ids"]
    groups = {}
    for role, ids in zip(tab.role.tolist() + ["seen"] * len(h), tok_ids):
        groups.setdefault(role, set()).add(tuple(ids))
    if (groups["test"] & (groups["fit"] | groups["dev"] | groups["seen"])
            or len(groups["test"]) != N or groups["fit"] & groups["dev"]):
        raise ValueError("Token overlap between splits")


def prepare():
    if (OUT / "抽样.json").exists() or any(OUT.glob("*.txt")):
        raise ValueError("Existing sample or ratings")
    d, h = history()
    d["loose"] = d.caption.map(i.loose_key)
    tab = split(d, h, np.random.default_rng(SEED))
    for col in ["video_id", "account", "month", "keys", "loose", "caption"]:
        tab[col] = d.loc[tab.row, col].to_numpy()
    validate(tab)
    check_tokens(tab, d, h)
    files = [GUIDE, "样本索引.csv"]
    for j, name in enumerate(training_blocks()):
        rows = tab.iloc[j*PER_BLOCK:(j+1)*PER_BLOCK]
        write_batch(name, rows.caption.tolist())
        files.append(name + ".tsv")
    save(tab.drop(columns=["caption", "keys", "loose"]), "样本索引")
    lock("抽样", files, seed=SEED, primary="A", sensitivity="B", threshold="F1>0.70; P,R>=0.60",
         split=tab.role.value_counts().to_dict(), previous=len(h), excluded=int(len(h)-tab.source.isin(h.source).sum()))
    print(tab.groupby(["role", "source"]).size(), flush=True)


def sample():
    verify("抽样")
    if (OUT / "原文.json").exists():
        check_source()
    tab = pd.read_csv(OUT / "样本索引.csv", dtype={"video_id": str})
    text = read_lines(OUT / "材料1.tsv", PER_BLOCK)
    for name in training_blocks()[1:]:
        text.extend(read_lines(OUT / (name + ".tsv"), PER_BLOCK))
    return tab, text


def align(tab, text, d):
    raw = d.loc[tab.row, "caption"].to_numpy()
    for k in ["video_id", "account", "month"]:
        if not np.array_equal(tab[k], d.loc[tab.row, k]):
            raise ValueError(f"Shifted sample {k}")
    if not np.array_equal(text, raw[:-N]):
        raise ValueError("Shifted training text")
    validate(tab.assign(keys=d.loc[tab.row,"keys"].to_numpy(), loose=[i.loose_key(x) for x in raw]))
    return raw


def check_source():
    spec = verify("原文")
    if spec["digest"] != g.digest(g.PREV / "七家全量编码.csv"):
        raise ValueError("Source panel has changed")


def verify_source():
    verify("基准")
    sha = g.digest(g.PREV / "七家全量编码.csv")
    baseline(True)
    if sha != g.digest(g.PREV / "七家全量编码.csv"):
        raise ValueError("Source changed during verification")
    lock("原文", ["抽样.json", "基准.json"], digest=sha)


def baseline(check_only=False):
    if (OUT / "基准.json").exists() and not check_only:
        raise ValueError("Baseline already saved")
    tab, text = sample()
    d, train, raw, fit, dev, meta = a.data()
    actual = align(tab, text, d)
    if set(train.row) & set(tab.row.iloc[-N:]):
        raise ValueError("Baseline overlap")
    target = np.r_[dev, len(raw) + np.arange(N)]
    alltext = np.r_[raw, actual[-N:]]
    semantic = a.bge([i.words(x) for x in alltext[target]])
    form = i.structural(alltext, fit, target, train)
    scores = b.expit(.38 * semantic + .62 * form)
    a.check_scores(scores)
    ref = pd.read_csv(i.OUT / "开发预测.csv", dtype={"video_id": str})
    diff = np.max(np.abs(scores[:-N] - ref["语义加句式_score"].values))
    if (not np.array_equal(meta.video_id, ref.video_id) or diff > .001
            or not np.array_equal(scores[:-N] >= .22, ref["语义加句式"])):
        raise ValueError("Previous model could not be restored")
    out = tab.loc[tab.role.eq("test"), ["row", "video_id"]].copy()
    out["旧模型"] = (scores[-N:] >= .22).astype(int)
    out["旧分数"] = scores[-N:]
    if check_only:
        prev = pd.read_csv(OUT / "基准预测.csv", dtype={"video_id": str})
        if (not np.array_equal(out.video_id, prev.video_id) or not np.array_equal(out["旧模型"], prev["旧模型"])
                or not np.allclose(out["旧分数"], prev["旧分数"], atol=1e-4)):
            raise ValueError("Changed old predictions")
        print("All 1680 previous predictions verified")
        return
    save(out, "基准预测")
    lock("基准", ["抽样.json", "基准预测.csv"], cut=.22, diff=float(diff), matched=len(meta))
    print(f"Restored {len(meta)} decisions, maximum deviation {diff:.7g}", flush=True)


REPLY = re.compile(r"回应|答复|表态|回复|回[应答]了?|发声|答记者问")
SKIP = re.compile(r"(?:不予|拒绝|尚[未无]|未曾|没有|不再|未|无|要求|希望|呼吁|应当|等待|将|拟|暂不|有待|应|需|须|期待|不便|请)(?:作出|正面|直接|正式|立即)?$")
SPECIFIC = re.compile(r"(?:这|那|一|[他她]的|几|[两三四五六七八九十\d]+)(?:一|个|种|句|番|段|个小|个大|个关键|么|样|份|次|条|几|[几两三四五]个)?(?:动作|举动|细节|手势|做法|反应|回答|句话|话|建议|决定|问题|表情|操作|回复|提醒|字|时间|行为|办法|选择|招|秘密|礼物|名字|条件|情况|方式|个字|理由|表现|绝招)|这[样么](?:说|答|看|回|做|评价|解释|玩|处理|写|操作|应对|选|用|避|判断|回应|保护|描述|形容|救)|竟是[他她它]|是[他她它]！?$|只[用说做问]了?[一两三四五六七八九十\d]|原来[是有]这")
TWIST = re.compile(r"(?:下一秒|接下来|没想到|随后|结果|最后|结局|没料到|不料|后续|突然|见到|转身|竟然|真相|却|才发现|才知道|原来|后来|反转|一看).{0,14}(?:…|\.{3}|惊|愣|哭|亮了|暖|破防|呆|万万|感动|泪|吓|动容|没想到)|(?:原因|真相|惊喜|结局|答案|转折|身份|竟是|原来是|结果却|竟然是|万万没想到)(?:亮了|是|来了|令人.{1,5})?[！。!~…\.]*$|背后的真相|结局让人|意想不到的(?:结果|结局|一幕)")
PLAIN = re.compile(r"这一幕|那一幕|真暖|太暖|通报|教程|新规|指南|清单|步骤|通知|要点|提示|手册|看点|亮点|施行|规定|措施|意见|新政|注意事项|盘点|政策|变化将|速览|重温|回顾|纪念|盛典|开幕|直播|节目|预告|合集|公告|新闻发布会|小惊喜|四问四答|敬请期待|坚持|宣布|刊发|会见|座谈")
QUESTION = re.compile(r"何以|何为|什么|如何|怎么|怎样|为何|为啥|咋[回事样办]|多少|多久|几何|何时|何处|哪[一几里位种些儿个天家]|谁[是能在来将]|是谁|谁的|啥[时样情况]|为什么|意味着|怎[么样]|有[何多]|何在|能否|是否|要不要|能不能|会不会|可否|靠谱吗|该不该|缘何|谁来|谁最|怎么办|是啥|有啥|有没有")
DELAY = re.compile(r"(?:这样|这么|告诉你|告诉您|看完|一起来|带你|来[看听]|看视频|看这里|听听|给出答案|给出回答|揭[秘晓]|答案|解[读答]|为[你您]|划重点|→|↓|👇|详解|支招|这样说|科普|解惑|解密|教你|分享|来了解)")
GIVEN = re.compile(r"(?:因[为何]?|原来是|其实是|就是|不是|并非|不会|没有|没错|不用|已经|包括|分别|表示[：:]|答[：:]|原因是|是的|出于|只有|由于|不得|不可以|可以[，。！]|当然|的确|不实|确实|已[被经]|名叫|成功|回应[：:]|以下|其中|来自|说明|在于|称[：:]|谣言|辟谣|时间为|即将|正式|具体为)")


def clues(t):
    s = i.words(t)
    main = b.body(t) or s
    reply = list(REPLY.finditer(s))
    before, rest = (s[:reply[-1].start()], s[reply[-1].end():]) if reply else ("", "")
    bare = bool(reply and not SKIP.search(before) and re.fullmatch(r"(?:了|来了|来啦|是|称|如下)?[！!。，?？、…~→↓👇：:]*", rest))
    j = max(s.rfind("？"), s.rfind("?"))
    tail = s[j+1:] if j >= 0 else ""
    qtext = s[:j] if j >= 0 else s
    ask = bool(QUESTION.search(qtext))
    point = bool(SPECIFIC.search(s))
    generic = bool(PLAIN.search(s))
    twist = bool(TWIST.search(s))
    answer = bool(tail and (GIVEN.search(tail) or i.COMPLETE.search(tail) or
                            re.match(r"^(?:有|是|会|不|能|没有|[0-9]+[月日点个%])(?:[！。，!]|$)", tail)))
    tease = bool(DELAY.search(tail))
    engage = bool(a.ASKUSER.search(qtext) or a.RHET.search(qtext) or b.RHET.search(qtext))
    askend = bool(re.search(r"(?:什么|为什么|几何|多少|为何|何在|哪里|多[大高长远少]|谁|多久|如何|咋办|哪些|怎么办|啥|怎样|啥样|何时|哪儿|吗|么|呢|能否|咋回事|什么样|啥意思)[呢啊吗呀嘛~？！!？?。]*$", qtext))
    quote = bool(re.search(r"[“‘][^’”]{2,}[’”]", s))
    return dict(bare_reply=bare, has_reply=bool(reply), reply_detail=bool(reply and len(rest)>3),
                no_reply=bool(reply and SKIP.search(before)), ordinary=generic, specific=point,
                twist=twist, asked=ask, answered=answer, tease=tease, engage=engage, askend=askend,
                no_end=j>=0 and not tail, short_end=j>=0 and len(tail)<5, quote=quote,
                indirect=ask and j<0 and not engage, withheld=ask and not engage and not answer,
                unclear=point and not (quote or i.COMPLETE.search(s)), direct=point and quote,
                main_bare=bool(re.search(r"(?:回应|表态|回复|答复)(?:了|来了)?[！!。]*$", main)),
                explicit=bool(re.search(r"究竟|到底|猜[猜一]|谜底|为[何啥]|何以|怎么回事|缘何|有何|意味着什么", s)),
                term=bool(re.search(r"[:：][^:：?!？]{4,}$", s)), point_ask=point and ask,
                qmark=j>=0, simple=generic and not (point or ask or twist or bare))


def supplement():
    if any((OUT / p).exists() for p in ["增补.json", "冻结.json", "A.txt", "B.txt"]):
        raise ValueError("Blocked re-selection")
    from transformers import AutoTokenizer
    verify("开发")
    verify("训练")
    index, text = sample()
    d, h = history()
    align(index, text, d)
    rng = np.random.default_rng(SEED + 6)
    seen = np.union1d(index.row, h.row)
    d["loose"] = d.caption.map(i.loose_key)
    pool = d[~d["keys"].isin(d.loc[seen, "keys"]) & ~d.loose.isin(d.loc[seen, "loose"])
             & d.loose.ne("") & d["keys"].ne("")].drop_duplicates("keys").drop_duplicates("loose")
    tok = AutoTokenizer.from_pretrained(b.r.CHECKPOINT, local_files_only=True)
    def token_list(rows):
        return tok([i.words(z) for z in d.loc[rows,"caption"]], truncation=True, max_length=160)["input_ids"]
    excluded = set(map(tuple, token_list(seen)))
    cases = [
        ("后置答案", r"[?？].{4,}", 320),
        ("回应", r"回应|答复|表态|答.{0,8}记者问|回复|回答|驳斥", 240),
        ("提问", r"原因|为什么|有何|有多|怎样|如何|怎么|谁是|为啥|哪些|谁在|多少|猜[猜一]|究竟|到底|什么|能否", 240),
        ("指称", r"这[几类种个些组项几句]|这样[答说做回]|[这那][一二两三四五六七八九十\d]+|如此[说做]|这样一个|这么[说回做]|几个字|[两三四五]个字|日期定了", 340),
        ("行为", r"话语|反应|动作|举动|决定|细节|一句|一个|约定|愿望|惊喜|礼物|操作|处理|问题|回答|做法|方式|手势|真相|身份|特别的|特殊的|神秘", 280),
        ("转折", r"接下来|最后|意外|没想到|下一秒|结果|后续|随后|亮了|谁知|却|真相|…|\.{3}", 240),
        ("旧难例", r".", 240)]
    taken = []
    for tag, regex, n in cases:
        mask = pool.caption.str.contains(regex) & ~pool.index.isin([j for j, _ in taken])
        if tag == "旧难例":
            mask &= pool.retry_any.eq(1)
        if tag in ["指称","行为","转折","旧难例"]:
            mask &= ~pool.caption.str.contains(i.MARK)
        ids = rng.permutation(pool.index[mask])[:n+50]
        count = 0
        for row, tokens in zip(ids, token_list(ids)):
            key = tuple(tokens)
            if key not in excluded:
                taken.append((row,tag))
                excluded.add(key)
                count += 1
                if count == n:
                    break
        if count != n:
            raise ValueError(f"Insufficient material for {tag}")
    rng.shuffle(taken)
    extra = pd.DataFrame(taken, columns=["row","stratum"])
    extra["video_id"] = d.loc[extra.row, "video_id"].to_numpy()
    if len(extra) != PER_BLOCK or not extra.video_id.is_unique or set(extra.row) & set(seen):
        raise ValueError("Additional material overlap")
    write_batch("增补", d.loc[extra.row, "caption"].tolist())
    save(extra, "补样索引")
    for name in ["开发比较", "开发预测", "开发分歧"]:
        (OUT / ("初轮" + name + ".csv")).write_bytes((OUT / (name + ".csv")).read_bytes())
    lock("增补", ["增补.tsv","补样索引.csv","初轮开发比较.csv","初轮开发预测.csv","初轮开发分歧.csv","训练.json"])
    print(extra.stratum.value_counts(), flush=True)


def inputs():
    idx, text = sample()
    grades = np.concatenate([parse(OUT / (k + ".txt"), PER_BLOCK) for k in training_blocks()])
    idx["code"] = np.r_[grades, np.full(N, "")]
    idx["y"] = np.r_[(grades != "0").astype(float), np.full(N, np.nan)]
    d, _ = i.previous()
    raw = align(idx, text, d)
    fit, dev, test = [np.flatnonzero(idx.role.eq(k)) for k in ["fit", "dev", "test"]]
    if not idx.y.iloc[test].isna().all() or idx.y.iloc[np.r_[fit, dev]].isna().any():
        raise ValueError("Training references mixed with audit")
    return idx, raw, fit, dev, test


def change(tab, raw, dev):
    rec = tab.iloc[dev].copy()
    rec["caption"] = escape_text(pd.Series(raw[dev])).values
    rec["mark"] = rec.caption.str.contains(i.MARK)
    rec["grade"] = rec.code.str[0].astype(int)
    rec["cue"] = rec.code.str[1:].replace("", "无")
    prev = []
    for folder in [i.OUT, a.OUT]:
        prev.append(pd.read_csv(folder / "逐条对照.csv", dtype={"video_id": str},
                                usecols=["row","video_id","grade","y","语义加句式"]))
    h = pd.concat(prev).rename(columns={"grade":"首轮等级","y":"旧口径"})
    paired = rec[rec.source.isin(["review1","review2"])].merge(h, on=["row","video_id"],
                                                           validate="one_to_one")
    if len(paired) != N:
        raise ValueError("Incomplete earlier 1680")
    save(paired, "旧样本重判")
    print(pd.crosstab(paired["旧口径"], paired.cue), flush=True)


def train():
    verify("基准")
    check_source()
    if any((OUT / p).exists() for p in ["训练.json", "冻结.json", "A.txt", "B.txt"]):
        raise ValueError("Existing model or audit")
    files = ["基准.json", "原文.json", "抽样.json"] + [n + ".txt" for n in training_blocks()]
    source_hash = sign(files)
    tab, raw, fit, dev, test = inputs()
    change(tab, raw, dev)
    out = np.r_[dev, test]
    stat = pd.crosstab(tab.role, tab.code.str[1:].replace("", "无")).loc[["fit","dev"]]
    print(stat, flush=True)
    save(stat.reset_index(), "训练分布")
    text = np.array([i.words(t) for t in raw], dtype=object)
    # Reuse the same four-epoch training routine with a separate absolute output path.
    predictions = i.neural(tab, text, fit, out, str(OUT / "新口径"))
    np.savez(OUT / "新口径.npz", fit=tab.row.values[fit], target=tab.row.values[out], scores=predictions)
    if sign(files) != source_hash:
        raise ValueError("Labels changed during training")
    lock("训练", files + ["新口径.pt", "新口径.npz", "旧样本重判.csv", "训练分布.csv"],
         seed=i.SEED, fit=len(fit), dev=len(dev), test=len(test))


def expanded():
    verify("训练")
    verify("增补")
    tab, raw, fit, dev, test = inputs()
    new = pd.read_csv(OUT / "补样索引.csv", dtype={"video_id": str})
    text = read_lines(OUT / "增补.tsv", PER_BLOCK)
    ref = pd.read_csv(g.PREV / "七家全量编码.csv", dtype={"video_id":str},
                      usecols=["video_id","caption","escaped"],keep_default_na=False).loc[new.row]
    ref.loc[ref.escaped.eq(1), "caption"] = ref.loc[ref.escaped.eq(1), "caption"].str[1:]
    if (set(tab.row) & set(new.row) or not np.array_equal(ref.video_id,new.video_id)
            or not np.array_equal(ref.caption, text)):
        raise ValueError("Misaligned extra data")
    new["code"] = parse(OUT / "增补.txt", PER_BLOCK)
    new["y"] = new.code.ne("0").astype(int)
    new["role"] = "fit"
    new["source"] = "extra_new"
    fit = np.r_[fit, len(tab)+np.arange(len(new))]
    tab = pd.concat([tab,new], ignore_index=True)
    return tab, np.r_[raw, np.array(text, dtype=object)], fit, dev, test


def refine():
    if any((OUT / p).exists() for p in ["再训练.json","冻结.json","A.txt","B.txt"]):
        raise ValueError("Already trained")
    files = ["增补.txt","增补.json","训练.json"]
    sig = sign(files)
    tab, raw, fit, dev, test = expanded()
    summary = tab[tab.role=="fit"].groupby("source").y.agg(["size","sum"]).reset_index()
    save(summary, "再训练分布")
    print(summary.to_string(index=False), flush=True)
    out = np.r_[dev, test]
    text = np.array([i.words(t) for t in raw], dtype=object)
    preds = i.neural(tab, text, fit, out, str(OUT / "再训练"))
    np.savez(OUT / "再训练.npz", fit=tab.row.values[fit], target=tab.row.values[out], scores=preds)
    if sig != sign(files):
        raise ValueError("Changed during training")
    lock("再训练", files + ["再训练.npz", "再训练.pt", "再训练分布.csv"], seed=i.SEED,
         fit=len(fit), dev=len(dev), test=len(test))


POINT = re.compile(
    r"(?:这[一二三四五六七八九十两\d]*[几类种个些组项句份封把招次点]|几[个条种项]|[一两二三六四五\d]+个).{0,3}"
    r"(?:数字|对象|例子|人群|行为|情况|功能|车型|声音|东西|时间|原因|规定|秘密|地点|条件|举动|动作|话|选择|决定|反应|问题|目的|关系|举措|答案|结果|字|方法|指标|办法|东西|疑问|省|城市|地区|地方|习惯|方式|细节|提醒)"
    r"|(?:这[些类种]|这[几一二三四五两\d]+(?:个|项|类|种)?).{1,6}(?:不[能得可宜享要]|尽量|千万|禁止|一定|必须|有变|别再|要小心|切勿)"
    r"|(?:别再|切勿|不要|千万|必须|赶紧|警惕|当心|远离|注意|避开|谨防).{0,7}这[个类几些种一两三四五]"
    r"|(?:日期|分数线|时间|价格|结果|身份|答案|人数|金额|标准|去向|原因|真相|谜底|排名)(?:已经|终于|有了|刚刚|正式)?(?:定了|揭晓|公布|曝光|出炉|有变|出来了|来了|敲定|揭开|在这)"
    r"|(?:原来|竟然|其实|竟|居然|就是)是?[他她它](?:[！!。，~…]|$|们|的|发|来)|(?:这样|这么)(?:一个|说|问|回|做|答|办|建议|回应|展开|形容|处理|自救)"
    r"|(?:神秘|特别|特殊|意外|不一样|另类|别样|不寻常)(?:的)?(?:祝福|约定|愿望|心愿|礼物|惊喜|答案|客人|观众|朋友|举动|身份|请求|名字|信件)"
    r"|(?:一个|一次|一句|一番|他的|她的|小小的|一份|的|一种)(?:小小的|下意识的|小)?(?:话|动作|举动|手势|反应|决定|回复|做法|回答|选择|细节|祝福|操作|处理|回应|问题|方法|方式|表现|要求|想法).{0,7}(?:救|挽|暖|感动|动容|亮了|哭|泪|惊|笑|让人|网友|太|点赞|吓|帅|破防)"
    r"|(?:话|头[像发]|处理|举动|做法|反应|操作|结局|决定|回复|细节|回答|真相|方式|眼神|答案|表情|手势).{0,3}亮了"
    r"|(?:只|多|就|仅)(?:用|做|说|问)[了出]?[一二两三四五六七八九十\d]+[句招个次步]|[一两二三四五六七八九十\d]+个字"
    r"|(?:送上|许下|说出|提出|递上|带来).{0,5}(?:约定|心愿|好消息|秘密|愿望|要求|祝福|礼物)(?:[！!，。…~]|$)")
INVITE = re.compile(r"(?:你|您|大家|各位).{0,6}(?:贡献|能达标|想要|爱谁|选哪|愿意|了解|看过|见过|记得|怎么看|最喜欢|也有|知道吗|能认出|会怎么|怎么选|想去|觉得|认为|喜欢|选谁|打几分|见识过|参与|听过|期待吗|还敢|支持)|评论区|分享你|有你.{0,5}吗|怎能|怎么能|难道|谁不|何必|又有谁|这算什么|是不是很|怎么可能|有何资格|质问|选择性|哪有什么|有谁不|谁敢|岂能|哪能")
SOLVE = re.compile(r"如何|什么|怎么|几何|有多|怎样|何时|何为|何以|何在|多少|哪[个位些里种儿]|能否|可否|为啥|为何|去哪|缘何|谁是|会不会|能不能|是否|谁在|是谁|啥[意时]|究竟|到底|咋办|多久|有何|多[久高远深重]|怎么办|为什么|意味着|何处|怎么回事|什么样|从何而来|多长")
WITHHELD = re.compile(r"告诉你|[这那]样|这[么个]|揭秘|揭晓|解读|一探|分析|解答|解惑|分析|看完|解释|来看|看[看这里]|听[听他她]|来[听看]|答案|回应|回答|表态|教你|说法|解说|带你|给你看|详解|支招|了解|真相|聊聊|怎么说|专家[说解]|一起来|分享|告诉|速览|视频|密码|背后[的有]|藏着|在这|给出|划重点|请看|戳|👇|↓|→|科普|[.]{3}|…")


def additional(t):
    full = i.words(t)
    s = i.words(re.sub(r"(?:\s*#[^#\s，。！？?：:]{1,12})+\s*$", "", t)) or full
    q = max(s.rfind("？"), s.rfind("?"))
    tail = s[q+1:].strip("，。！!~～… ") if q >= 0 else ""
    pre = s[:q] if q >= 0 else s
    question = re.split(r"[，。！？?！!；]", pre)[-1]
    specific = bool(POINT.search(full))
    gap = bool(SOLVE.search(question))
    person = bool(INVITE.search(question) or INVITE.search(pre[-18:]))
    deferred = bool(WITHHELD.search(tail))
    head = re.split(r"[！？?！!；]", s)[0]
    action = bool(re.search(r"起身|鞠躬|还[给了]|走来|成功|让出|掏出|送去|举起|跳[入进]|递上|抱住|放下|敬礼|伸手|护送|感谢|亲[吻了]|赶来|帮忙|救出|冲向|冲进|喊出|扭头|调[节整]|上前|紧急|送到|举起|带着|当即", s))
    described = bool(re.search(r"[“‘][^”’]{3,}[”’].{0,24}(?:话|动作|说|回复|语|行为|回答|反应|回应|对话|举动)", s))
    solved = bool(re.search(r"原来[这那是]|就是|分别|因为|其实[是有]|是因为|原因是|所以|包括|答案是|不是|[一二]是|：.{2,15}(?:已|将|没有|不会|要|不实|必须|绝不|反对)|宣布|系[为因]|查明|名称为|称[：:]",s))
    closed = bool(q >= 0 and tail and not deferred and (len(tail) >= 4 or GIVEN.search(tail)))
    direct = bool(q >= 0 and gap and not (person or closed))
    hidden = bool(re.search(r"猜[猜一]|猜一猜|[?？].{0,3}_{2}|究竟|到底|藏着什么|谜底|打听|谁是|答案在|真相在|有何|能否|揭秘|至今不知|却不知道|没想到|下一秒|接下来|结局|背后真相|才知道|一看.{0,8}吓",s))
    published = bool(re.search(r"回应[：:]|回复[：:]|回应来了[！!。].{5,}|答复[：:]|表态[：:]|以.{1,7}回应|用.{1,6}回应|敬礼回应|已.{0,3}处理|传言不实|[“‘].{3,12}[”’][！!。]?$",s))
    news = bool(re.search(r"回应|答复|表态|回复|答.{0,8}记者问|驳斥|回怼|回答",s))
    suspense = bool(re.search(r"接下来|下一秒|最后|随后|结局|结果却|没想到|最终|转身|真相|亮了|突然|后续|接着|[.]{3}|…",s))
    general = bool(PLAIN.search(s))
    factual = bool(q >= 0 and not gap and re.search(r"(?:能|会|还|有|将|要|能否|适合|需要|可以|是|真的|可能|实现|退出).{0,14}吗$",question))
    denied = bool(re.search(r"既然|无论|不用|不管|不论|怎么会|哪有什么|没有人|不是什么|不知道什么|怎么能|不就是|怎能|怎么可能",pre))
    x = [specific,gap,person,deferred,action,described,solved,closed,direct,hidden,published,
         news,suspense,general,factual,denied,len(tail)/20,len(question)/20,len(head)/30,
         gap and not tail,gap and deferred,not gap and bool(tail),not gap and not tail,
         news and not published, q>=0 and person,hidden and not denied,
         specific and not (solved or described), factual and not (tail or person),
         bool(re.search(r"(?:[？！?][」”’]|[？?]{2,}|[，。？][?？])",s)),
         bool(re.search(r"这[几两一三五个些类种]|特别的|一个[大小]|这些|这样|一招|一下|一番话|个字|神秘|一件事|真身|[他她]的",s)),
         q<0 and bool(QUESTION.search(s)) and not denied]
    return np.array(x,dtype="float32")


def context_model(raw, tab, fit, target, second=False):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from scipy.sparse import csr_matrix, hstack
    from threadpoolctl import threadpool_limits

    features = pd.DataFrame([clues(t) for t in raw], dtype=np.float32)
    text = np.array([i.words(t) for t in raw])
    design = np.c_[features.to_numpy(), a.design(raw)]
    if second:
        design = np.c_[design, np.stack([additional(t) for t in raw])]
    vec = TfidfVectorizer(analyzer="char", ngram_range=(1, 4), min_df=2,
                          sublinear_tf=True, dtype=np.float32)
    vec.fit(text[fit])
    sparse = hstack([csr_matrix(design * .33), vec.transform(text) * 1.8], format="csr")
    y = tab.y.to_numpy()[fit].astype(int)
    tree = HistGradientBoostingClassifier(max_iter=160, learning_rate=.065, max_leaf_nodes=9,
           min_samples_leaf=9, l2_regularization=1.35, early_stopping=False, random_state=SEED)
    lr = LogisticRegression(max_iter=800, C=1.1)
    with threadpool_limits(limits=2):
        tree.fit(design[fit], y)
        lr.fit(sparse[fit], y)
    t = tree.decision_function(design[target])
    l = lr.decision_function(sparse[target])
    return t, l


def combine(semantic, tree, linear):
    form = .56 * tree + .44 * linear
    return {"语义": b.expit(semantic), "句式": b.expit(form),
            "语义与句式": b.expit(.45 * semantic + .55 * form),
            "侧重语义": b.expit(.70 * semantic + .30 * form),
            "侧重句式": b.expit(.25 * semantic + .75 * form)}


def select(dev, methods):
    if not dev.role.eq("dev").all() or dev.y.isna().any():
        raise ValueError("Only development labels can be used for selection")
    rows = []
    for name, p in methods.items():
        if len(p) != len(dev):
            raise ValueError("Unexpected predictions for selection")
        a.check_scores(p)
        cut = b.balanced_cut(dev.y.to_numpy(), p)
        for part, mask in subsets(dev.mark.to_numpy()):
            rows.append(dict(method=name, part=part, cut=cut, **i.metric(dev.loc[mask], p[mask] >= cut)))
    detail = pd.DataFrame(rows)
    s = detail[detail.part == "全部"].copy()
    s["objective"] = s.f1 - .5 * (.6-s.precision).clip(lower=0) - .5 * (.6-s.recall).clip(lower=0)
    best = s.sort_values("objective", ascending=False, kind="stable").iloc[0]
    return best.method, float(best.cut), detail


def subsets(mark):
    return [("全部", np.ones(len(mark), dtype=bool)), ("无问号", ~mark), ("有问号", mark)]


def develop(second=False):
    if any((OUT / p).exists() for p in ["冻结.json", "A.txt", "B.txt", "A.tsv", "B.tsv"]):
        raise ValueError("No development after freeze")
    verify("训练")
    verify("基准")
    if second:
        verify("再训练")
    tab, raw, fit, dev, test = expanded() if second else inputs()
    target = np.r_[dev, test]
    with np.load(OUT / ("再训练.npz" if second else "新口径.npz")) as cache:
        if (not np.array_equal(tab.row.to_numpy()[fit], cache["fit"])
                or not np.array_equal(tab.row.to_numpy()[target], cache["target"])
                or cache["scores"].shape != (4, len(target))):
            raise ValueError("Neural cache does not match sample")
        semantic = cache["scores"][-1].astype(float)
    tree, linear = context_model(raw, tab, fit, target, second=second)
    candidates = combine(semantic, tree, linear)
    if second:
        with np.load(OUT / "新口径.npz") as initial:
            if not np.array_equal(initial["target"], tab.row.to_numpy()[target]):
                raise ValueError("Different development/test order")
            avg = .6 * semantic + .4 * initial["scores"][-1]
        form = .56 * tree + .44 * linear
        interim = .34 * avg + .66 * form
        context = np.stack([additional(t) for t in raw[target]])
        penalty = boundary(context)
        candidates.update({"两轮融合":b.expit(interim), "文案边界":b.expit(interim+penalty),
                           "句式边界":b.expit(form+penalty), "弱边界":b.expit(interim+.55*penalty)})
    for p in candidates.values():
        a.check_scores(p)
    selection = tab.iloc[dev].copy()
    selection["mark"] = pd.Series(raw[dev]).str.contains(i.MARK).values
    name, cut, detail = select(selection, {k:v[:-N] for k,v in candidates.items()})
    save(detail, "开发比较")
    selection["caption"] = escape_text(pd.Series(raw[dev])).values
    selection["score"] = candidates[name][:-N]
    selection["choice"] = (selection.score >= cut).astype(int)
    save(selection, "开发预测")
    save(selection[selection.y.ne(selection.choice)], "开发分歧")
    target_index = tab.iloc[test][["row","video_id","month","account"]].reset_index(drop=True)
    prev = pd.read_csv(OUT / "基准预测.csv", dtype={"video_id": str})
    for key in ["video_id", "row"]:
        if not target_index[key].equals(prev[key]):
            raise ValueError("Misaligned old scores")
    target_index["旧模型"] = prev["旧模型"]
    target_index["新分数"] = candidates[name][-N:]
    target_index["新模型"] = (target_index["新分数"] >= cut).astype(int)
    save(target_index, "待封存预测")
    lock_files = ["训练.json", "基准.json", "开发比较.csv", "开发预测.csv", "待封存预测.csv"]
    if second:
        lock_files.append("再训练.json")
    info = dict(method=name, threshold=cut, second=second, files=sign(lock_files))
    (OUT / "开发.json").write_text(json.dumps(info, ensure_ascii=False, indent=2))
    print(detail.to_string(index=False), "\nSelected on development data", name, cut, flush=True)


def order(who):
    return np.random.default_rng(SEED + (1 if who == "A" else 2)).permutation(N)


def boundary(x):
    # Dev-only refinements, in log odds. No change to the blind coding rules.
    focus, ask, person, deferred, action, described, solved, closed, direct, hidden, published, \
        news, twist, general, factual, denied = x[:, :16].T.astype(bool)
    alone = ~(person | solved | described | published | denied)
    mismatch = (closed & ~news & ~hidden) | (person & ~focus) | denied | published
    penalty = 1.85*(focus & alone) + 1.35*(hidden & alone) + 1.2*(news & ~published & ~solved)
    penalty += 1.05*(direct & alone) + .85*(factual & alone & ~closed)
    penalty -= 2.8*mismatch + 1.75*(~direct & ~news & (described | (action & ~twist)))
    asked_or_point = ask | focus | hidden | news | factual | twist
    penalty -= 1.65*(~asked_or_point & ~deferred)
    penalty -= 1.1*(general & ~asked_or_point)
    return penalty


def freeze():
    if any((OUT / p).exists() for p in ["冻结.json", "A.txt", "B.txt", "A.tsv", "B.tsv"]):
        raise ValueError("Already frozen")
    spec = verify("开发")
    if spec["second"]:
        verify("再训练")
    verify("训练")
    verify("基准")
    tab, text = sample()
    d, _ = i.previous()
    exam = align(tab, text, d)[-N:]
    pred = pd.read_csv(OUT / "待封存预测.csv", dtype={"video_id": str})
    if (not np.array_equal(tab.video_id.iloc[-N:], pred.video_id)
            or not np.array_equal(pred["新模型"], pred["新分数"] >= spec["threshold"])):
        raise ValueError("Predictions are not locked to the sample")
    for who in EVAL:
        write_batch(who, exam[order(who)])
    lock("冻结", ["A.tsv", "B.tsv", "开发.json", "抽样.json", "待封存预测.csv", GUIDE],
         method=spec["method"], cut=spec["threshold"], primary="A", second="B", n=N)


def intervals(score, draws=5000):
    """Paired bootstrap within the 56 outlet-year cells, preserving all disagreements."""
    rng = np.random.default_rng(SEED + 4)
    rows = []
    groups = score.groupby(["account", score.month.str[:4]]).indices
    if len(groups) != 56 or any(len(ix) != 30 for ix in groups.values()):
        raise ValueError("Invalid strata for paired intervals")
    y = score.y.to_numpy(dtype=int)
    preds = [score[k].to_numpy(dtype=int) for k in ("旧模型", "新模型")]
    for part, mask in subsets(score.mark.to_numpy()):
        values = np.column_stack([np.c_[2*y*p, y+p]*mask[:,None] for p in preds])
        sums = np.zeros((draws,4), dtype=int)
        for ids in groups.values():
            sums += values[rng.choice(ids, (draws, len(ids)), replace=True)].sum(axis=1)
        f = np.divide(sums[:,::2], sums[:,1::2], out=np.full((draws,2),np.nan), where=sums[:,1::2]>0)
        for name, v in [("旧模型", f[:,0]), ("新模型", f[:,1]), ("新减旧", f[:,1]-f[:,0])]:
            valid = v[np.isfinite(v)]
            lo, hi = np.quantile(valid, [.025,.975]) if len(valid) else (np.nan, np.nan)
            rows.append(dict(part=part, method=name, lo=lo, hi=hi, valid=len(valid)))
    return pd.DataFrame(rows)


def decode(who, raw):
    order_ = order(who)
    text = read_lines(OUT / f"{who}.tsv", N)
    if not np.array_equal(raw[order_], text):
        raise ValueError("Changed blind texts")
    return parse(OUT / f"{who}.txt", N)[np.argsort(order_)]


def score_table(frame):
    results, detected, ci, rel = [], [], [], []
    from sklearn.metrics import cohen_kappa_score
    for who in EVAL:
        coded = frame[who]
        data = frame.assign(y=(coded != "0").astype(int))
        for part, mask in subsets(data.mark.to_numpy()):
            for method in ["旧模型", "新模型"]:
                results.append(dict(reader=who, part=part, method=method,
                                    **i.metric(data[mask], data.loc[mask, method])))
        for cue, subset in data.groupby(coded.str[1:].replace("", "无")):
            detected.append(dict(reader=who, cue=cue, n=len(subset), old=subset["旧模型"].sum(),
                                 new=subset["新模型"].sum()))
        ci.append(intervals(data).assign(reader=who))
    for part, mask in subsets(frame.mark.to_numpy()):
        x = frame.A[mask].str[0].astype(int)
        y = frame.B[mask].str[0].astype(int)
        agree = (x>0) == (y>0)
        rel.append(dict(part=part, n=len(x), agreement=agree.mean(),
                        kappa=cohen_kappa_score(x>0,y>0),
                        weighted=cohen_kappa_score(x,y,labels=[0,1,2],weights="linear"),
                        both=int(((x>0)&(y>0)).sum()), onlyA=int(((x>0)&(y==0)).sum()),
                        onlyB=int(((x==0)&(y>0)).sum()), grade_only=int(((x!=y)&agree).sum())))
    return pd.DataFrame(results), pd.concat(ci), pd.DataFrame(detected), pd.DataFrame(rel)


def revisit():
    verify("训练")
    old = pd.read_csv(i.OUT / "独立复判" / "无问号分歧.csv", keep_default_na=False)
    new = pd.read_csv(OUT / "旧样本重判.csv", keep_default_na=False)
    cols = {"caption":"文案", "account":"媒体", "month":"月份", "code":"新判",
            "grade":"新等级", "y":"新有无", "首轮等级":"原等级校验"}
    table = old.merge(new[list(cols)].rename(columns=cols), on=["文案","媒体","月份"], validate="one_to_one")
    if (len(table)!=40 or len(table)!=len(old) or not table.首轮.equals(table.原等级校验)
            or not np.array_equal(table.新有无, table.新等级.gt(0))):
        raise ValueError("Mismatched previous cases")
    save(table.drop(columns="原等级校验"), "旧分歧新判")
    print(pd.crosstab([table.差异, table.分歧类型],table.新判))
    print(table[["盲号","分歧类型","方向","新判"]].to_string(index=False))


def response_check(frame):
    literal = frame.caption.str.contains(r"回应|回复|答复|表态|答.{0,8}记者问|回答")
    rows = []
    for name, mask in [("含回应等用词", literal), ("不含回应等用词", ~literal),
                       ("无问号且不含回应等用词", ~literal & ~frame.mark)]:
        for who in EVAL:
            data = frame.loc[mask].copy()
            data["y"] = data[who].ne("0").astype(int)
            for method in ["新模型", "旧模型"]:
                rows.append(dict(reader=who, part=name, method=method, **i.metric(data, data[method])))
    return pd.DataFrame(rows)


def audit():
    spec = verify("冻结")
    dev_spec = verify("开发")
    if dev_spec["second"]:
        verify("再训练")
    verify("训练")
    verify("基准")
    tab, text = sample()
    d, _ = i.previous()
    raw = align(tab, text, d)[-N:]
    frame = pd.read_csv(OUT / "待封存预测.csv", dtype={"video_id":str})
    if (spec["primary"] != "A" or not np.array_equal(frame.video_id,tab.video_id.iloc[-N:])
            or not np.array_equal(frame.row,tab.row.iloc[-N:])
            or not frame[["新模型","旧模型"]].isin([0,1]).all().all()
            or not np.array_equal(frame["新模型"],frame["新分数"].ge(spec["cut"]))):
        raise ValueError("Invalid score table")
    keys = ["冻结.json", "A.txt", "B.txt"]
    pre = sign(keys)
    frame["caption"] = escape_text(pd.Series(raw))
    frame["mark"] = frame.caption.str.contains(i.MARK)
    for who in EVAL:
        frame[who] = decode(who, raw)
        frame[who+"盲号"] = np.argsort(order(who)) + 1
        frame[who+"判断"] = (frame[who] != "0").astype(int)
        frame[who+"误差"] = np.select([frame[who+"判断"] > frame["新模型"],
                                          frame[who+"判断"] < frame["新模型"]], ["漏报","误报"], "一致")
    if pre != sign(keys):
        raise ValueError("Changed ratings")
    if (OUT / "双判.json").exists():
        verify("双判")
    else:
        lock("双判", keys)
    stats, ci, detected, reliability = score_table(frame)
    for name, df in [("盲样成绩", stats), ("区间", ci), ("类型检出", detected), ("双判信度", reliability)]:
        save(df, name)
        print(df.to_string(index=False))
    save(frame, "盲样逐条")
    check = response_check(frame)
    print(check.to_string(index=False))
    save(check, "回应措辞核查")
    save(frame[frame["A误差"] != "一致"], "主检验错例")
    save(frame[frame.A.str[0] != frame.B.str[0]], "两轮等级分歧")


if __name__ == "__main__":
    actions = {"prepare": prepare, "baseline": baseline, "train": train,
               "verify-source": verify_source, "develop": develop, "freeze": freeze, "audit": audit,
               "supplement": supplement, "refine": refine, "compare": lambda: develop(True),
               "revisit": revisit}
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
