"""Separate expectation and conditional answer models, with a locked paired audit."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import gap_suspense as s
from gap_suspense import i, g, b, escape_text, read_lines

OUT = s.OUT.parent / "七家期待与作答_201901-202611"
SEED = 612931
GUIDE = "编码手册.md"
N = s.N
SIZE = {"fit": 10187, "dev": 3113, "check": N, "test": N}
BLOCKS = {f"材料{k+1}": size for k, size in enumerate([1870]*7 + [1890])}
ROLES = ("fit","dev","check","test")


def save(d, name):
    d.to_csv(OUT / (name + ".csv"), encoding="utf-8-sig", index=False, float_format="%.15g")


def signature(files):
    return {name:g.digest(OUT / name) for name in files}


def lock(name, files, **meta):
    path = OUT / (name + ".json")
    with path.open("x",encoding="utf-8") as f:
        json.dump(dict(files=signature(files), **meta), f, ensure_ascii=False, indent=2)
    print(name, g.digest(path), flush=True)


def verify(name):
    spec = json.loads((OUT / (name + ".json")).read_text())
    if spec["files"] != signature(spec["files"]):
        raise ValueError(f"Inputs changed since {name}")
    return spec


def parse(path, n):
    codes = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        no, *batch = line.split()
        if (not batch or int(no) != len(codes)+1 or len(batch) != min(10,n-len(codes))
                or not all(re.fullmatch("0|[A12][QRST]", x) for x in batch)):
            raise ValueError(f"Invalid batch at {len(codes)+1} in {path.name}")
        codes.extend(batch)
    if len(codes) != n:
        raise ValueError(f"Wrong number of ratings in {path}")
    return np.array(codes)


def targets(codes):
    code = pd.Series(codes)
    if not code.str.fullmatch("0|[A12][QRST]").all():
        raise ValueError("Unknown code")
    expect = code.ne("0").astype(int)
    ans = code.str.startswith("A").astype(float).where(expect.eq(1))
    grade = code.str[0].replace({"A":"0"}).astype(int)
    return pd.DataFrame(dict(code=code, expect=expect, answer=ans, grade=grade,
                             y=grade.gt(0).astype(int), cue=code.str[1:].replace("", "无")))


def write_text(name, values):
    path = OUT / (name + ".tsv")
    with path.open("x", encoding="utf-8") as f:
        for j, text in enumerate(values,1):
            f.write(f"{j}\t{text}\n")
    if read_lines(path,len(values)) != list(values):
        raise ValueError("Failed round trip")


def validate(d):
    if (not d.video_id.is_unique or not d.row.is_unique or d.role.value_counts().to_dict()!=SIZE
            or not d.role.iloc[-N:].eq("test").all()):
        raise ValueError("Unexpected partition")
    t = d[d.role=="test"]
    cells = t.groupby(["account",t.month.str[:4]]).size()
    if len(cells)!=56 or not cells.eq(30).all() or t.account.nunique()!=7 or t.month.str[:4].nunique()!=8:
        raise ValueError("Invalid test strata")


def draw(d, seen):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(b.r.CHECKPOINT, local_files_only=True)
    def tokens(ids):
        strings = [i.words(v) for v in d.loc[ids,"caption"]]
        return list(map(tuple,tok(strings, truncation=True,max_length=160)["input_ids"]))
    used = set(tokens(seen))
    keys = set(d.loc[seen,"keys"]) | {""}
    loose = set(d.loc[seen, "caption"].map(i.loose_key)) | {""}
    pool = d.loc[~d["keys"].isin(keys), ["caption","account","month","keys"]].copy()
    pool["loose"] = pool.caption.map(i.loose_key)
    pool = pool[~pool.loose.isin(loose)]
    rng = np.random.default_rng(SEED)
    chosen = []
    for _, sub in sorted(pool.groupby(["account",pool.month.str[:4]]), key=lambda x:len(x[1])):
        order = rng.permutation(sub.index)
        count = 0
        for begin in range(0, len(order), 40):
            ids = order[begin:begin+40]
            for row, token in zip(ids,tokens(ids)):
                k, l = sub.at[row,"keys"], sub.at[row,"loose"]
                if k in keys or l in loose or token in used:
                    continue
                keys.add(k)
                loose.add(l)
                used.add(token)
                chosen.append(row)
                count += 1
                if count == 30:
                    break
            if count == 30:
                break
        if count != 30:
            raise ValueError("Not enough unseen captions in a stratum")
    if (len(chosen)!=N or set(chosen) & set(seen)
            or set(tokens(chosen)) & set(tokens(seen))
            or set(d.loc[chosen,"keys"]) & set(d.loc[seen,"keys"])
            or set(d.loc[chosen,"caption"].map(i.loose_key)) & set(d.loc[seen,"caption"].map(i.loose_key))):
        raise ValueError("Unseen evaluation overlap")
    rng.shuffle(chosen)
    return chosen


def prepare():
    if (OUT / "抽样.json").exists() or any(OUT.glob("*.txt")):
        raise ValueError("Sampling already locked")
    for name in ["抽样","原文","训练","增补","再训练","冻结","双判"]:
        s.verify(name)
    s.check_source()
    d, history = s.history()
    prior = pd.read_csv(s.OUT / "样本索引.csv",dtype={"video_id":str})
    prior["role"] = prior.role.replace({"test":"check"})
    extra = pd.read_csv(s.OUT / "补样索引.csv",dtype={"video_id":str}).assign(role="fit")
    tab = pd.concat([prior,extra],ignore_index=True)[["role","row","video_id"]]
    if (not np.array_equal(tab.video_id,d.loc[tab.row,"video_id"])
            or not d.loc[tab.row,"keys"].is_unique or not d.loc[tab.row,"caption"].map(i.loose_key).is_unique):
        raise ValueError("Earlier captions shifted or duplicated")
    seen = np.union1d(history.row,tab.row)
    rows = draw(d,seen)
    rng = np.random.default_rng(SEED+10)
    tab = tab.iloc[rng.permutation(len(tab))].reset_index(drop=True)
    tab = pd.concat([tab[["role","row"]],pd.DataFrame(dict(row=rows,role="test"))],ignore_index=True)
    for key in ["video_id","account","month"]:
        tab[key] = d.loc[tab.row,key].to_numpy()
    validate(tab)
    save(tab,"样本")
    raw = d.loc[tab.row,"caption"].to_numpy()
    start = 0
    for name, length in BLOCKS.items():
        write_text(name,raw[start:start+length])
        start += length
    if start != len(tab)-N:
        raise ValueError("Invalid text partition")
    lock("抽样", [GUIDE, "样本.csv"]+[k+".tsv" for k in BLOCKS], seed=SEED, primary="A",
         second="B", threshold="F1 > 0.70, precision >= 0.60, recall >= 0.60",
         panel=g.digest(g.PREV/"七家全量编码.csv"), prior=len(seen), sizes=SIZE)
    print(len(seen), SIZE, flush=True)


def data():
    spec = verify("抽样")
    if spec["panel"] != g.digest(g.PREV/"七家全量编码.csv"):
        raise ValueError("Panel has changed")
    tab = pd.read_csv(OUT / "样本.csv", dtype={"video_id":str})
    validate(tab)
    d = pd.read_csv(g.PREV/"七家全量编码.csv", dtype={"video_id":str}, keep_default_na=False,
                    usecols=["video_id","account","month","caption","escaped"]).loc[tab.row].reset_index(drop=True)
    for key in ["video_id","month","account"]:
        if not d[key].equals(tab[key]):
            raise ValueError("Sample alignment changed")
    esc = d.escaped.eq(1)
    d.loc[esc,"caption"] = d.loc[esc,"caption"].str[1:]
    raw = d.caption.to_numpy()
    if not np.array_equal(raw[:-N], [v for k,n in BLOCKS.items() for v in read_lines(OUT/(k+".tsv"),n)]):
        raise ValueError("Wrong caption order")
    tab["mark"] = d.caption.str.contains(i.MARK)
    return tab, raw


def prior_semantic(text, weights):
    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(b.r.CHECKPOINT, local_files_only=True)
    bert = AutoModel.from_pretrained(b.r.CHECKPOINT, local_files_only=True,
                                     use_safetensors=True, attn_implementation="eager")
    net = nn.ModuleDict({"bert":bert,"head":nn.Sequential(nn.Dropout(.15),
        nn.Linear(bert.config.hidden_size*2,112),nn.GELU(),nn.Dropout(.10),nn.Linear(112,1))})
    state = torch.load(weights, map_location="cpu", weights_only=True)
    missing, bad = net.load_state_dict(state, strict=False)
    prefix = ("bert.embeddings.","bert.encoder.layer.0.","bert.pooler.")
    if bad or any(not k.startswith(prefix) for k in missing):
        raise ValueError("Invalid prior model state")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net.to(device).eval()
    scores = []
    with torch.no_grad():
        for j in range(0,len(text),48):
            x = tok(text[j:j+48], padding=True, pad_to_multiple_of=8, truncation=True,
                    max_length=160, return_tensors="pt").to(device)
            h = net.bert(**x).last_hidden_state
            mask = x.attention_mask.unsqueeze(-1)
            avg = (h*mask).sum(1)/mask.sum(1)
            scores.extend(net.head(torch.cat((h[:,0],avg),1)).flatten().cpu().tolist())
    return np.asarray(scores)


def baseline():
    if (OUT / "基准.json").exists():
        raise ValueError("Existing baseline")
    tab, raw = data()
    spec = s.verify("冻结")
    s.verify("再训练")
    s.verify("开发")
    if spec["method"] != "文案边界" or spec["cut"] != .3:
        raise ValueError("Unexpected older selection")
    old, captions, fit, _, oldtest = s.expanded()
    if set(tab.row.iloc[-N:]) & set(old.row):
        raise ValueError("Previous sample overlap")
    text = np.r_[captions,raw[-N:]]
    target = np.r_[oldtest, len(old)+np.arange(N)]
    cleaned = [i.words(t) for t in text[target]]
    semantic = .6*prior_semantic(cleaned, s.OUT / "再训练.pt") + .4*prior_semantic(cleaned, s.OUT / "新口径.pt")
    tree, linear = s.context_model(text,old,fit,target,True)
    logits = .34*semantic+.66*(.56*tree+.44*linear)
    scores = b.expit(logits+s.boundary(np.stack([s.additional(t) for t in text[target]])))
    s.a.check_scores(scores)
    ref = pd.read_csv(s.OUT/"待封存预测.csv",dtype={"video_id":str})
    err = np.max(np.abs(ref["新分数"]-scores[:N]))
    if (not np.array_equal(ref.video_id,old.video_id.iloc[oldtest]) or err>.001 or
            not np.array_equal(ref["新模型"],scores[:N]>=spec["cut"])):
        raise ValueError(f"Failed to restore previous scores, diff {err:.6g}")
    prev = tab.iloc[-N:][["row","video_id"]].copy()
    prev["旧分数"] = scores[N:]
    prev["旧模型"] = (scores[N:]>=spec["cut"]).astype(int)
    save(prev,"基准")
    lock("基准",["抽样.json","基准.csv"], matched=N, max_diff=float(err), cut=spec["cut"])
    print(f"Restored {N} prior decisions, max difference {err:.7g}",flush=True)


def rated():
    tab, raw = data()
    parts = [parse(OUT/(k+".txt"),n) for k,n in BLOCKS.items()]
    labels = np.concatenate(parts)
    tab = pd.concat([tab, targets(labels)],axis=1)
    if not tab.loc[tab.role=="test",["expect","answer","y"]].isna().all().all():
        raise ValueError("Blind labels during training")
    return tab,raw


def labels():
    guard()
    tab, _ = rated()
    table = tab.iloc[:-N].copy()
    table["block"] = np.repeat(list(BLOCKS),list(BLOCKS.values()))
    for name in ["block","role"]:
        stat = table.groupby(name).agg(n=("y","size"), expect=("expect","sum"),
                    answered=("answer","sum"), unresolved=("y","sum")).astype(int)
        if not (stat.expect==stat.answered+stat.unresolved).all():
            raise ValueError("Impossible task counts")
        print(stat)
        save(stat.reset_index(),"判读分布_"+name)


def indices(tab, task):
    if task not in ("expect","answer"):
        raise ValueError("Unknown task")
    fit = tab.role.eq("fit")
    if task=="answer":
        fit &= tab.expect.eq(1)
    if not tab.loc[fit,task].isin([0,1]).all() or tab.loc[fit,task].nunique()!=2:
        raise ValueError("Invalid training target")
    return np.flatnonzero(fit)


def guard():
    if any((OUT / p).exists() for p in ["冻结.json","A.txt","B.txt","A.tsv","B.tsv"]):
        raise ValueError("No model changes after freeze")


def training_files(second):
    return (["抽样.json"] + [k+".txt" for k in BLOCKS]
            + (["补样.json"]+[k+".txt" for k in EXTRA] if second else []))


def extended():
    verify("补样")
    tab,raw = rated()
    extra = pd.read_csv(OUT/"补样.csv",dtype={"video_id":str})
    ref = pd.read_csv(g.PREV/"七家全量编码.csv",dtype={"video_id":str},keep_default_na=False,
                      usecols=["video_id","caption","escaped"]).loc[extra.row].reset_index(drop=True)
    ref.loc[ref.escaped.eq(1),"caption"] = ref.loc[ref.escaped.eq(1),"caption"].str[1:]
    text = [t for k,n in EXTRA.items() for t in read_lines(OUT/(k+".tsv"),n)]
    if (set(extra.row)&set(tab.row) or not extra.row.is_unique or not extra.video_id.equals(ref.video_id)
            or not np.array_equal(text,ref.caption) or not extra.video_id.is_unique):
        raise ValueError("Changed extra items")
    y = targets(np.concatenate([parse(OUT/(k+".txt"),n) for k,n in EXTRA.items()]))
    extra = pd.concat([extra,y],axis=1).assign(role="fit",mark=ref.caption.str.contains(i.MARK))
    return pd.concat([tab,extra],ignore_index=True), np.r_[raw,np.asarray(text,dtype=object)]


def train(second=False):
    guard()
    prefix = "再" if second else ""
    if (OUT/(prefix+"训练.json")).exists():
        raise ValueError("Training already complete")
    files = training_files(second)
    previous = signature(files)
    tab,raw = extended() if second else rated()
    table = tab[tab.role!="test"].copy()
    table["caption"] = escape_text(pd.Series(raw[table.index])).values
    save(table,prefix+"双目标编码")
    summary = pd.crosstab(table.role,table.code)
    save(summary.reset_index(),prefix+"训练分布")
    print(summary.to_string(),flush=True)
    target = np.flatnonzero(tab.role.ne("fit"))
    words = np.array([i.words(v) for v in raw],dtype=object)
    cache = {"target":tab.row.to_numpy()[target]}
    for task,name in [("expect","期待"), ("answer","作答")]:
        fit = indices(tab,task)
        y = tab[task].where(tab.role.eq("fit"))
        masked = pd.DataFrame(dict(source="main", y=y))
        cache[task+"_fit"] = tab.row.to_numpy()[fit]
        cache[task] = i.neural(masked,words,fit,target,str(OUT/(prefix+name)))
    if signature(files)!=previous:
        raise ValueError("Training data changed")
    np.savez(OUT/(prefix+"分步.npz"),**cache)
    lock(prefix+"训练",files+[prefix+k for k in ["期待.pt","作答.pt","分步.npz","双目标编码.csv","训练分布.csv"]],seed=i.SEED)


def brief(t):
    # Preserve potentially informative tags in 'full', and keep a separate main clause.
    full = i.words(t)
    body = i.words(re.sub(r"(?:\s*#[^#\s，。！？?：:]{1,14})+\s*$","",t)) or full
    return full, body


ASK = re.compile(r"谁|哪里|哪些|哪儿|什么|何以|何时|何为|何处|为何|多久|为啥|如何|怎么|多[远长难大高快]|几何|有多|啥|几[个点天种]|哪[个位种家]|能否|是否|会不会|好不好|怎[样么]|究竟|到底|凭什么|能不能|多少|意味着|有何|为何|原因|缘何|何在|谁将")
RESPONSE = re.compile(r"回应|回答|答复|回复|答.{0,6}记者问|表态|发言人就.{0,32}发表谈话|回击|正告|驳斥|答记者|答问")
SLOT = re.compile(r"(?:靠|用|凭|只说|仅用|就用|只用|说了|多问|给出|送上|做了|使出|听到|看到|见到|这是|遇到|他的|她的|他的这|注意|警惕|切勿).{0,4}(?:这|那|[一几两三四五六七八九\d])(?:个|种|些|类|本|份|项|段|句|番|招|样|么|手|组|位|封|口|件)|这(?:本|个|种|些|类|组|句|招|番|样|么|段|一招|几个|三|两)|(?:竟然?|原来|其实|就是|[国人名]家?)是[他她它]|是[他她它][!！…~。]*$|这样[说做答回]|这么[说做答回]|(?:说|问|做|用|答|写|给)了?[一两三四几0-9]个?字|最后[一这]个|[一两三四\d]个(?:字|动作|问题|细节|举动)|日期定了|揭晓|真身|背后真相")
VAGUE = re.compile(r"下一秒|接下来|结果却|随后|最后|之后|后发生|没想到|谁知|不料|真相|后续|反转|接着|才发现|原来|却|一看|令人意外|竟然")
SUSPENSE = re.compile(r"愣住|惊呆|惊了|愣了|吓|感动|哭了|泪目|暖心|惊喜|感人|一幕|动容|反应|亮了|崩溃|想不到|惊讶|眼前一亮|没想到|万万|原来|神秘|谜底|秘密|真相|背后的|原因|特殊|特别的|意想不到|惊艳|出乎|意外|爆笑|…|\.{3}")
REPORT = re.compile(r"具体[为是]|原来|答案是|因为|因[为大受]|关键是|原因[是在]|分别|包括|就是|不是|并非|不会|已[经被]|有望|建议[：:]|要[警注]|可[以能]|没[有错]|不[会能必得需]|不实|谣言|表示[：:]|说[：:]|答[：:]|指出[：:]|强调[：:]|回应[：:]|[，：:]是|反对|敦促|支持|希望|谴责|正在|必须|为了|所谓|^是|^不|^有|^因|^在|^为|^没|由[于此]|将[会在]|是的|^[0-9一二三四五六七八九十]|[、].+、")
PROMISE = re.compile(r"揭[秘晓开]|解[答读密惑]|听听|来[看听]|去[看听]|看[完看这里]|这[样么][做说回答看]|告诉|这样|带你|教你|一招|答案|视频[里中]|详解|一起|聊聊|听.{0,12}说|看.{0,10}怎么|给你|给出|说法|速看|速览|为你|解说|👇|→|↓|等你|看懂|解释|答案在")
SOCIAL = re.compile(r"你[们的家]?.{0,6}(?:你|愿意|想要|贡献|看过|了解|感觉|期待|希望|打几分|觉得|听过|记得|准备好|想说|见过|喜欢|认为|知道吗|怎么选|怎么看|敢不敢|支持|选哪|选谁|参与|会不会|想去|过吗)|评论区|留言|点赞吗|你呢|谁不|谁敢|怎能|怎么能|难道|何必|哪有|岂能|质问|反问|三连问|质疑|显而易见|有什么资格|能不|是不是很|谁还|打几分|想去吗")


def cues(t):
    full, body = brief(t)
    out = []
    for text in [body,full]:
        q = max(text.rfind("？"),text.rfind("?"))
        head = text[:q] if q>=0 else text
        tail = text[q+1:].strip(" ，。！!~…") if q>=0 else ""
        question = re.split("[？?。！!；]",head)[-1]
        qword = bool(ASK.search(question))
        prompt = bool(PROMISE.search(tail))
        social = bool(SOCIAL.search(question))
        answer = bool(REPORT.search(tail))
        quoted = bool(re.search(r"[“‘][^’”]{0,32}[?？][^’”]{0,16}[’”]", text))
        out.extend([q>=0, qword, social, quoted, answer, prompt, qword and not social,
                    q>=0 and not tail, qword and q>=0 and not tail, qword and prompt,
                    q>=0 and not (qword or prompt), len(tail)/24, len(question)/30,
                    len(tail)>4 and not prompt, bool(tail) and not (prompt or answer),
                    bool(re.match(r"^(?:是|不|没|在|为|有|因|原来|其实|由|只)",tail)),
                    bool(re.search(r"[？?].{0,20}[？?]",text)), bool(re.search("猜猜|猜一猜|你猜|猜到|猜它|猜他",text)),
                    bool(re.search(r"[？?]{2,}|[?？][！!]{1,2}$",text)), bool(REPORT.search(head)),
                    bool(re.search(r"为[何啥]|怎么看|几何|有多|多久|谁是|怎么|什么|如何|怎样|哪[里个些]|多少|是否|能否|怎么办|凭什么",tail)),
                    bool(re.search(r"[有会能将可是该].{0,12}吗$",question)),tail.count("。"),tail.count("、")])
        for rg in [RESPONSE,SLOT,VAGUE,ASK,s.POINT]:
            found = list(rg.finditer(text))
            left, right = (text[:found[-1].start()],text[found[-1].end():]) if found else ("","")
            right = right.strip("，。！!~…？?：:,.")
            left = left[-45:]
            out.extend([len(found)>0,len(found)>1,bool(found) and not right,
                        len(right)/40, len(left)/40, bool(REPORT.search(left)),
                        bool(REPORT.search(right)), bool(SUSPENSE.search(right)), bool(SLOT.search(right)),
                        bool(PROMISE.search(right)), bool(SOCIAL.search(left)),
                        bool(re.search(r"[。！!，：:]",right)), bool(re.search(r"[：:]",right)),
                        bool(re.search(r"[。！!，：:]",left)),bool(re.search(r"[“‘][^”’]{2,}[”’]",right)),
                        bool(re.search(r"[“‘][^”’]{2,}[”’]",left)),
                        bool(re.search(r"将|没有|未|要|要求|不予|拒绝|必然",left[-6:])),
                        bool(re.search(r"[0-9]+(?:个|名|人|时|分|年|日|秒|岁|万|亿|%|月)",right)),
                        bool(re.search(r"致敬|网友|点赞|暖心|感动|破防|好样的|厉害|感人|感谢",right)),
                        bool(re.search("下一秒|接下来|之后|后来|面对|见到|结果|身后|听完|看到|突然",left))])
    return np.asarray(out,dtype="float32")


POINTING = [
    r"这[本条个座场组几位幅件封只类种段番双名家张把套]|这样[的一个做答回说]|[靠用凭]这[个一招]|[他她它]的[名字话]|这些.{0,5}(?:人|地区|城市|企业|列车|行为|车|方法|地方|物品)",
    r"一[番句段]|几[个句]|[两三四五六七八九十\d]+[个项种条点大](?:字|话|梦想|原则|首次|名字|理由|条件|目的|秘密|信号|行为|举动|动作|要求|特征|原因|心愿|问题|因素)|这[几三一两四五\d]+",
    r"特殊|特别|神秘|另类|不一样|与众不同|意外的|最[让令人暖美]|别样|原来是[他她它]|竟是[他她它]|是它|这样一个|这[个种群位]“|一[种位个份场]“",
    r"心愿|愿望|礼物|礼品|惊喜|特别的|约定|秘密|梦想|故事|神秘|名单|条件|答案|祝福|举动|反应|回礼|动作|眼神|理由|真相|办法|惊人|决定|礼物|身份|名字|去向|手势|秘籍|要求|原因|妙招|秘密|身世",
    r"解[析释读]|分[析享]|讲[解述]|教[你您会]|如何|怎样|怎么|什么|为什么|哪里|谁是|有没有|是否|为何|何为|能否|哪些|几何|究竟|何以|到底|有多|看看|猜",
    r"回应|回复|答复|答记者问|答.{0,6}记者问|表态|就.{2,40}发表谈话|回击|回怼|正告|答问|谈及|驳斥|应询|答疑|回[答应]来了",
    r"看到最后|下一秒|最后一个|接下来|后续|知道真相|没想到|出乎意料|不料|一看|真相|之后|才知道|竟是|这才|亮了|才发现|本以为|没料到|以为|却|盯着|反应|刚[想要]|没等|突然",
]
PATTERNS = [re.compile(p) for p in POINTING]
STATED = re.compile(r"[:：]|对于|分别|包括|[“‘][^”’]{4,}[”’]|、.{1,9}、|①|名叫|原来[是这]|答案是|就是|因为|称[：:]|问题是|原因在于|来自|感谢|提出.{1,10}建议|名为|自己是|不实|不[能必]|已[被经]|一是|回应称|说到做到|敦促|表示|谴责|签署")
UNVEIL = re.compile(r"让人|令人|惊喜|动容|吓|感动|惊呆|暖|赞|哭|破防|全场|逗|笑|泪目|亮了|可爱|心碎|意外|太|特别|网友|羡慕|谜底|想不到|原来|会是|转发|这[一两三几]|快来|答案|视频|提醒|记住|警惕|请注意|千万|一[个番句]|…|\.{3}")


def specificity(t):
    full,body = brief(t)
    m = re.split(r"网友(?:说|称|表示|直呼|留言|评论)?[：:]",body)[0] or body
    flags = []
    for rg in PATTERNS:
        match = rg.search(m)
        before,after = (m[:match.start()],m[match.end():]) if match else ("","")
        flags.extend([bool(match),bool(rg.search(full)),bool(match and len(after)<10),
                      bool(match and len(m)<28),bool(match and len(before)<8),
                      bool(match and not STATED.search(m)),bool(match and UNVEIL.search(m)),
                      bool(STATED.search(after)),bool(STATED.search(before)),bool(UNVEIL.search(after)),
                      bool(UNVEIL.search(before)),bool(PROMISE.search(before)),bool(PROMISE.search(after)),
                      bool(re.search(r"[，！。]",after)),bool(re.search(r"[“‘].{2,}[”’]",after)),
                      bool(re.search(r"(?:\d{1,4}[个岁月日名分时地人米%]|[一二三]是)",after))])
    flags.extend([bool(re.search(p,m)) for p in [
        r"[?？](?:答[：:]|是|有|不|因|没|在|由|原来|当|只|就|也|竟|其实)|[?？].{1,20}[、，].{1,15}",
        r"一[件个份种].{0,3}(?:特殊|神秘|特别|重要|秘密|不一样|意外)|[特另][殊别类].{0,4}(?:人|客|事|祝福|礼物|观众|名字|朋友)",
        r"这[样种个][^，。！？]{0,6}[，。！]|几个字|这[组句种个些番段].{0,3}(?:话|声|事|人|书|数字|动作|举动|行为|对话|招|方法|省)",
        r"[靠凭用]这|[由就]是[他她它]|[他她]的反应|这[一几]?招|一招[解搞制救]|下意识|[举动反]动作?|一个动作",
        r"(?:要|别|千万|注意|请|会|如果|发现|切勿|当心).{0,6}这[几种类些个]|这[种些类几一].{0,10}(?:别|不要|千万|要|拒绝|禁止|小心|不[得能]|有变|定了)",
        r"谁|哪[里些个位儿]|什么|多久|有多|如何|怎么|为何|为什么|有没有|是否|何以|何为|几何|能否",
        r"谁[是将有在能]|什么[事东原]|猜.{0,5}(?:哪|什么)|是什么|如何.{0,8}$|怎么.{0,8}$|猜一猜",
        r"(?:公布|日期|去向|时间|安排|真相|结果|身份|理由|答案|原因).{0,3}(?:曝光|亮了|有变|定了|出炉|揭晓|来了|公布|查明|确定|出来了)",
        r"背后|特殊|不同|约定|身世|心愿|礼物|感动|意外|特别|暖心|感人|一点|小事|惊喜|回礼|决定|礼物",
        r"。.{0,5}(?:这|一|此).{0,5}(?:动作|举动|话|行为|细节|一幕|反应)|前.{0,12}[，！]这",
        r"通报|声明|提醒|发布|指南|攻略|看点|分享|提出|签署|本月|盘点|推出|做到|政策|条款|公布|规定",
        r"[：:].{1,28}(?:说|谈|表态|回复|回应|答复|发言)|(?:答复|表态|回应|回答).{0,25}[：:！。].{3,}",
    ]])
    return np.array(flags,dtype=np.float32)


def forms(second=False):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from scipy.sparse import csr_matrix, hstack
    from threadpoolctl import threadpool_limits

    guard()
    prefix = "再" if second else ""
    if (OUT/(prefix+"结构.json")).exists():
        raise ValueError("Already fitted")
    files = training_files(second)
    sig = signature(files)
    tab, raw = extended() if second else rated()
    target = np.flatnonzero(tab.role.ne("fit"))
    words = np.array([i.words(v) for v in raw],dtype=object)
    base = np.c_[np.array([list(s.clues(t).values()) for t in raw],dtype="float32"),
                 s.a.design(raw),np.stack([s.additional(t) for t in raw])]
    design = np.c_[base,np.stack([cues(t) for t in raw])]
    if second:
        design = np.c_[design,np.stack([specificity(t) for t in raw])]
    cache = {"target":tab.row.to_numpy()[target]}
    for task in ["expect","answer"]:
        fit = indices(tab,task)
        y = tab[task].to_numpy()[fit].astype(int)
        vec = TfidfVectorizer(analyzer="char",ngram_range=(1,3),min_df=2,sublinear_tf=True,dtype=np.float32)
        vec.fit(words[fit])
        x = hstack([csr_matrix(.32*design),vec.transform(words)*2],format="csr")
        tree = HistGradientBoostingClassifier(max_iter=165,max_leaf_nodes=8,min_samples_leaf=8,
                 learning_rate=.06,l2_regularization=1.2,early_stopping=False,random_state=SEED)
        lr = LogisticRegression(C=.75,max_iter=850)
        with threadpool_limits(limits=2):
            tree.fit(design[fit],y)
            lr.fit(x[fit],y)
        cache[task+"_fit"] = tab.row.to_numpy()[fit]
        cache[task] = np.vstack([tree.decision_function(design[target]),lr.decision_function(x[target])])
        print(task,len(fit),int(y.sum()),flush=True)
    if signature(files)!=sig:
        raise ValueError("Ratings changed during structural fitting")
    np.savez(OUT/(prefix+"结构.npz"),**cache)
    lock(prefix+"结构",files+[prefix+"结构.npz"],seed=SEED)


def components(tab, neural, second=False):
    target = np.flatnonzero(tab.role.ne("fit"))
    scores = {}
    prefix = "再" if second else ""
    blocks = [("结构","结构.npz",2)]
    if neural:
        blocks.append(("训练","分步.npz",4))
    for manifest,file,n in blocks:
        verify(prefix+manifest)
        with np.load(OUT/(prefix+file)) as cache:
            if not np.array_equal(cache["target"],tab.row.to_numpy()[target]):
                raise ValueError("Prediction order changed")
            for task in ["expect","answer"]:
                train_rows = tab.row.to_numpy()[indices(tab,task)]
                if (not np.array_equal(cache[task+"_fit"],train_rows)
                        or cache[task].shape!=(n,len(target)) or not np.isfinite(cache[task]).all()):
                    raise ValueError("Unexpected model inputs")
                scores[task,manifest] = cache[task].astype(float)
    return tab.iloc[target].reset_index(drop=True), scores


def blends(scores):
    form = {k:(.55*scores[k,"结构"][0]+.45*scores[k,"结构"][1]) for k in ("expect","answer")}
    result = {"句式":(b.expit(form["expect"]),b.expit(form["answer"]))}
    if ("expect","训练") in scores:
        sem = {k:scores[k,"训练"][-2:].mean(axis=0) for k in form}
        for name,w1,w2 in [("语义",1.,1.), ("均衡",.5,.5), ("期待偏句式",.30,.65),
                           ("作答偏句式",.65,.30), ("偏句式",.25,.25)]:
            result[name] = tuple(b.expit(w*sem[k]+(1-w)*form[k])
                                 for k,w in [("expect",w1),("answer",w2)])
    return result


def context_evidence(t):
    full, body = brief(t)
    speech = re.split(r"网友(?:说|称|表示|直呼|留言|评论)?[：:]",body)[0] or body
    delta_e, delta_a = 0., 0.
    q = max(speech.rfind("？"),speech.rfind("?"))
    if q >= 0:
        question = re.split(r"[？?。！!；]",speech[:q])[-1]
        after = speech[q+1:].strip("，。!！…~")
        if SOCIAL.search(question) or re.search(r"哪来的|怎么可能|不就是|算什么|难不成|怎[会敢]|你会想到",question):
            delta_e -= 1.25
        elif ASK.search(question) or re.search(r"[^\s吗]吗$",question):
            if not after or PROMISE.search(after):
                delta_e += .55
                delta_a -= .55
            if (re.search(r"^(?:是|不[行能是必]|没有|原来|因[为受]|由[于此]|(?:有|不|能|行|没|会|对|无)(?:[！。，]|$)|可以|[0-9]+[年月日个次])",after)
                    or re.search(r"原来|因为|分别|[“‘][^”’]{2,9}(?:法|术|招|式|方案)[’”]",after)
                    or (len(after)>=8 and not PROMISE.search(after) and re.search(r"、|[：:]|就是|指出|表示",after))):
                delta_a += 1.35
    elif re.search(r"(?:带你|讲解|教[你您]|揭秘|解释|解读|看看|分析).{0,14}(?:为何|是否|如何|什么|怎么|何为|有没有|为何|原因|哪些)",full):
        delta_e += 1.
        delta_a -= .7

    reply = re.search(r"回应|答复|回复|表态|答记者问|就.{2,25}发表谈话",speech)
    if reply:
        left, right = speech[:reply.start()],speech[reply.end():].strip("。！!…~")
        if re.search(r"(?:拒绝|尚未|仍未|未|没有|未予|尚无|暂无|并无|不予|将|希望|要求|等待|敬礼|挥手|鞠躬)(?:给予|作出|做出|公开|直接|正式|正面|任何|相关|明确|及时|予以|立即|立即作出)?$",left):
            delta_e -= 1.5
        elif re.match(r"^(?:称|表示|说|指出)?[！!，：:。][^！!。？！?]{3,}",right) and not PROMISE.search(right):
            delta_a += 1.6
        elif not right or re.fullmatch(r"来了|本次事件|此事|争议|质疑|关切|传闻|此问题",right):
            if re.search(r"坚决[反支]|不实|谣言|强烈|纯属|是.{0,7}内政|必须|敦促|[“‘][^”’]{5,}[”’]",left):
                delta_a += 1.
            else:
                delta_e += 1.
                delta_a -= 1.15

    explicit = re.search(r"(?:原来是|就是|答案是)(?![他她它][！!。…~]*$)|名为|分别是|包括|[：:][“‘]?[^：:，。！？]{3,}|[“‘][^”’]{5,}[”’]",speech)
    backward = re.search(r"(?:鞠躬|弯腰|跪地|搀扶|扶起|敬礼|让出|让座|蹲下|抱起|背起|脱下|递给|挡住|伸出|抱住|救下|拦下|撑伞|抬起).{0,28}[，。！].{0,9}(?:举动|动作|行为|做法|反应)",body)
    if backward or re.search(r"[“‘][^”’]{3,}[”’].{0,20}(?:这[句话番段]|的回答|的回复)",body):
        delta_a += 1.8
    elif not explicit:
        if re.search(r"(?:特殊|特别|别样|神秘|不一样|意想不到|与众不同).{0,5}(?:礼物|来客|客人|观众|嘉宾|武器|朋友|祝福|身份|惊喜|任务|约定|心愿|回礼|礼品)|(?:这[组句番段]|[几一二两三四五六七八九十\d]+个?).{0,3}(?:字[！!，。…]|数字|梦想|心愿|硬指标|条件|要求|理由|秘密|首次|举动|动作|办法|细节)|(?:靠|凭|就用|只用|全靠)这[一几]?[招手种]|(?:原来|居然|竟)是[他她它][！!。…~]*$",speech):
            delta_e += 1.55
            delta_a -= 1.1
        elif re.search(r"(?:名字|身世|礼物|手势|头像|做法|处理|反应|举动|对话|句话|番话|的[话字]|动作|文字|回礼|留言|决定|回答).{0,7}(?:让人|令人|点赞|亮了|动容|暖心|暖了|感动|泪目|看哭|值得|铭记|破防|意外|惊艳|感人)|(?:下一秒|接下来|看到最后|凑近一看|得知真相|知道真相).{0,10}(?:一幕|竟|愣|惊|吓|泪|哭|暖|笑|呆|震撼|意外)|(?:真相|答案|去向|原因|身份|结局|结果).{0,3}(?:在这|公布|揭晓|亮了|曝光|来了|出炉)",speech):
            delta_e += 1.15
            delta_a -= .85
    return delta_e, delta_a


def contextual(pair, evidence):
    from scipy.special import logit, expit
    return tuple(expit(logit(np.clip(p,1e-7,1-1e-7))+d) for p,d in zip(pair,evidence.T))


def predict(e, a, rule, cut, other):
    if rule=="分别":
        return (e>=cut)&(a<other)
    if rule=="联合":
        return e*(1-a)>=cut
    raise ValueError("Unknown decision rule")


def tune(dev, estimates):
    if not dev.role.eq("dev").all() or dev.y.isna().any():
        raise ValueError("Only development rows may be used to choose a model")
    y = dev.y.to_numpy().astype(int)
    # Start with broad, relatively coarse cutoffs. Never search on the check or audit set.
    specs = [("联合",k/100,0.) for k in range(10,81,2)]
    specs += [("分别",c/100,h/100) for c in range(15,81,5) for h in range(20,86,5)]
    results = []
    for name, (e,a) in estimates.items():
        if len(e)!=len(dev) or len(a)!=len(dev):
            raise ValueError("Scores do not match the development rows")
        s.a.check_scores(e)
        s.a.check_scores(a)
        pred = np.array([predict(e,a,*p) for p in specs])
        tp = (pred*y).sum(axis=1)
        n = pred.sum(axis=1)
        prec, rec = tp/np.maximum(n,1), tp/max(y.sum(),1)
        f = 2*tp/np.maximum(n+y.sum(),1)
        objective = f - .5*np.maximum(.6-prec,0) - .5*np.maximum(.6-rec,0)
        for rule in ("联合","分别"):
            sub = np.flatnonzero([x[0]==rule for x in specs])
            j = sub[objective[sub].argmax()]
            _,cut,other = specs[j]
            results.append(dict(model=name,rule=rule,cut=cut,other=other,
                         objective=objective[j],**i.metric(dev,pred[j])))
    return pd.DataFrame(results).sort_values("objective",ascending=False,kind="stable").reset_index(drop=True)


def run_selection(neural,second=False):
    guard()
    if neural and not second and (OUT/"补样.json").exists():
        raise ValueError("First selection locked for the expanded experiment")
    name = "复选" if second else ("开发" if neural else "初选")
    tab, raw = rated()
    frame, scores = components(tab, neural)
    methods = blends(scores)
    if second:
        more, _ = extended()
        expanded_frame,new = components(more, neural, True)
        if not frame[["video_id","role","row"]].equals(expanded_frame[["video_id","role","row"]]):
            raise ValueError("Different target rows in expanded run")
        revised = blends(new)
        methods.update({"补样"+method:v for method,v in revised.items()})
        mean = {k:(scores[k]+new[k])/2 for k in scores}
        methods.update({"平均"+method:v for method,v in blends(mean).items()})
        signals = np.array([context_evidence(t) for t in raw[tab.role.ne("fit").to_numpy()]])
        for method in ["补样作答偏句式","补样偏句式","补样均衡"]:
            methods["语境"+method] = contextual(methods[method], signals)
    dev = frame.role.eq("dev").to_numpy()
    comparison = tune(frame[dev],{k:(e[dev],a[dev]) for k,(e,a) in methods.items()})
    win = comparison.iloc[0]
    e, a = methods[win.model]
    frame["期待分"] = e
    frame["已答分"] = a
    frame["联合分"] = e*(1-a)
    frame["新模型"] = predict(e,a,win.rule,win.cut,win.other).astype(int)
    print(comparison.to_string(index=False),flush=True)
    save(comparison, name+"比较")
    metrics = []
    for role in ["dev","check"]:
        part = frame[frame.role==role]
        for mark,mask in s.subsets(part.mark.to_numpy()):
            metrics.append(dict(group=role,part=mark,**i.metric(part[mask],part["新模型"].to_numpy()[mask])))
    stat = pd.DataFrame(metrics)
    print(stat.to_string(index=False))
    save(stat,name+"分组")
    available = frame[frame.role!="test"].copy()
    available["caption"] = escape_text(pd.Series(raw[tab.role.isin(["dev","check"]).values])).values
    save(available,name+"逐条")
    if not neural:
        return
    verify("基准")
    base = pd.read_csv(OUT/"基准.csv",dtype={"video_id":str})
    test = frame[frame.role=="test"].reset_index(drop=True)
    if not test[["row","video_id"]].equals(base[["row","video_id"]]):
        raise ValueError("Benchmark mismatch")
    for key in ["旧模型","旧分数"]:
        test[key] = base[key]
    save(test.drop(columns=["code","expect","answer","grade","cue","y"]),"新旧预测")
    files = ["基准.json","结构.json","训练.json",name+"比较.csv",name+"分组.csv",name+"逐条.csv","新旧预测.csv"]
    if second:
        files += ["再结构.json","再训练.json","补样.json"]
    (OUT/"选择.json").write_text(json.dumps(dict(model=win.model,rule=win.rule,cut=win.cut,
                          other=win.other, second=second,files=signature(files)),ensure_ascii=False,indent=2))


def order(who):
    return np.random.default_rng(SEED+{"A":71,"B":89}[who]).permutation(N)


def confirm():
    choice = verify("选择")
    for k in ["训练","结构","基准"]:
        verify(k)
    if choice.get("second"):
        for k in ["再训练","再结构","补样"]:
            verify(k)
    tab, raw = data()
    ref = tab.iloc[-N:].reset_index(drop=True)
    pred = pd.read_csv(OUT/"新旧预测.csv",dtype={"video_id":str})
    prev = pd.read_csv(OUT/"基准.csv",dtype={"video_id":str})
    if not pred[ref.columns].equals(ref) or not np.array_equal(pred["旧模型"],prev["旧模型"]):
        raise ValueError("Score alignment failed")
    e,a = pred["期待分"].to_numpy(),pred["已答分"].to_numpy()
    new = predict(e,a,choice["rule"],choice["cut"],choice["other"])
    if not np.array_equal(new,pred["新模型"]) or not np.allclose(e*(1-a),pred["联合分"]):
        raise ValueError("Scores failed to reproduce choices")
    return choice,pred,raw[-N:]


def freeze():
    guard()
    choice, _, captions = confirm()
    if (OUT/"补样.json").exists() and not choice.get("second"):
        raise ValueError("Finish the expanded comparison before freezing")
    for who in "AB":
        write_text(who,captions[order(who)])
    lock("冻结",[GUIDE,"抽样.json","选择.json","新旧预测.csv","A.tsv","B.tsv"], primary="A",
         secondary="B", cut=choice["cut"], other=choice["other"], rule=choice["rule"],
         model=choice["model"], n=N)


def decode(who, raw):
    ids = order(who)
    text = read_lines(OUT/(who+".tsv"),N)
    if not np.array_equal(raw[ids],text):
        raise ValueError("Evaluation text mismatch")
    values = parse(OUT/(who+".txt"),N)[np.argsort(ids)]
    return targets(values)


def diagnose(frame, labels, choice):
    gap = frame["新模型"].eq(1)
    false_pos = gap & labels.y.eq(0)
    false_neg = ~gap & labels.y.eq(1)
    # With a product rule, e < cut cannot pass even if the answer score were zero.
    insufficient = frame["期待分"].lt(choice["cut"])
    return np.select([false_pos & labels.expect.eq(0), false_pos & labels.answer.eq(1),
                      false_neg & insufficient, false_neg & ~insufficient],
                     ["误报_无具体期待","误报_文案已答","漏报_期待分不足","漏报_计入作答分后未过线"], default="一致")


EXTRA = {"补充1":1800,"补充2":1800}
SHAPES = {
    "具体指代":r"这[一几二三四个两种些类本条份句招番位组段场张封把座名项套件对]|那[一几个位本]|[这那][么样][做说回答看处理]|竟是|就是[他她它]|原来是",
    "行为指代":r"一个[小举动动作手势细节]|举动|动作|做法|反应|方式|这个细节|操作|手势|表情|这一招|回应|行为",
    "特殊对象":r"特别|特殊|神秘|最[美特别暖]|不一样|秘密|惊喜|礼物|约定|承诺|心愿|好消息|愿望|一个字|个字|别样|重要的|一份|一个人|身份|条件",
    "言语指代":r"这番|话语|一句话|几句话|说[的了]|回答|答复|提问|送上|嘱托|嘱咐|心里话|寄语|留言|对话|回击|正告|表态|谈话|驳斥",
    "后续转折":r"下一秒|没想到|后续|结果|谁知|等到|接下来|转折|本以为|原来|却|突然|一看|随后|背后|后来|真相|才发现|之后|之前|亮了|结局|看完|反转|瞬间",
    "具体问题":r"谁|哪[个些里儿]|原因|到底|为啥|猜|何以|什么|为何|如何|有多|能否|怎么|多少|怎样|几个|是否|意味着|有何|咋回事|秘诀|答案",
    "已给解释":r"[？?].{3,}|[“‘].{3,}[”’].*(?:话|做法|动作|反应|回应|回答|说)|(?:回应|表态|答复|回答|驳斥)[：:]",
    "未展开信息":r"重要|绝招|清单|提醒|警惕|请勿|注意|可别|千万|这些|不要|不能|这类|日期|时间|地点|公布|定了|揭晓|亮相|首[次个]|几[个条]|教你|千万",
}


def supplement():
    from transformers import AutoTokenizer
    guard()
    if (OUT/"补样.json").exists():
        raise ValueError("Already supplemented")
    verify("选择")
    tab, raw = data()
    d, h = s.history()
    seen = np.union1d(tab.row,h.row)
    used = d.loc[seen]
    pool = d[~d["keys"].isin(used["keys"]) & d["keys"].ne("")].copy()
    pool["loose"] = pool.caption.map(i.loose_key)
    pool = pool[~pool.loose.isin(used.caption.map(i.loose_key)) & pool.loose.ne("")].drop_duplicates("keys").drop_duplicates("loose")
    pool["marked"] = pool.caption.str.contains(i.MARK)
    tok = AutoTokenizer.from_pretrained(b.r.CHECKPOINT,local_files_only=True)
    def tokens(ids):
        return list(map(tuple,tok([i.words(v) for v in d.loc[ids,"caption"]],
                                  truncation=True,max_length=160)["input_ids"]))
    avoid = set(tokens(seen))
    chosen = {}
    rng = np.random.default_rng(SEED+88)
    for tag, pattern in SHAPES.items():
        mask = pool.caption.str.contains(pattern) & ~pool.index.isin(chosen)
        if tag!="已给解释":
            mask &= ~pool.marked
        # Half of each family has more context in which an answer could occur.
        split = pool.loc[mask,"caption"].str.len()
        for side, series in [("短",split<=split.median()),("长",split>split.median())]:
            ids = rng.permutation(series.index[series])[:300]
            left = 225
            for row,key in zip(ids,tokens(ids)):
                if key in avoid:
                    continue
                chosen[row] = (tag,side)
                avoid.add(key)
                left -= 1
                if not left:
                    break
            if left:
                raise ValueError(f"Insufficient {tag} {side}")
    rows = rng.permutation(list(chosen))
    if len(rows)!=sum(EXTRA.values()) or set(rows)&set(seen):
        raise ValueError("Supplement clash")
    extra = pd.DataFrame([chosen[k] for k in rows],columns=["shape","length"])
    extra["row"] = rows
    for col in ["account","video_id","month"]:
        extra[col] = d.loc[rows,col].to_numpy()
    save(extra,"补样")
    start = 0
    for name,n in EXTRA.items():
        write_text(name,d.loc[rows[start:start+n],"caption"].tolist())
        start += n
    lock("补样", ["补样.csv","抽样.json","开发比较.csv","开发分组.csv","开发逐条.csv",
                 "开发错例.csv"] + [k+".tsv" for k in EXTRA], n=len(extra), seed=SEED+88)
    print(extra.groupby(["shape","length"]).size().unstack())


def old_change():
    tab,_ = rated()
    prior = pd.read_csv(s.OUT/"盲样逐条.csv",dtype={"video_id":str})
    old = prior[["row","video_id","A","A判断","B","B判断","caption"]]
    both = tab[tab.role=="check"].merge(old,on=["video_id","row"],validate="one_to_one")
    if len(both)!=N or both.y.isna().any():
        raise ValueError("Previous audit not matched")
    for who in "AB":
        print(pd.crosstab(both[who+"判断"],both.y))
    print(pd.crosstab(both["A判断"],both.code))
    save(both,"旧盲样重判")


def stage_summary(f, reference, e_cut, a_cut):
    summaries = []
    for group, mask in s.subsets(f.mark.to_numpy()):
        for y, score, threshold in [("expect","期待分",e_cut),("answer","已答分",a_cut)]:
            chosen = mask & reference[y].notna().to_numpy()
            part = pd.DataFrame({"y":reference[y].to_numpy()[chosen]})
            pred = f[score].to_numpy()[chosen]>=threshold
            stats = i.metric(part,pred)
            stats.pop("passed")
            summaries.append(dict(task=y,part=group,cut=threshold,**stats))
    return pd.DataFrame(summaries)


def inspect_dev(name):
    ref = pd.read_csv(OUT/(name+"逐条.csv"),dtype={"video_id":str})
    ref = ref[ref.role.eq("dev")].copy()
    spec = pd.read_csv(OUT/(name+"比较.csv")).iloc[0].to_dict()
    ref["error"] = diagnose(ref,ref,spec)
    print(pd.crosstab(ref.error,ref.cue))
    e_cut, a_cut = (spec["cut"],spec["other"]) if spec["rule"]=="分别" else (.5,.5)
    print(stage_summary(ref,ref,e_cut,a_cut).to_string(index=False))
    save(ref[ref.error!="一致"],name+"错例")


def audit():
    from sklearn.metrics import cohen_kappa_score
    frozen = verify("冻结")
    choice, frame, raw = confirm()
    if frozen["primary"]!="A" or frozen["secondary"]!="B":
        raise ValueError("Unexpected primary reference")
    keys = ["冻结.json","A.txt","B.txt"]
    sig = signature(keys)
    labels = {who:decode(who,raw) for who in "AB"}
    if signature(keys)!=sig:
        raise ValueError("Changed coding during evaluation")
    if (OUT/"双判.json").exists():
        verify("双判")
    else:
        lock("双判",keys)
    for who,d in labels.items():
        frame[who] = d.code.where(d.y.eq(1),"0")
    results,ci,detected,rel = s.score_table(frame)
    stages = []
    separate = choice["rule"]=="分别"
    ec,ac = (choice["cut"],choice["other"]) if separate else (.5,.5)
    stats = []
    for who,d in labels.items():
        frame[who] = d.code
        frame[who+"盲号"] = np.argsort(order(who))+1
        frame[who+"期待"] = d.expect
        frame[who+"作答"] = d.answer
        frame[who+"缺口"] = d.y
        frame[who+"误差"] = diagnose(frame,d,choice)
        stages.append(stage_summary(frame,d,ec,ac).assign(reader=who))
        for part, mask in s.subsets(frame.mark.to_numpy()):
            col = frame.loc[mask,who+"误差"]
            stats.append(dict(reader=who,part=part,**col.value_counts().to_dict()))
    agree = []
    for part, mask in s.subsets(frame.mark.to_numpy()):
        for task in ["expect","answer","y"]:
            use = mask & labels["A"][task].notna() & labels["B"][task].notna()
            x,y = [labels[who].loc[use,task].astype(int) for who in "AB"]
            agree.append(dict(part=part,task=task,n=len(x),both_yes=int((x*y).sum()),a=int(x.sum()),
                              b=int(y.sum()),agree=(x==y).mean(),kappa=cohen_kappa_score(x,y)))
    err = pd.DataFrame(stats).fillna(0)
    frame["caption"] = escape_text(pd.Series(raw))
    frame["双判分歧"] = frame["A缺口"]!=frame["B缺口"]
    for name, table in [("新旧盲测",results),("配对区间",ci),("分型检出",detected),("等级信度",rel),
                       ("分步信度",pd.DataFrame(agree)),("分步成绩",pd.concat(stages)),("错误归因",err)]:
        save(table,name)
        print(table.to_string(index=False))
    save(frame,"新盲样逐条")
    save(frame[frame["A误差"]!="一致"],"主检验错例")
    save(frame[frame["双判分歧"]],"有无分歧")


if __name__ == "__main__":
    actions = {"prepare":prepare, "baseline":baseline, "train":train, "forms":forms, "labels":labels,
               "first":lambda:run_selection(False), "develop":lambda:run_selection(True), "freeze":freeze,
               "earlier":old_change, "inspect-first":lambda:inspect_dev("初选"),
               "inspect":lambda:inspect_dev("开发"), "audit":audit, "supplement":supplement,
               "refine":lambda:train(True), "more-form":lambda:forms(True),
               "compare":lambda:run_selection(True,True), "review":lambda:inspect_dev("复选")}
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=actions)
    actions[parser.parse_args().action]()
