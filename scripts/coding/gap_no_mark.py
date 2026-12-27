"""Independent media-by-year evaluation of information gaps without question marks."""
import argparse
import json
import re
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

import gap_expectation as e
from gap_expectation import b, g, i, s, escape_text, read_lines

OUT = e.OUT.parent / "七家无问号专项_201901-202611"
SEED = 630417
PER = 60
N = 56*PER
EXTRA = {"增样甲":1800, "增样乙":1800}
PANEL = g.PREV/"七家全量编码.csv"
KEYS = ["row","video_id","account","month"]


def save(df,name):
    df.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig",float_format="%.15g")


def digest(names):
    return {k:g.digest(OUT/k) for k in names}


def seal(name,files,**meta):
    with (OUT/(name+".json")).open("x",encoding="utf8") as f:
        json.dump(dict(files=digest(files),**meta),f,ensure_ascii=False,indent=2)
    print("Locked",name,flush=True)


def verify(name):
    obj = json.loads((OUT/(name+".json")).read_text())
    if obj["files"] != digest(obj["files"]):
        raise ValueError("Input changed: "+name)
    return obj


def textfile(name,raw):
    path = OUT/(name+".tsv")
    with path.open("x",encoding="utf8") as f:
        for no,caption in enumerate(raw,1):
            f.write(f"{no}\t{caption}\n")
    if list(raw)!=read_lines(path,len(raw)):
        raise ValueError("Text order mismatch")


def validate(panel,prior):
    test = panel[panel.role.eq("test")]
    cells = test.groupby(["account",test.month.str[:4]]).size()
    if (len(test)!=N or len(cells)!=56 or not cells.eq(PER).all() or test.account.nunique()!=7
            or set(test.month.str[:4])!=set(map(str,range(2019,2027)))
            or panel.caption.str.contains(i.MARK).any() or panel.caption.str.strip().eq("").any()
            or not panel.video_id.is_unique or not panel.row.is_unique or not panel["keys"].is_unique
            or not panel.loose.is_unique or len(panel)!=N+sum(EXTRA.values())
            or not panel.role.isin(["test","extra"]).all()):
        raise ValueError("Invalid sample")
    for k in ["row","video_id","keys","loose"]:
        if set(panel[k])&set(prior[k]):
            raise ValueError("Previous overlap: "+k)


STRATA = {
    "特指身份":r"这[位名个群座些家类种间栋身艘本辆所杯双条台幅张根枚]|[首第][位个一]|首次|首[个家位批]|他们|它们|她们|[他她它]是|神秘|身份|名字|姓[什啥]|真身",
    "措辞与对象":r"几[句个]|这[组番段句一]|[一两二三四五六七八九\d][个句话条件份招]|\b一封|特别|不一样|重要的|特殊|有话|重温|这[样么]|如此|惊喜|秘密|礼物|背后",
    "动作与情节":r"看到最后|打开|听到|注意到|看到|没想到|谁知|不料|结果|后续|发现|接下来|反应|应对|处理|处置|举动|动作|做法|操作|手势|出手|一幕|随后|这时|真相|原来|才知道|……",
    "评价与实质":r"(?:让人|令人|看完|之后|瞬间|最后|突然|背后|当场|回应|消息|表态|回复|发声|回答|有了|一个|[他的她]的).{0,18}(?:感动|暖|哭|泪|惊|赞|佩服|可爱|厉害|帅|破防|心酸|敬|绝|必看|…|！|亮了)|揭开|揭晓|看哭|这个细节|出炉|定了|还是|打动|感人|公布|呼吁|[的个]故事",
}


def prepare():
    if (OUT/"抽样.json").exists() or (OUT.exists() and any(OUT.glob("*.txt"))):
        raise ValueError("Already sampled")
    e.verify("双判")
    e.verify("冻结")
    e.verify("再训练")
    e.verify("再结构")
    prior, _ = e.extended()
    d,h = s.history()
    seen = np.union1d(h.row,prior.row)
    if not np.array_equal(d.loc[prior.row,"video_id"],prior.video_id):
        raise ValueError("Previous panel mismatch")
    d = d.copy()
    d["row"] = d.index
    d["loose"] = d.caption.map(i.loose_key)
    used = d.loc[seen]
    pool = d[~d.caption.str.contains(i.MARK) & ~d["keys"].isin(used["keys"]) & d["keys"].ne("")
             & ~d.loose.isin(used.loose) & d.loose.ne("")].copy()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(b.r.CHECKPOINT,local_files_only=True)

    def tokens(rows):
        strings = [i.words(t) for t in d.loc[rows,"caption"]]
        return list(map(tuple,tok(strings,max_length=160,truncation=True)["input_ids"]))

    oldtokens = set(tokens(seen))
    blocked = set(oldtokens)
    strict_keys, loose_keys = set(),set()
    rng = np.random.default_rng(SEED)

    def sample(rows,size):
        ids = rng.permutation(rows)
        chosen = []
        for start in range(0,len(ids),100):
            batch = ids[start:start+100]
            for row,word in zip(batch,tokens(batch)):
                k,l = pool.at[row,"keys"],pool.at[row,"loose"]
                if k in strict_keys or l in loose_keys or word in blocked:
                    continue
                strict_keys.add(k)
                loose_keys.add(l)
                blocked.add(word)
                chosen.append(row)
                if len(chosen)==size:
                    return chosen
        raise ValueError(f"Insufficient unused text, {len(chosen)}/{size}")

    test = []
    for _,cell in sorted(pool.groupby(["account",pool.month.str[:4]]),key=lambda pair:len(pair[1])):
        test.extend(sample(cell.index,PER))
    rng.shuffle(test)
    # Only the training supplement is enriched. Select the independent random sample first.
    pool = pool[~pool["keys"].isin(strict_keys) & ~pool.loose.isin(loose_keys)]
    if not pool.index.intersection(test).empty:
        raise ValueError("Holdout entered the enrichment pool")
    if (OUT/"初始抽样记录").exists():
        check_reservation(test)
    extra = {}
    for name,pattern in STRATA.items():
        ix = pool.caption.str.contains(pattern)
        lengths = pool.loc[ix,"caption"].str.len()
        for side,mask in [("短",lengths<=lengths.median()),("长",lengths>lengths.median())]:
            for row in sample(lengths.index[mask],450):
                extra[row] = name+side
    rows = list(rng.permutation(list(extra)))+test
    selected = d.loc[rows].copy()
    selected["role"] = np.where(selected.row.isin(test),"test","extra")
    selected["type"] = selected.row.map(extra).fillna("随机")
    validate(selected,used)
    checks = tokens(rows)
    if len(set(checks))!=len(rows) or set(checks)&oldtokens:
        raise ValueError("Truncated duplicates")
    OUT.mkdir(exist_ok=True)
    shutil.copyfile(e.OUT/e.GUIDE,OUT/e.GUIDE)
    save(selected[KEYS+["role","type"]],"抽样索引")
    start = 0
    for name,n in EXTRA.items():
        textfile(name,selected.caption.iloc[start:start+n].tolist())
        start += n
    seal("抽样",[e.GUIDE,"抽样索引.csv"]+[name+".tsv" for name in EXTRA],
         seed=SEED,n=N,per=PER,prior=len(seen),source=g.digest(PANEL),main="A",repeat="B",
         endpoint="unmarked only, primary ML, positive F1 > .70, precision and recall >= .60")
    print("reserved",N,"training supplement",len(extra),"prior",len(seen))


def check_reservation(row_ids):
    original = OUT/"初始抽样记录"/"抽样索引.csv"
    reserved = pd.read_csv(original).query("role=='test'").row
    if not np.array_equal(reserved,row_ids):
        raise ValueError("The independent sample changed")


def isolate():
    verify("抽样")
    names = {"抽样.json","抽样索引.csv",e.GUIDE,"增样甲.tsv","增样乙.tsv"}
    if {p.name for p in OUT.iterdir() if p.name not in {"._"+k for k in names}} != names:
        raise ValueError("Only allowed before annotation")
    files = [OUT/k for k in names]
    path = OUT/"初始抽样记录"
    path.mkdir()
    for f in files:
        f.rename(path/f.name)
    prepare()


def selection():
    plan = verify("抽样")
    if g.digest(PANEL)!=plan["source"] or g.digest(e.OUT/e.GUIDE)!=g.digest(OUT/e.GUIDE):
        raise ValueError("Panel or manual changed")
    idx = pd.read_csv(OUT/"抽样索引.csv",dtype={"video_id":str})
    panel = pd.read_csv(PANEL,dtype={"video_id":str},usecols=KEYS[1:]+["caption","escaped"],
                        keep_default_na=False).loc[idx.row].reset_index(drop=True)
    if not panel[KEYS[1:]].equals(idx[KEYS[1:]]) or not idx.role.tail(N).eq("test").all():
        raise ValueError("Order changed")
    mask = panel.escaped.eq(1)
    panel.loc[mask,"caption"] = panel.loc[mask,"caption"].str[1:]
    raw = panel.caption.to_numpy()
    if list(raw[:-N])!=[v for k,n in EXTRA.items() for v in read_lines(OUT/(k+".tsv"),n)]:
        raise ValueError("Supplement order changed")
    return idx, raw


def guard():
    if any((OUT/name).exists() for name in ["机器冻结.json","复核.tsv","预测冻结.json","A.tsv","B.tsv","A.txt","B.txt"]):
        raise ValueError("Selection has been locked")


def design(raw):
    return np.c_[np.array([list(s.clues(t).values()) for t in raw],dtype=np.float32),
                 s.a.design(raw),np.stack([s.additional(t) for t in raw]),
                 np.stack([e.cues(t) for t in raw]),np.stack([e.specificity(t) for t in raw])]


def structural(X,words,fit,target,y,seed=e.SEED,*,save_to=None):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from scipy.sparse import csr_matrix,hstack
    from threadpoolctl import threadpool_limits
    vec = TfidfVectorizer(analyzer="char",ngram_range=(1,3),min_df=2,sublinear_tf=True,dtype=np.float32)
    vec.fit(words[fit])
    z = hstack([csr_matrix(.32*X),vec.transform(words)*2],format="csr")
    tree = HistGradientBoostingClassifier(max_iter=165,max_leaf_nodes=8,min_samples_leaf=8,
            learning_rate=.06,l2_regularization=1.2,early_stopping=False,random_state=seed)
    lr = LogisticRegression(C=.75,max_iter=850)
    with threadpool_limits(limits=2):
        tree.fit(X[fit],y)
        lr.fit(z[fit],y)
    if save_to is not None:
        import joblib
        joblib.dump((vec,tree,lr),save_to)
    return np.vstack([tree.decision_function(X[target]),lr.decision_function(z[target])])


def check_prior(orig,rows,pred):
    if not np.array_equal(orig.row,rows) or not np.array_equal(orig["新模型"],pred):
        raise ValueError("Failed to reproduce prior decisions")


def baseline():
    guard()
    if (OUT/"基准.json").exists():
        raise ValueError("Benchmark already locked")
    refspec = e.verify("冻结")
    if (refspec["model"],refspec["cut"],refspec["other"],refspec["rule"])!=("语境补样偏句式",.30,.45,"分别"):
        raise ValueError("Unexpected prior")
    idx,new = selection()
    tab,raw = e.extended()
    frame,old = e.components(tab,True,True)
    ix = np.flatnonzero(tab.role.ne("fit"))
    words = np.array([i.words(t) for t in np.r_[raw,new[-N:]]],dtype=object)
    scores,files = {},["抽样.json"]
    for task,stem in [("expect","旧期待"),("answer","旧作答")]:
        fit = e.indices(tab,task)
        masked = pd.DataFrame(dict(source="main",y=tab[task].where(tab.role.eq("fit"))))
        files.extend([stem+"3.pt",stem+"4.pt",stem+".npy"])
        if (OUT/(stem+".json")).exists():
            verify(stem)
            all_out = np.load(OUT/(stem+".npy"))
        else:
            all_out = i.neural(masked,words[:len(tab)],fit,ix,str(OUT/(stem+"4")),penultimate=OUT/(stem+"3.pt"))
            np.save(OUT/(stem+".npy"),all_out)
            seal(stem,["抽样.json"]+files[-3:])
        delta = abs(all_out-old[task,"训练"]).max()
        print("max replay logit error",task,delta,flush=True)
        # Replay using the two checkpoints on the old control rows AND new sample.
        x = words[np.r_[ix,len(tab)+np.arange(N)]].tolist()
        scores[task,"训练"] = np.stack([e.prior_semantic(x,OUT/(stem+str(k)+".pt")) for k in (3,4)])
    base = np.r_[raw,new[-N:]]
    X = design(base)
    target = np.r_[ix,len(tab)+np.arange(N)]
    for task in ("expect","answer"):
        fit = e.indices(tab,task)
        scores[task,"结构"] = structural(X,words,fit,target,tab[task].to_numpy()[fit].astype(int))
    hints = np.array([e.context_evidence(t) for t in base[target]])
    p,a = e.contextual(e.blends(scores)["偏句式"],hints)
    for values in [p,a]:
        s.a.check_scores(values)
    pred = e.predict(p,a,"分别",.30,.45).astype(int)
    ref = pd.read_csv(e.OUT/"新旧预测.csv",dtype={"video_id":str})
    audit = np.flatnonzero(frame.role.eq("test"))
    check_prior(ref,frame.row.to_numpy()[audit],pred[audit])
    err = max(abs(p[audit]-ref["期待分"]).max(),abs(a[audit]-ref["已答分"]).max())
    if err>.001:
        raise ValueError(f"Prior scores not reproduced, error {err}")
    full = pd.concat([frame[KEYS+["role"]].replace({"role":{"test":"last"}}),idx.tail(N)[KEYS+["role"]]],ignore_index=True)
    full["旧期待"],full["旧作答"],full["旧模型"] = p,a,pred
    save(full,"基准")
    seal("基准",files+["基准.csv"],matched=len(ref),maxerr=float(err))


OBJECTS = (
    r"(?:这|那)(?:[一二两三四五六七八九十几\d]{0,2}[种类名个群位家些件辆身只张座栋艘支所扇条盏袋本场份片台枚套封道面座双杯匹碗幅段组招手]|一天|一年|一刻|一天|时候|一项)|首[位例个家名批]|这就是|他就是|竟是|竟然是|原来是|给[他她它]们|交给了?[他她它]们|[他她它]们[！!…]",
    r"话语|[一两二三四几\d这][个番段句]{1,2}(?:字|话)|[他她]的[话信]|[个这]名字|誓言|[祝嘱]福|嘱托|表白|回应|表态|回复|发声|回击|回答|答复|有话|语录|金句|话说|重温|发出.{0,4}(?:提醒|倡议|警告)|[这如][么样此]说",
    r"秘密|秘诀|特殊|神秘|另类|特别[的礼]|特别.{0,4}祝福|不一样|陌生|好消息|新消息|惊喜|礼物|心愿|约定|愿望|梦想|真身|宝贝|道具|宝物|背后的|背后藏|身世|身份|差异|区别|套路|经历|下落|去向|数字|含义|含意|原因|谜底|故事|理由|真相|往事|意想不到|没想到",
    r"操作|反应|处理|处置|动作|做法|行动|选择|手势|举动|方式|应对|细节|办法|一招|姿势|招数|变身|表情|冷静|机智|下意识|举止|答案|结果|结局|后续|一幕|奇迹|反转|这[样么]做|[这如][么样此](?:干|做|操作|回|说|应对)|长这样|竟然|当场|给你看",
    r"拆开|打开|见到|接过|看到|听到|读完|看完|得知|才知道|看到最后|最后.{0,3}秒|进去|里面|一看|发现|揭开|藏着|装着|里面是|身后|凑近|转身|接下来|下一秒|之后|那一刻|随后|以为|不料|谁知|结果却|没料到|刚想|突然|冲了|跳进|原来|可没|最后却",
    r"如何|什么|怎么|哪些|哪[个人里儿]|咋[办样]|为何|谁是|知不知道|猜猜|猜一猜|真正的|实际是|会不会|多[好重远高大长]|几何|到底|多久|多少|为何|咋回事|有多|有何|是否|能否|何为|何以|何时|缘何|为什么|是什么意思|意味着|真相在|答案在",
)
OBJ = [re.compile(p) for p in OBJECTS]
REACTION = re.compile(r"感动|可爱|共勉|暖心|动容|泪目|点赞|点.{0,4}赞|心疼|哭|看呆|惊呆|感人|温暖|笑|破防|铭记|惊喜|意外|好样|惊心|想不到|惊讶|沸腾|惊险|唏嘘|太[好牛帅酷美]|亮了|网友|帅|厉害|愣|吓|叫好|震撼|心酸|敬佩|佩服|感慨|让人|令人|值得|真棒|学习|加油")
FACT = re.compile(r"表示|强调|要求|指出|写[道着]|称[：:]|答[：:]|系|分别|原来[是为]|答案是|名[为叫]|名字是|叫作|就是|因[为此]|原因是|包括|宣布|实为|[：:][^：:，。！]{3,}|[“‘][^”’]{5,}[”’]|不实|不存在|造谣|谣言|已被|通报称|决定|绝不|强烈|敦促|必须|没有|是由|是为|这就是|成功|获救|平安|找回|归还")
ACTION = re.compile(r"让座|下跪|鞠躬|脱下|让出|递给|撑伞|拾起|搀扶|拉住|救下|打开|趴下|伸手|护住|抱起|下车|蹲下|扑向|救出|抢救|送到|扛起|挡住|跪地|追上|敬礼|举起|拍下|背起|抱住|转身|拦下|放下|跳[进下入]|冲[进入]|跳上|开门|脱掉|戴上|让路|写下|说出|拿出|跪下|跪在|停下|大喊|跑[来向出]|爬上|喊出")
DEFER = re.compile(r"这[么样]|如此|具体|看[这完看]|听[听完]|看完|戳|点击|视频|了解一下|一起|马上看|直击|揭秘|揭晓|答案|看懂|带你|重温|盘点|来感受|看这里|看最后|看到最后|深意|背后|告诉你|带你看|来了|公布|这就是|…|\.{3}|→|👇")


def relation(t):
    full,text = e.brief(t)
    main = re.split(r"网友(?:表示|直呼|留言|感叹|评论|称|说)?[：:]",text)[0] or text
    features = []
    for rg in OBJ:
        found = list(rg.finditer(main))
        hit = bool(found)
        left,right = (main[:found[-1].start()],main[found[-1].end():]) if hit else ("","")
        tail = re.split("[。！!，；]",right,maxsplit=1)[0]
        features.extend([hit,len(found),bool(rg.search(full)),hit and not FACT.search(main),
             hit and not ACTION.search(main),hit and len(main)<24,hit and bool(REACTION.search(main)),
             hit and bool(DEFER.search(main)),len(left)/40,len(right)/40,len(tail)/15,
             bool(re.search(r"^[、：:，。…！!]",right)),bool(re.search(r"^[，！。…!]",right)),
             bool(re.search(r"[他她它这那]的?$",left)),bool(re.search(r"的.{0,3}$",left))])
        for part in (left,right):
            features.extend([bool(r.search(part)) for r in (REACTION,FACT,ACTION,DEFER)])
            features.extend([bool(re.search(p,part)) for p in
                   (r"[“‘][^”’]{3,}[”’]",r"\d|[一二三四五六七八九十]{2}",r"、",r"[，。！!；：:]",r"所以|因[为此]|原来|其中|包括|分别|名叫|名为|就是|[他她]是")])
    features.extend([bool(re.search(p,main)) for p in (
        r"[这那](?:[几一两三四五六七\d])?[位座名家台群些身条所艘本类种扇个张套].{0,6}(?:刷新|创下|成为|竟|不得|要|将|让|能|有|只|值|帅|真|厉害|成功|禁止|最|居然|别|得到|就在|竟然|是|不能|已经)",
        r"原来.{0,7}这[样么]|这[么样]的?[回说做应干]|如此[说回表做]|长这[样么]|[来在]这[里儿]|[这那]就是.{0,10}[！!。…]$",
        r"(?:看到最后|接下来|下一秒|打开|转身|一看|看到|看完|听完|得知|了解|知道).{0,12}(?:感动|动容|愣|惊|哭|呆|吓|沸腾|泪|暖|笑|反应|一幕|…|绝了)",
        r"(?:巧妙|惊人|暖心|感人|机智|冷静|沉着|神奇|教科书|硬核|下意识|不寻常|特别|意外|紧急|神秘).{0,4}(?:应对|一幕|动作|反应|做法|举动|处理|处置|操作|行为|故事|回答|回应|方式|做法|礼物|道具|办法)",
        r"背后.{0,10}(?:真相|原因|故事|秘密|令人|让人|隐藏|暖|感动|动容|泪|感人|惊|…)|(?:真相|身份|答案|去向|时间|结果|结局|原因|细节|秘密).{0,5}(?:出炉|揭晓|公布|公开|确认|曝光|亮了|在这|来了|…)",
        r"了?[一两几三四五六七八九\d][个封句段份项招次点种][^，。！!]{1,5}[。!，！…]|给[了他她].{0,5}(?:惊喜|礼物)|特殊的|意想不到的|神秘的|不一样的|特别的",
        r"[他她它]的.{0,5}(?:名字|身份|反应|动作|举动|回答|选择|话|决定|表情|一生)|[一这]个动作|[一这]个举动|只[用说做问]|一招|三[个句]字|这样[回答]|这番话",
        r"^.{0,10}(?:首个|首位|首次|首名)|(?:首位|首名|首个).{2,14}(?:抵达|来了|亮相|到访|出席|访华|获奖|诞生|现身)",
        r"只有|却|意外|不料|竟然|谁知|来不及|原来|这才|没想到|没料到|突然|想不到",
        r"一是|二是|第一|第二|一起来|一图|一分钟|带你|指南|盘点|教程|提醒|注意|科普|推荐|知识|健康|速览|看懂|汇总|清单|政策|学会",
        r"就.{1,24}(?:发表谈话|答记者问|表态)|作出回应|答复|对此回应|首次回应|回应了|这样回应|如此回应|回应来了|表示回应|正式回应|回应[。！!…]*$",
        r"这一幕.{0,6}(?:暖|动容|感动|泪|震撼)|有一种|致敬|正能量|加油|祝福|共同|感谢|我爱你|好样|好美|可爱|祝愿|祝贺|一路走好")])
    return np.array(features,dtype="float32")


def training():
    idx,new = selection()
    e.verify("再训练")
    prior,raw = e.extended()
    keep = ~prior.mark & prior.role.isin(["fit","dev","check"])
    old = prior.loc[keep,KEYS+["role","code"]].copy()
    old["role"] = old.role.replace({"check":"dev"})
    extra = idx.iloc[:-N][KEYS].copy().assign(role="fit")
    extra["code"] = np.concatenate([e.parse(OUT/(k+".txt"),n) for k,n in EXTRA.items()])
    merged = pd.concat([old,extra],ignore_index=True)
    ref = pd.concat([merged.drop(columns="code"),e.targets(merged.code.to_numpy())],axis=1)
    all_rows = pd.concat([ref,idx.tail(N)[KEYS+["role"]]],ignore_index=True)
    text = np.r_[raw[keep.values],new]
    if (not all_rows.video_id.is_unique or not all_rows.row.is_unique
            or any(re.search(i.MARK,t) for t in text)
            or not all_rows.loc[all_rows.role.eq("test"),["expect","answer","y"]].isna().all().all()
            or not all_rows.loc[all_rows.role.eq("test"),"row"].equals(all_rows.row.tail(N))):
        raise ValueError("Training data contamination")
    return all_rows,text


def fit():
    guard()
    if (OUT/"专项.json").exists():
        raise ValueError("Already trained")
    files = ["抽样.json"]+[k+".txt" for k in EXTRA]
    inputs = digest(files)
    tab,raw = training()
    target = np.flatnonzero(tab.role.ne("fit"))
    words = np.array([i.words(t) for t in raw],dtype=object)
    counts = tab.iloc[:-N].groupby("role").agg(n=("role","size"),expect=("expect","sum"),
                                                 answered=("answer","sum"),gap=("y","sum"))
    print(counts.to_string(),flush=True)
    save(counts.reset_index(),"专项分布")
    X = np.c_[design(raw),np.stack([relation(t) for t in raw])]
    values = {"rows":tab.row.to_numpy()[target]}
    for task in ["expect","answer","y"]:
        fit_rows = e.indices(tab,task) if task!="y" else np.flatnonzero(tab.role.eq("fit"))
        y = tab[task].to_numpy()[fit_rows].astype(int)
        values[task] = structural(X,words,fit_rows,target,y,seed=SEED)
        values[task+"_train"] = tab.row.to_numpy()[fit_rows]
        print(task,len(y),y.sum(),flush=True)
    values["context"] = np.array([e.context_evidence(t) for t in raw[target]])
    np.savez(OUT/"专项.npz",**values)
    if digest(files)!=inputs:
        raise ValueError("Changed during fitting")
    seal("专项",files+["专项分布.csv","专项.npz"],seed=SEED)


def semantic():
    guard()
    if (OUT/"语义.json").exists():
        raise ValueError("Already trained")
    files = ["抽样.json"]+[k+".txt" for k in EXTRA]
    sig = digest(files)
    tab,raw = training()
    target = np.flatnonzero(tab.role.ne("fit"))
    fit_rows = np.flatnonzero(tab.role.eq("fit"))
    words = np.array([i.words(t) for t in raw],dtype=object)
    masked = pd.DataFrame(dict(source="main",y=tab.y.where(tab.role.eq("fit"))))
    if not masked.y.iloc[target].isna().all():
        raise ValueError("Labels outside training")
    logits = i.neural(masked,words,fit_rows,target,str(OUT/"语义4"),penultimate=OUT/"语义3.pt")
    np.savez(OUT/"语义.npz",rows=tab.row.to_numpy()[target],logits=logits,train=tab.row.to_numpy()[fit_rows])
    if digest(files)!=sig:
        raise ValueError("Inputs changed")
    seal("语义",files+["语义.npz","语义3.pt","语义4.pt"],seed=i.SEED)


REVIEW = N//8


def evidence(t):
    full,body = e.brief(t)
    text = re.split(r"网友(?:表示|直呼|留言|感叹|评论|称|说)?[：:]",body)[0] or body
    lead = re.search(r"(?:驳斥|回击|回答|回应|答复|回复|回怼|反驳|表态|警告|抨击|答记者问)",text)
    if lead:
        pre,post = text[:lead.start()],text[lead.end():]
        if re.search(r"积极|主动|精准|有效|[未不]予|没有|尚未|拒绝|热情|耐心|敬礼|挥手|逐一|等待|希望|及时",pre[-5:]):
            return -1.,.3
        if (re.search(r"[“‘][^”’]{4,}[”’]|[：:][^！？。]{4,}",post)
               or re.search(r"(?:是.{0,5}内政|决不|绝不|绝非|必将|敦促|停止|只会|应当|强烈|反对|不容|不允许|岂能|毫无|必须|坚决|不要|不得|不能|谣言|不实).{0,16}[！!。][^，！!。]{0,12}$",pre)
               or re.search(r"(?:来了|称|表示)?[。！，!].{0,24}(?:停职|处罚|公布|拘留|属实|不实|造谣|不会|不能|没有|绝不|必须)",post)):
            return 0.,1.7
        if re.search(r"(?:如此|这[样么]|集体|首次|直接|正面|正式)$",pre) and not FACT.search(post):
            return .65,-1.6
    explicit = bool(re.search(r"名[为叫]|叫作|[：:]是|分别|包括|原因是|答案是|[一二]是|原来是[^他她它]|因为|[：:][“‘]|[、].+、",text))
    if (ACTION.search(text) and re.search(r"举动|动作|反应|行为|手势|画面|这一幕|这[一几]招",text)
            and not re.search(r"接下来|然后|打开后|看到最后|没想到|之后",text)):
        return 0.,1.45
    if (re.search(r"[“‘][^”’]{4,}[”’]",text) and re.search(r"这[一段句话番]|一[句话番]|他的回答|她的回答|字[！!。]",text)):
        return 0.,1.4
    if (re.search(r"不论|无论|不管|何必|质问|怎能|反问|会想到|谁不|想不想|谁还|怎么可能|这样的.{0,4}(?:快乐|幸福|中国|生活|浪漫|城市|美好|春天|日子|美景)|这[个种](?:行为|道理|观点|说法)|[这那]一刻的|这个小家伙|分享.{0,10}、|[这那]样[一的].{0,4}镜头",text)
            or (explicit and re.search(r"动作|方法|原因|结果|如何|为何|何以|哪[位个]",text))):
        return -.9,.95
    if explicit:
        return 0.,0.
    if re.search(r"(?:打开|拆开|听完|得知|看到最后|看完|一看|看后|打开后|接下来|下一秒|一转身|揭开|一瞬间).{0,10}(?:泪|吓|动容|惊|愣|暖|感动|沉默|呆住|一幕|傻眼|哭|震撼|笑喷|破防|…)|(?:面对|最后|危急|关键时刻|紧急|随后|现场|他们|她们|民警|老人|他|她|当场).{0,15}(?:机智|冷静|沉着|及时|勇敢|果断|紧急|巧妙)?.{0,2}(?:应对|处置|出手了|反应|做法|神操作)(?:[。！!…，]|$)|(?:反应|举动|做法|处理|处置|应对|动作|名字|行为|表现|头像|背后的故事).{0,7}(?:感动|暖|赞|绝了|泪|动容|意外|惊|佩服|亮了|眼前一亮)",text):
        return 1.8,-1.45
    if re.search(r"(?:首位|首名|第一位).{1,9}(?:到访|访华|出席|抵达|来华|现身|亮相|获奖|诞生|来了)|(?:展示|送上|送来|送出|收到|送给|带来|给了|送出|念出|读出).{0,12}(?:礼物|礼品|祝福|快递|秘密|惊喜|包裹|心愿|好消息|[的上]文字|的话|回礼|特殊|神秘)|(?:这[座种群家位些艘身本个名]|这就是).{0,8}(?:刷新|首次|第一|将会|必须|事关|赶紧|主动|禁止|帅|创造|创下|不能|不再|停止|成功|限制|值得)|(?:发现|挖出|揭开|背后|揭秘|曝光|意外|原来).{0,12}(?:差异|秘密|好处|真相|故事|套路|幕后|身份|内幕|原因|含义|意义|奥秘|竟是|长这样|这么做)|(?:有话要说|有话说|有话想说|授予给?[他她]们|[这那]一天.{0,12}铭记|[这那]一刻.{0,8}铭记|这[样么]做的|这样干|神秘.{0,3}道具|竟是[他她它][！!。…]*)",text):
        return 1.65,-1.3
    if re.search(r"这[组身座家类艘本只]|\b首[位名]|这[番段].{0,8}话|[他她]的(?:名字|身份)|这[一几]?招|[这几两三\d]个(?:字|要求|条件|梦想)|集体发声|如此[回做]|给.{0,8}上了一课|感人.{0,5}故事|[个的]故事.{0,6}(?:感动|暖|泪)|[这那]一刻.{0,7}惊艳|内容亮了|(?:身份|名单|去向|结果|真相).{0,4}(?:确定|公布|曝光|在这|查明|揭晓)|特别的.{0,4}(?:观众|祝福|礼物)",full):
        return .85,-.65
    return 0.,0.


def score_inputs():
    tab,raw = training()
    keep = tab.role.ne("fit").to_numpy()
    frame = tab.loc[keep].reset_index(drop=True)
    for name in ["基准","专项","语义"]:
        verify(name)
    ref = pd.read_csv(OUT/"基准.csv",dtype={"video_id":str})
    base = ref.set_index("row").loc[frame.row].reset_index()
    if (not base[KEYS].equals(frame[KEYS]) or not base.role.replace({"check":"dev"}).equals(frame.role)
            or not base["旧模型"].isin([0,1]).all()):
        raise ValueError("Benchmark rows shifted")
    for col in ["旧期待","旧作答","旧模型"]:
        frame[col] = base[col]
    ft = tab.loc[~keep,"row"].to_numpy()
    with np.load(OUT/"专项.npz") as h,np.load(OUT/"语义.npz") as nn:
        for cache in [h,nn]:
            if not np.array_equal(cache["rows"],frame.row):
                raise ValueError("Incorrect target IDs")
        for key in ("expect","answer","y"):
            rows = ft if key!="answer" else tab.row.to_numpy()[e.indices(tab,"answer")]
            if not np.array_equal(h[key+"_train"],rows):
                raise ValueError("Incorrect labels")
        if not np.array_equal(nn["train"],ft):
            raise ValueError("Incorrect semantic training set")
        weights = {k:.55*h[k][0]+.45*h[k][1] for k in ("expect","answer","y")}
        hints = h["context"]
        neural = nn["logits"][-2:].mean(axis=0)
    from scipy.special import expit,logit
    old = (base["旧期待"].to_numpy(),base["旧作答"].to_numpy())
    for v in old:
        s.a.check_scores(v)
    pair = (expit(weights["expect"]),expit(weights["answer"]))
    context = e.contextual(pair,hints)
    mix = tuple(expit(.5*logit(np.clip(q,1e-7,1-1e-7))+.5*logit(np.clip(p,1e-7,1-1e-7)))
                for p,q in zip(context,old))
    direct = expit(.65*weights["y"]+.35*neural)
    methods = {"原分步":old,"专项分步":pair,"专项语境":context,"两版分步":mix}
    hints = np.array([evidence(t) for t in raw[keep]])
    methods["前后文分步"] = e.contextual(mix,hints)
    methods["前后文原分步"] = e.contextual(old,hints)
    methods["前后文专项"] = e.contextual(context,hints)
    single = {"句式直接":expit(weights["y"]),"语义直接":expit(neural),"联合直接":direct,
              "分步与直接":.5*direct+.5*mix[0]*(1-mix[1]),
              "语境与直接":.5*direct+.5*context[0]*(1-context[1])}
    for name,x in single.items():
        methods[name] = x,np.zeros_like(x)
    for x,y in methods.values():
        s.a.check_scores(x)
        s.a.check_scores(y)
    return frame,raw[keep],methods


def choose(dev,methods):
    if not dev.role.eq("dev").all() or not dev.y.isin([0,1]).all():
        raise ValueError("Only development material can be scored here")
    scores = e.tune(dev,methods)
    scores = scores[~(scores.rule.eq("分别") & scores.model.isin(
        [k for k,(_,v) in methods.items() if np.all(v==0)]))]
    return scores.reset_index(drop=True)


def risk(methods,pred):
    # Balance candidates for false negatives and false positives. No label is used.
    def product(name):
        p,a = methods[name]
        return p*(1-a)
    votes = np.stack([product(k) for k in ["原分步","专项语境","语义直接","句式直接","前后文分步"]])
    avg = votes.mean(axis=0)
    potential = .50*avg+.30*votes.max(axis=0)+.20*votes.std(axis=0)
    return np.where(pred,.78*(1-avg)+.22*votes.std(axis=0),potential)


def rank_for_review(score,pred,count):
    if len(pred)!=len(score) or not np.isfinite(score).all() or not 0<count<=len(pred):
        raise ValueError("Invalid review scores")
    # Spend at least three quarters of the budget on model negatives when available.
    pos = np.flatnonzero(pred)
    neg = np.flatnonzero(~np.asarray(pred,dtype=bool))
    npos = max(count-len(neg),min(len(pos),count//4))
    top = lambda ix,n: ix[np.argsort(-score[ix],kind="stable")[:n]]
    return np.r_[top(pos,npos),top(neg,count-npos)]


def compare():
    guard()
    frame,raw,methods = score_inputs()
    dev = frame.role.eq("dev").to_numpy()
    dev_methods = {k:(p[dev],a[dev]) for k,(p,a) in methods.items()}
    d = frame[dev].copy()
    table = choose(d,dev_methods)
    win = table.iloc[0]
    p,a = methods[win.model]
    pred = e.predict(p,a,win.rule,win.cut,win.other)
    frame["机器"] = pred.astype(int)
    frame["复核排序分"] = risk(methods,pred)
    frame["第一分"] = p
    frame["第二分"] = a
    frame["特征直接"] = methods["句式直接"][0]
    frame["语义直接"] = methods["语义直接"][0]
    d = frame[dev].copy()
    review = rank_for_review(d["复核排序分"].to_numpy(),pred[dev],len(d)//8)
    mask = np.zeros(len(d),dtype=bool)
    mask[review]=True
    d["复核"] = mask
    d["文案"] = escape_text(pd.Series(raw[dev])).values
    print("benchmark",i.metric(d,d["旧模型"]),flush=True)
    print(table.to_string(index=False),flush=True)
    print(pd.crosstab([d.y,d["机器"]],d["复核"]),flush=True)
    cols = KEYS+["旧模型","旧期待","旧作答","机器","第一分","第二分","特征直接","语义直接","复核排序分"]
    save(frame.loc[~dev,cols],"机器预测")
    save(table,"开发比较")
    save(d,"开发逐条")
    sig = digest(["抽样.json","基准.json","专项.json","语义.json","机器预测.csv","开发比较.csv","开发逐条.csv"])
    (OUT/"选择.json").write_text(json.dumps(dict(files=sig,model=win.model,rule=win.rule,
            cut=win.cut,other=win.other,budget=REVIEW),ensure_ascii=False,indent=2))


def machine():
    spec = verify("选择")
    for name in ["基准","专项","语义"]:
        verify(name)
    idx,raw = selection()
    f = pd.read_csv(OUT/"机器预测.csv",dtype={"video_id":str})
    if not f[KEYS].equals(idx.tail(N)[KEYS].reset_index(drop=True)):
        raise ValueError("Mismatched prediction rows")
    for k in ["第一分","第二分","旧期待","旧作答","特征直接","语义直接"]:
        s.a.check_scores(f[k].to_numpy())
    if (not np.array_equal(e.predict(f["第一分"],f["第二分"],spec["rule"],spec["cut"],spec["other"]),f["机器"])
            or not np.array_equal(e.predict(f["旧期待"],f["旧作答"],"分别",.30,.45),f["旧模型"])):
        raise ValueError("Changed predictions")
    ids = rank_for_review(f["复核排序分"].to_numpy(),f["机器"].to_numpy(),REVIEW)
    return f,raw[-N:],np.random.default_rng(SEED+17).permutation(ids)


def shortlist():
    guard()
    f,raw,ids = machine()
    textfile("复核",raw[ids])
    seal("机器冻结",["选择.json","复核.tsv","机器预测.csv",e.GUIDE],n=len(f),
         review=len(ids),primary="A",secondary="B",model="机器",additional="机器加复核")


def order(who):
    return np.random.default_rng(SEED+{"A":301,"B":791}[who]).permutation(N)


def combine(f,ids,review):
    if (len(ids)!=len(review) or len(ids)!=len(np.unique(ids)) or min(ids)<0 or max(ids)>=len(f)
            or not f.index.equals(pd.RangeIndex(len(f)))):
        raise ValueError("Incorrect review indexes")
    out = f.copy()
    out["复核编号"] = 0
    out["复核标签"] = ""
    out["机器加复核"] = f["机器"]
    out.loc[ids,"复核编号"] = 1+np.arange(len(ids))
    out.loc[ids,"复核标签"] = review
    out.loc[ids,"机器加复核"] = e.targets(review).y.to_numpy()
    return out


def finalized():
    verify("机器冻结")
    f,raw,ids = machine()
    if list(raw[ids])!=read_lines(OUT/"复核.tsv",REVIEW):
        raise ValueError("Changed shortlist")
    review = e.parse(OUT/"复核.txt",REVIEW)
    return combine(f,ids,review),raw


def freeze():
    if any((OUT/k).exists() for k in ["A.tsv","B.tsv","A.txt","B.txt","预测冻结.json"]):
        raise ValueError("Already issued")
    sig = digest(["复核.txt"])
    out,raw = finalized()
    save(out,"全部预测")
    if digest(["复核.txt"])!=sig:
        raise ValueError("Review changed")
    for who in "AB":
        textfile(who,raw[order(who)])
    seal("预测冻结",["机器冻结.json","复核.txt","全部预测.csv","A.tsv","B.tsv",e.GUIDE],
         n=N,review=REVIEW,primary="A",repeat="B",method="机器",secondary="机器加复核")


def decode(who,raw):
    ids = order(who)
    if list(raw[ids])!=read_lines(OUT/(who+".tsv"),N):
        raise ValueError("Wrong blind order")
    codes = e.parse(OUT/(who+".txt"),N)[np.argsort(ids)]
    return e.targets(codes)


MODELS = ["旧模型","机器","机器加复核"]


def paired(f,who,reps=5000):
    groups = f.groupby(["account",f.month.str[:4]]).indices
    if len(groups)!=56 or any(len(ix)!=PER for ix in groups.values()):
        raise ValueError("Unexpected blind strata")
    rng = np.random.default_rng(SEED+2)
    y = f[who+"缺口"].to_numpy(dtype=int)
    p = f[MODELS].to_numpy(dtype=int)
    arr = np.c_[2*p*y[:,None],p+y[:,None]]
    sums = np.zeros((reps,6))
    for ix in groups.values():
        sums += arr[rng.choice(ix,(reps,len(ix)),replace=True)].sum(axis=1)
    score = np.divide(sums[:,:3],sums[:,3:],out=np.full((reps,3),np.nan),where=sums[:,3:]>0)
    out = []
    for name,k,j in [(MODELS[k],k,None) for k in range(3)]+[("机器−旧模型",1,0),("机器加复核−旧模型",2,0),("机器加复核−机器",2,1)]:
        x = score[:,k] if j is None else score[:,k]-score[:,j]
        v = x[np.isfinite(x)]
        lo,hi = np.quantile(v,[.025,.975]) if len(v) else (np.nan,np.nan)
        out.append(dict(reader=who,method=name,lo=lo,hi=hi,valid=len(v)))
    return pd.DataFrame(out)


def audit():
    from sklearn.metrics import cohen_kappa_score
    spec = verify("预测冻结")
    if spec["primary"]!="A" or spec["method"]!="机器":
        raise ValueError("Changed primary reference")
    out,raw = finalized()
    sealed = pd.read_csv(OUT/"全部预测.csv",dtype={"video_id":str},keep_default_na=False)
    pd.testing.assert_frame_equal(out,sealed,check_exact=False,rtol=1e-10,atol=1e-12,check_dtype=False)
    files = ["预测冻结.json","A.txt","B.txt"]
    sig = digest(files)
    ratings = {who:decode(who,raw) for who in "AB"}
    if sig!=digest(files):
        raise ValueError("Labels changed")
    if (OUT/"双判.json").exists():
        verify("双判")
    else:
        seal("双判",files)
    metrics,intervals,errors,bycue = [],[],[],[]
    review = out["复核编号"].gt(0)
    for who,d in ratings.items():
        out[who] = d.code
        out[who+"编号"] = np.argsort(order(who))+1
        out[who+"缺口"] = d.y
        intervals.append(paired(out,who))
        for name in MODELS:
            pred = out[name]
            metrics.append(dict(reader=who,method=name,**i.metric(d,pred)))
            for cue in ["Q","R","S","T"]:
                sub = d.y.eq(1)&d.cue.eq(cue)
                bycue.append(dict(reader=who,method=name,kind=cue,n=int(sub.sum()),tp=int(pred[sub].sum())))
            for group,mask in [("复核区",review),("其余",~review)]:
                errors.append(dict(reader=who,method=name,subset=group,**i.metric(d[mask],pred[mask])))
    a,b = ratings["A"],ratings["B"]
    kappa = pd.DataFrame([dict(n=len(out),agree=(a.y==b.y).mean(),both=int((a.y*b.y).sum()),
             onlyA=int((a.y>b.y).sum()),onlyB=int((a.y<b.y).sum()),kappa=cohen_kappa_score(a.y,b.y),
             weighted=cohen_kappa_score(a.grade,b.grade,labels=[0,1,2],weights="linear"))])
    out["文案"] = escape_text(pd.Series(raw))
    out["机器纠错"] = (out["机器"]!=a.y)&(out["机器加复核"]==a.y)
    out["复核引错"] = (out["机器"]==a.y)&(out["机器加复核"]!=a.y)
    print("Reviews, corrections, regressions",int(review.sum()),out["机器纠错"].sum(),out["复核引错"].sum())
    for name,table in [("无问号盲测",pd.DataFrame(metrics)),("配对区间",pd.concat(intervals)),
                       ("复核分组",pd.DataFrame(errors)),("分型检出",pd.DataFrame(bycue)),("盲判信度",kappa)]:
        print(table.to_string(index=False))
        save(table,name)
    save(out,"无问号逐条")
    save(out[out["机器"]!=a.y],"机器错例")
    save(out[out["机器加复核"]!=a.y],"复核后错例")
    save(out[a.y!=b.y],"盲判分歧")


if __name__=="__main__":
    commands = {"prepare":prepare,"isolate":isolate,"baseline":baseline,"fit":fit,"semantic":semantic,
                "compare":compare,"shortlist":shortlist,"freeze":freeze,"audit":audit}
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=commands)
    commands[parser.parse_args().action]()
