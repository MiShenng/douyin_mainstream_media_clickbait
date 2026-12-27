"""Frozen BGE text + learned two-stage gap classifier. 2026 is never used to fit or tune."""
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, cohen_kappa_score, precision_recall_fscore_support)
from threadpoolctl import threadpool_limits

from ml_panel import OUT as PREV, normalize, clean_text, SEED, digest

OUT = PREV.parent / "七家信息缺口三级_201901-202611"
HISTORY = PREV / "复现材料/历史判读/blind.tsv"
SUPP = PREV / "blind.tsv"
ROLES = ("prior", "train")
TASKS = ("refany", "core", "refold")


def save(frame, name):
    frame.to_csv(OUT / (name + ".csv"), index=False, encoding="utf-8-sig", float_format="%.10g")


def parse(content, n):
    codes = []
    for line in content.splitlines():
        first, token = line.split()
        if (int(first) != len(codes)+1 or len(token) != min(n-len(codes), 10)
                or not re.fullmatch("[012U]+", token)):
            raise ValueError(f"Line {line} invalid, expected ID {len(codes)+1}")
        codes.extend(token)
    if len(codes) != n:
        raise ValueError(f"Missing labels, {len(codes)} of {n}")
    return np.array([float(c) if c != "U" else np.nan for c in codes])


def targets(a, b):
    valid = np.isfinite(a) & np.isfinite(b)
    grade = np.where(valid & (a == b), a, np.nan)
    anygap = np.where(valid & ((a > 0) == (b > 0)), (a > 0).astype(float), np.nan)
    core = np.where(grade > 0, grade - 1, np.nan)
    return grade, anygap, core


def guard(d, z):
    if (not z.row.is_unique or not z.video_id.is_unique or
            not np.array_equal(z[["video_id", "role", "fold"]].values,
                               d.loc[z.row, ["video_id", "role", "fold"]].values)):
        raise ValueError("Caption index mismatch")
    test = z.role.eq("test2026")
    if not np.array_equal(test, d.loc[z.row, "month"].ge("2026-01")):
        raise ValueError("Invalid holdout")
    groups = d.caption.map(lambda t: normalize(clean_text(t) or t))
    if d.fold.groupby(groups).nunique().max() != 1:
        raise ValueError("Text grouped across folds")
    if set(groups[z.row[test]]) & set(groups[z.row[~test]]):
        raise ValueError("Holdout group overlaps")


def load_panel():
    d = pd.read_csv(PREV/"七家全量编码.csv", dtype={"video_id": str, "profile_count_raw": str},
                    keep_default_na=False, low_memory=False)
    d["like_display"] = pd.to_numeric(d.like_display.replace("", np.nan)).astype("Int64")
    if (len(d) != 186284 or not d.video_id.is_unique or d.like_display.count() != 183589
            or d.gap.sum() != 14401 or set(d.fold) != set(range(5))):
        raise ValueError("Binary benchmark changed")
    escaped = d.escaped == 1
    d.loc[escaped, "caption"] = d.loc[escaped, "caption"].str[1:]
    if not d.caption.str.len().eq(d.title_length).all():
        raise ValueError("Caption lengths changed")
    z = pd.read_csv(PREV/"双判索引.csv", dtype={"video_id": str}).rename(columns={"gap": "refold"})
    if z.role.value_counts().to_dict() != dict(prior=1174, train=586, extra=500, test2026=616):
        raise ValueError("Sampling frame changed")
    guard(d, z)
    for k, path, n, sha in [
        ("H", HISTORY, 1174, "3f74a79096ad6216d98f9e6b167e95bbd3c4b256510112f30a09dfa86cd9ed7c"),
        ("N", SUPP, 1702, "c7df50afa09731878c8e9a766b0b164be4265e69c11bffff62cde1733a2c9aa1"),
    ]:
        r = z[z.role.eq("prior") == (k == "H")].sort_values("id")
        txt = "".join(f"{i}\t{d.at[j,'caption']}\n" for i, j in zip(r.id, r.row))
        if digest(path) != sha or txt != path.read_text() or list(r.id) != list(range(1, n+1)):
            raise ValueError("Misaligned blind records " + k)
        for reader in "AB":
            raw = (OUT/"盲判"/(reader+k+".txt")).read_text()
            z.loc[r.index, "grade"+reader] = parse(raw, n)
    z["ref3"], z["refany"], z["core"] = targets(z.gradeA.to_numpy(), z.gradeB.to_numpy())
    print("Double ratings", z.groupby("role")[["ref3","refany","core","refold"]].count(),
          "\n", pd.crosstab(z.gradeA, z.gradeB), flush=True)
    return d, z


CLUES = [
    r"如何|为什么|为何|怎么|为啥|何以|缘何|有何|有多|背后|咋回事|意味着什么",
    r"什么|谁|哪[里个些儿种]|哪[一二三四五六七八九]\w|多少|几[种个名天]|能否|是否|可否",
    r"[?？]|何时|何处|怎样|几时|哪天|几何|何在|咋|有没有|能不能|会不会|何谓|啥",
    r"你[们我]?(?:知道|了解|想|记得|会|喜欢|觉得|支持|怎么看|认为|愿意|见过|选)|留言|谁能不|难道|记住了吗",
    r"你[也还都]?(?:敢|有|能|会|想|愿|是)|你呢|有没有[人你]|是你吗|一起[为给]|评论区|认同吗|是不是也",
    r"下[一1]秒|随后|接下来|最后|紧接着|正当|没想到|竟然|却|结局|后续|反转|结果|才发现|背后的故事",
    r"这[么样]|这么做|这[一几些个句话番份]|此[事人]|这位|一个[举动作回答细节]|一句话|几个字|这幕|这个人|那一刻|这样的",
    r"这[个一]?(?:细节|动作|举动|句话|招|做法|件事|表情|番话|句话|幕)|这一[幕句]|一个举动|这样[做说答]|一个动作|这么[做说答]",
    r"(?:回应|答复|解释|这么说|这样说|发声|来了|给出答案|亮了|真相|结局|后续|答案|还原|告诉你|揭秘|话|一幕|反应|一招|细节|竟是|看这里)[。!！?？…↓👇~]*$",
    r"(?:回应|表示|说|称|指出|通报|解释|强调|就是|答复|告诉)[：:，“][^?？]{4,}",
    r"[:：][^?？]{6,}$|因为|原来是|原因是|答案是|分别是|是因为|为此|其中|据了解",
    r"回应|回复|答复|真相|答案|原因|结果|揭秘|曝光|怎么说|怎么做|这么[说做]|这样[说做]|说了[啥什]|做了[啥什]|谜底|背后|反应",
    r"来看|戳|一起来|听听|带你|教你|看完|告诉你|看这里|详解|来听|一图|一分钟|视频中|视频里|↓|👇|点击|看懂|解读|揭开|揭晓|速看|一起看",
    r"据悉|通报|称|获悉|当地时间|消息|报道|截至|记者|介绍|[0-9]+月[0-9]+日|明确",
    r"[。！!，,].{0,7}(?:如何|为什么|为何|怎么|为啥|何以|究竟|到底|原来|背后|有何|有多|怎样|是什么)",
    r"已经|成功|救[下出起]|完成|宣布|发布|发现|获得|发生|实现|夺得|救助|获救|建成|出台|成立|上涨|下降|受伤|遇难|去世|牺牲|夺冠|被抓|找到了|了[！!，。]",
    r"^(?:[“【#]*)(?:如何|什么|谁|为何|怎么|为啥|为什么|哪|如何|怎样|这是|这一幕|看这一|究竟|到底)",
    r"(?:…{1,}|\.\.\.|→|↓|👇)[!！?？。]*$",
    r"[？?].{0,18}(?:回应|揭秘|答复|解释|这么说|这样说|发声|来看|听听|告诉|揭晓|来了|解读)",
    r"^.{0,12}[？?].{15,}$|[？?].{6,}(?:因为|是|可以|在|称|表示|说|已|将|让|：)",
    r"^.{12,}[。！!，,].{0,22}[？?]$",
    r"^(?:[^？?]{1,16})[？?]$|^.{0,8}(?:这[样么]|这[个一]|一句话|一个动作|一个举动)",
    r"究竟|到底|竟[然是有]|你猜|猜猜|万万|没想到|意想不到|谁也没|没料到|怎么回事|咋回事|想不到",
    r"(?:问题|关心|关切|疑问|追问|答案|请问|涨知识|解答|科普|解密|一文|干货|划重点|看点|小知识|小技巧|注意事项|小妙招)",
    r"“[^”]{4,}”|「[^」]{4,}」|‘[^’]{4,}’",
    r"[0-9]+(?:岁|个|人|名|米|天|万|分|秒|年|亿|次|小时|公里|元)",
]
PAT = [re.compile(t) for t in CLUES]
HOOK = re.compile("|".join(CLUES[i] for i in (0,1,2,5,7,11,12,22)))


def structure(t):
    s = re.sub(r"(?:\s*#[^#\s]+)+\s*$", "", t).strip() or t
    matches = list(HOOK.finditer(s))
    q = re.search("[？?]", s)
    before = s[:q.start()] if q else s
    after = s[q.end():] if q else ""
    prefix = s[:matches[0].start()] if matches else ""
    suffix = s[matches[-1].end():] if matches else ""
    parts = [s, before, after, prefix, suffix]
    return ([float(bool(p.search(s))) for p in PAT]
            + [min(len(v), 120)/45 for v in parts]
            + [min(len(re.findall("[，。！!？?,；]",v)), 6)/3 for v in parts]
            + [min(s.count("？")+s.count("?"), 3), min(len(matches),4)/2,
               bool(PAT[15].search(prefix)), bool(PAT[9].search(after)), bool(PAT[15].search(after))])


def features(text):
    from seven_validate import cues
    return np.column_stack((cues(text, "gap"), np.array([structure(t) for t in text], dtype=np.float32)))


def model(text, vec, feat, tr, rows, seed):
    ids = tr.row.to_numpy()
    tok = TfidfVectorizer(analyzer="char", ngram_range=(1,3), min_df=2, sublinear_tf=True, dtype=np.float32)
    tok.fit(text[ids])

    def build(ix):
        return hstack([csr_matrix(vec[ix]*2.7), tok.transform(text[ix]), csr_matrix(feat[ix]*.65)], format="csr")

    mat = build(ids)
    models = []
    for target in TASKS:
        keep = tr[target].notna().to_numpy()
        y = tr[target].to_numpy()[keep].astype(int)
        lin = LogisticRegression(C=2, max_iter=600).fit(mat[keep], y)
        tree = HistGradientBoostingClassifier(learning_rate=.07, max_iter=85, max_leaf_nodes=9,
                                               min_samples_leaf=12, l2_regularization=2,
                                               early_stopping=False, random_state=seed)
        tree.fit(feat[ids[keep]], y)
        models.append((lin, tree))
    scores = []
    for start in range(0, len(rows), 2500):
        ix = rows[start:start+2500]
        m = build(ix)
        scores.append(np.column_stack([.6*lin.decision_function(m) + .4*tree.decision_function(feat[ix])
                                       for lin, tree in models]))
    return np.vstack(scores)


def choose(y, p, balanced=False):
    cuts = np.arange(1,100)/100
    flag = p[:,None] >= cuts
    tp = flag[y == 1].sum(axis=0)
    tn = (~flag[y == 0]).sum(axis=0)
    f = 2*tp / ((y == 1).sum() + flag.sum(axis=0))
    if balanced:
        f = .5*f + tn / ((y == 0).sum() + (~flag).sum(axis=0))
    best = np.flatnonzero(f == f.max())
    return cuts[best[np.argmin(abs(cuts[best]-.5))]]


def calibrate(dev, held, k):
    params = []
    prob = []
    for i, task in enumerate(TASKS):
        s = dev.dropna(subset=[task])
        y = s[task].to_numpy().astype(int)
        v = s[["raw_"+task]].to_numpy()
        fit = LogisticRegression(C=2, max_iter=500).fit(v, y)
        a, b = fit.coef_[0,0], fit.intercept_[0]
        cut = choose(y, expit(a*v[:,0]+b), task=="core")
        params.append(dict(fold=k, target=task, n=len(s), positives=y.sum(), slope=a, intercept=b, cut=cut))
        prob.append(expit(a*held[:,i]+b))
    return np.column_stack(prob), params


def classify(prob, cuts):
    for v in (prob, np.array(cuts)):
        if not (np.isfinite(v).all() and (v>=0).all() and (v<=1).all()):
            raise ValueError("Invalid scores or thresholds")
    q, r, old = prob.T
    pp = np.column_stack((1-q, q*(1-r), q*r))
    if not np.isfinite(pp).all() or not np.allclose(pp.sum(axis=1), 1):
        raise ValueError("Invalid scores")
    anygap = (q >= cuts[0]).astype(int)
    grade = anygap * (1+(r >= cuts[1]).astype(int))
    return pd.DataFrame(dict(gap3=grade, gap_any=anygap, p0=pp[:,0], p1=pp[:,1], p2=pp[:,2],
                             score3=q*(1+r), gap3_mode=pp.argmax(axis=1),
                             pair_old=(old >= cuts[2]).astype(int), pair_score=old))


def run_folds(d,z):
    text = d.caption.to_numpy()
    meta = json.loads((PREV/"panel.json").read_text())
    if digest(PREV/"vectors.npz") != meta["vectors.npz"]:
        raise ValueError("Vectors changed")
    with np.load(PREV/"vectors.npz") as arr:
        if not np.array_equal(arr["ids"], d.video_id) or arr["source"].item() != meta["db"]:
            raise ValueError("Embedding order mismatch")
        vec = arr["v"]
    x = features(text)
    if not np.isfinite(vec).all() or not np.isfinite(x).all():
        raise ValueError("Nonfinite features")
    past = z.loc[z.role!="test2026"].copy()
    pred, params = [], []
    with threadpool_limits(limits=2):
        for k in range(5):
            tr = past[past.fold!=k]
            devlist = []
            for h in range(5):
                if h == k:
                    continue
                # Inner-fold predictions set the cut for k. No boosting sample enters calibration.
                dev = tr[(tr.fold==h) & tr.role.isin(ROLES)].copy()
                raw = model(text, vec, x, tr[tr.fold!=h], dev.row.to_numpy(), SEED+k*5+h)
                dev[["raw_"+c for c in TASKS]] = raw
                devlist.append(dev)
            dev = pd.concat(devlist)
            rows = np.flatnonzero(d.fold==k)
            raw = model(text, vec, x, tr, rows, SEED+k)
            p, pars = calibrate(dev, raw, k)
            part = classify(p, [s["cut"] for s in pars])
            part.index = rows
            pred.append(part)
            params.extend(pars)
            print("fold",k, "training",tr[list(TASKS)].count().to_dict(), "predicted",len(rows),
                  "cuts",[s["cut"] for s in pars],flush=True)
    result = pd.concat(pred).sort_index()
    if not result.index.equals(d.index):
        raise ValueError("Incomplete fold coverage")
    save(pd.DataFrame(params), "三级校准")
    for c in ("ref3", "refany", "refold"):
        result[c] = z.set_index("row")[c].reindex(result.index)
    out = pd.concat([d,result],axis=1)
    out.loc[out.escaped==1, "caption"] = "'" + out.loc[out.escaped==1, "caption"]
    save(out.drop(columns=["caption","escaped","url"]), "模型数据")
    save(out, "三级全量编码")
    print("old x new\n",pd.crosstab(out.gap,out.gap3),flush=True)
    return out


def fit():
    d,z = load_panel()
    return run_folds(d,z)


def annual_check(z):
    sample = z[z.role!="extra"].dropna(subset=["ref3"]).copy()
    sample["year"] = sample.month.str[:4]
    sample["ref1"] = (sample.ref3==1).astype(float)
    sample["ref2"] = (sample.ref3==2).astype(float)
    sample["pred1"] = (sample.gap3==1).astype(float)
    sample["pred2"] = (sample.gap3==2).astype(float)
    sample["miss"] = ((sample.ref3>0)&(sample.gap3==0)).astype(int)
    sample["false_alarm"] = ((sample.ref3==0)&(sample.gap3>0)).astype(int)
    return (sample.groupby("year").agg(n=("ref3","size"),n1=("ref1","sum"),n2=("ref2","sum"),
            ref_partial=("ref1","mean"),pred_partial=("pred1","mean"),
            ref_core=("ref2","mean"),pred_core=("pred2","mean"),
            miss=("miss","sum"),false_alarm=("false_alarm","sum")).reset_index())


def evaluate(out, z):
    z = z.rename(columns={"emotion":"ref_emotion","valence":"ref_valence"}).copy()
    for c in ["account","month","caption","gap","gap3","gap_any","pair_old","score3","gap3_mode",
              "p0","p1","p2","pair_score","like_display","emotion","valence","url"]:
        z[c] = out.loc[z.row, c].values
    save(z, "三级双判核查")
    save(z[z.gradeA!=z.gradeB], "分歧明细")
    save(annual_check(z), "常规盲样逐年核查")
    res, matrix, classes, agreement, cross = [], [], [], [], []

    def check(scope, s, target, pred, levels):
        a = s.dropna(subset=[target,pred])
        y = a[target].to_numpy().astype(int)
        p = a[pred].to_numpy().astype(int)
        labels = list(range(levels))
        scores = precision_recall_fscore_support(y,p,labels=labels,zero_division=0)
        info = dict(sample=scope,reference=target,prediction=pred,n=len(y))
        table = confusion_matrix(y,p,labels=labels)
        for i in labels:
            for j in labels:
                matrix.append(dict(**info,actual=i,predicted=j,count=table[i,j]))
            classes.append(dict(**info,grade=i,actual=table[i].sum(),predicted=table[:,i].sum(),
                                correct=table[i,i],precision=scores[0][i],recall=scores[1][i],f1=scores[2][i]))
        pos = {} if levels==3 else dict(precision=scores[0][1],recall=scores[1][1],f1=scores[2][1],
                                       pass_binary=min(scores[0][1],scores[1][1])>=.6 and scores[2][1]>=.7)
        res.append(dict(**info,accuracy=np.mean(y==p),macro_f1=np.mean(scores[2]),**pos,
                        kappa=cohen_kappa_score(y,p),linear_kappa=cohen_kappa_score(y,p,weights="linear"),
                        quadratic_kappa=cohen_kappa_score(y,p,weights="quadratic"),mae=np.abs(y-p).mean()))

    for scope,s in [("历史常规",z[z.role.isin(ROLES)]),("2026留出",z[z.role=="test2026"]),
                    ("富集",z[z.role=="extra"]),("合计",z)]:
        a = s.dropna(subset=["gradeA","gradeB"])
        agreement.append(dict(sample=scope,n=len(a),exact=a.ref3.count(),binary_match=a.refany.count(),
                              kappa=cohen_kappa_score(a.gradeA,a.gradeB),
                              linear_kappa=cohen_kappa_score(a.gradeA,a.gradeB,weights="linear"),
                              n0=sum(a.ref3==0),n1=sum(a.ref3==1),n2=sum(a.ref3==2)))
        paired = s.dropna(subset=["refold","ref3"])
        for i in (0,1):
            for j in (0,1,2):
                cross.append(dict(sample=scope,refold=i,ref3=j,count=sum((paired.refold==i)&(paired.ref3==j))))
        if scope in ("合计","富集"):
            continue
        for pred in ("gap3","gap3_mode"):
            check(scope, s,"ref3",pred,3)
        for pred in ("gap","pair_old","gap_any"):
            for target in ("refany","refold"):
                check(scope,s,target,pred,2)
                check(scope+"同样本",paired,target,pred,2)
        check(scope+"同样本",paired,"ref3","gap3",3)
    full = out.groupby(["gap","gap3"]).agg(n=("gap","size"),likes=("like_display","count")).reset_index()
    for name, data in [("三级模型评估",res),("分级表现",classes),("混淆矩阵",matrix),("两轮一致性",agreement),
                       ("双判新旧交叉",cross),("全量新旧交叉",full)]:
        save(pd.DataFrame(data),name)
    print(pd.DataFrame(classes).query("sample=='2026留出' and (grade>0 or reference=='ref3')").to_string(index=False))
    print(pd.DataFrame(res).query("sample=='2026留出同样本'").to_string(index=False))
    print(pd.DataFrame(agreement).to_string(index=False))
    print("total",out[["gap","pair_old","gap_any","gap3","score3"]].mean())


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", action="store_true",help="Retrain before evaluation")
    args = parser.parse_args()
    if args.fit:
        fit()
    d,z = load_panel()
    out = pd.read_csv(OUT/"三级全量编码.csv",dtype={"video_id":str},low_memory=False)
    if (not out.video_id.equals(d.video_id) or not out.gap.equals(d.gap)
            or not out.loc[z.row,"ref3"].reset_index(drop=True).equals(z.ref3)):
        raise ValueError("Prediction and reference join invalid")
    evaluate(out,z)
