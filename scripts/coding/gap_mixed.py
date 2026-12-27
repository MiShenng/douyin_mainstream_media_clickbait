"""Lock the mixed evaluation before coding. A controls access to full inference."""
import argparse
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import gap_no_mark as m
from gap_no_mark import s,i,b,e,g,read_lines,escape_text

ROOT = m.OUT.parent/"七家混合验证与全量_201901-202611"
OUT = ROOT
SEED = 765329
PER = 60
N = 56*PER
PANEL = m.PANEL
KEYS = m.KEYS
TOTAL = 186284
GUIDE = e.GUIDE


def digest(names):
    return {str(k):g.digest(OUT/k) for k in names}


def seal(name,files,**meta):
    with (OUT/(name+".json")).open("x",encoding="utf8") as f:
        json.dump(dict(files=digest(files),**meta),f,ensure_ascii=False,indent=2)
    print("locked",name,flush=True)


def verify(name):
    obj = json.loads((OUT/(name+".json")).read_text())
    if obj["files"] != digest(obj["files"]):
        raise ValueError("File changed since "+name)
    return obj


def save(f,name):
    f.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig",float_format="%.17g")


def read(name):
    return pd.read_csv(OUT/(name+".csv"),dtype={"video_id":str},float_precision="round_trip",
                       keep_default_na=False)


def textfile(name,text):
    p = OUT/(name+".tsv")
    with p.open("x",encoding="utf8") as f:
        for k,t in enumerate(text,1):
            if "\n" in t or "\r" in t:
                raise ValueError("Noncanonical text")
            f.write(f"{k}\t{t}\n")
    if list(text)!=read_lines(p,len(text)):
        raise ValueError("Changed captions")


def source():
    if g.digest(PANEL)!=verify("抽样")["panel"]:
        raise ValueError("Changed source")
    d = pd.read_csv(PANEL,usecols=KEYS[1:]+["caption","escaped"],dtype={"video_id":str},
                    keep_default_na=False)
    d["row"] = d.index
    mask = d.escaped.eq(1)
    d.loc[mask,"caption"] = d.loc[mask,"caption"].str[1:]
    if len(d)!=TOTAL or not d.video_id.is_unique or d.caption.str.strip().eq("").any():
        raise ValueError("Invalid source")
    return d


def validate(new,prior):
    cells = new.groupby(["account",new.month.str[:4]]).size()
    if (len(new)!=N or len(cells)!=56 or not cells.eq(PER).all() or new.account.nunique()!=7
            or set(new.month.str[:4])!=set(map(str,range(2019,2027)))):
        raise ValueError("Invalid strata")
    for k in ["row","video_id","keys","loose"]:
        if not new[k].is_unique or set(prior[k])&set(new[k]):
            raise ValueError("Overlap: "+k)


def prepare():
    if OUT.exists() and any(OUT.iterdir()):
        raise ValueError("No resampling")
    m.verify("双判")
    m.verify("预测冻结")
    m.verify("机器冻结")
    m.verify("选择")
    e.verify("双判")
    e.verify("冻结")
    d,h = s.history()
    hist,_ = e.extended()
    prior,_ = m.selection()
    draft = pd.read_csv(m.OUT/"初始抽样记录"/"抽样索引.csv",dtype={"video_id":str})
    for p in (hist,prior,draft):
        if not np.array_equal(d.loc[p.row,"video_id"],p.video_id):
            raise ValueError("Previous IDs changed")
    seen = np.unique(np.r_[h.row,hist.row,prior.row,draft.row])
    df = d[["video_id","account","month","caption","keys"]].copy()
    df["row"] = df.index
    df["loose"] = df.caption.map(i.loose_key)
    old = df.loc[seen]
    pool = df[~df["keys"].isin(old["keys"]) & df["keys"].ne("") &
              ~df.loose.isin(old.loose) & df.loose.ne("")]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(b.r.CHECKPOINT,local_files_only=True)

    def tokens(rows):
        return list(map(tuple,tok([i.words(t) for t in df.loc[rows,"caption"]],
                               max_length=160,truncation=True)["input_ids"]))

    oldtokens = set(tokens(seen))
    blocked = set(oldtokens)
    ks,ls = set(),set()
    ids = []
    rng = np.random.default_rng(SEED)
    for pair,cell in sorted(pool.groupby(["account",pool.month.str[:4]]),key=lambda x:len(x[1])):
        remaining = PER
        perm = rng.permutation(cell.index)
        for start in range(0,len(perm),100):
            group = perm[start:start+100]
            for row,tokid in zip(group,tokens(group)):
                key,loose = df.at[row,"keys"],df.at[row,"loose"]
                if key in ks or loose in ls or tokid in blocked:
                    continue
                ks.add(key)
                ls.add(loose)
                blocked.add(tokid)
                ids.append(row)
                remaining -= 1
                if not remaining:
                    break
            if not remaining:
                break
        if remaining:
            raise ValueError(f"Not enough new rows in {pair}: {remaining}")
    rng.shuffle(ids)
    new = df.loc[ids].copy()
    validate(new,old)
    tt = set(tokens(ids))
    if len(tt)!=N or tt&oldtokens:
        raise ValueError("Duplicate model inputs")
    new["mark"] = new.caption.str.contains(i.MARK)
    OUT.mkdir(exist_ok=True)
    shutil.copyfile(m.OUT/GUIDE,OUT/GUIDE)
    save(new[KEYS+["mark"]],"样本")
    save(old[KEYS],"排除历史")
    seal("抽样",["样本.csv","排除历史.csv",GUIDE],prior=len(seen),panel=g.digest(PANEL),seed=SEED,
         primary="A",repeat="B",rule="positive F1 > .70 and precision >= .60 and recall >= .60 on all A",
         cap="floor(n_unmarked/8)",n=N,per=PER)
    if not np.array_equal(source().loc[ids,"caption"],new.caption):
        raise ValueError("Wrong captions")
    print("Excluded history",len(seen),"pool min",pool.groupby(["account",pool.month.str[:4]]).size().min(),
          "new",N,"marked",int(new.mark.sum()),"reviews",int((~new.mark).sum()//8),flush=True)


def models():
    if (OUT/"还原.json").exists():
        raise ValueError("Already fitted")
    verify("抽样")
    spec = m.verify("选择")
    if (spec["model"],spec["rule"],spec["cut"])!=("前后文分步","联合",.22):
        raise ValueError("Unexpected unmarked rule")
    m.verify("基准")
    m.verify("专项")
    m.verify("语义")
    e.verify("再训练")
    e.verify("再结构")
    ref = e.verify("冻结")
    if (ref["model"],ref["rule"],ref["cut"],ref["other"])!=("语境补样偏句式","分别",.3,.45):
        raise ValueError("Unexpected question rule")
    weights = ["旧期待3.pt","旧期待4.pt","旧作答3.pt","旧作答4.pt","语义3.pt","语义4.pt"]
    artifacts = []
    for group,build,seed in [("old",e.extended,e.SEED),("extra",m.training,m.SEED)]:
        tab,raw = build()
        rows = np.flatnonzero(tab.role.eq("fit"))
        words = np.array([i.words(t) for t in raw[rows]],dtype=object)
        X = m.design(raw[rows])
        if group=="extra":
            X = np.c_[X,np.stack([m.relation(t) for t in raw[rows]])]
        for task in (["expect","answer"] if group=="old" else ["expect","answer","y"]):
            fit = np.arange(len(rows)) if task!="answer" else np.flatnonzero(tab.expect.to_numpy()[rows]==1)
            y = tab[task].to_numpy()[rows[fit]].astype(int)
            if (not np.isin(y,[0,1]).all() or (task!="y" and not np.array_equal(rows[fit],e.indices(tab,task)))):
                raise ValueError("Incorrect fit rows")
            file = f"{group}_{task}.joblib"
            m.structural(X,words,fit,fit[:2],y,seed=seed,save_to=OUT/file)
            artifacts.append(file)
            print(group,task,len(fit),flush=True)
    seal("还原",artifacts+["抽样.json"]+[m.OUT/k for k in weights],
         marked="expect >= .30 and answer < .45",unmarked="expect * (1-answer) >= .22")


def tree_scores(group,task,X,words):
    import joblib
    from scipy.sparse import hstack,csr_matrix
    from threadpoolctl import threadpool_limits
    vec,tree,lr = joblib.load(OUT/f"{group}_{task}.joblib")
    z = hstack([csr_matrix(.32*X),vec.transform(words)*2],format="csr")
    with threadpool_limits(limits=2):
        return .55*tree.decision_function(X)+.45*lr.decision_function(z)


def form_scores(raw):
    words = [i.words(t) for t in raw]
    X = m.design(raw)
    parts = [tree_scores("old",k,X,words) for k in ["expect","answer"]]
    X = np.c_[X,np.stack([m.relation(t) for t in raw])]
    parts += [tree_scores("extra",k,X,words) for k in ["expect","answer","y"]]
    return np.column_stack(parts+[np.array([e.context_evidence(t) for t in raw]),
                                   np.array([m.evidence(t) for t in raw])])


def text_scores(words):
    logits = []
    for name in ["旧期待","旧作答","语义"]:
        values = [e.prior_semantic(words,m.OUT/(name+str(epoch)+".pt")) for epoch in [3,4]]
        logits.append(np.mean(values,axis=0))
        print(name,len(words),flush=True)
    return np.column_stack(logits)


def apply_rules(base,form,neural):
    from scipy.special import expit,logit
    if (form.shape!=(len(base),9) or neural.shape!=(len(base),3)
            or not np.isfinite(form).all() or not np.isfinite(neural).all()):
        raise ValueError("Invalid model scores")
    old = e.contextual(tuple(expit(.75*form[:,k]+.25*neural[:,k]) for k in [0,1]),form[:,5:7])
    specialized = e.contextual((expit(form[:,2]),expit(form[:,3])),form[:,5:7])
    mix = tuple(expit(.5*logit(np.clip(x,1e-7,1-1e-7))+.5*logit(np.clip(y,1e-7,1-1e-7)))
                for x,y in zip(old,specialized))
    new = e.contextual(mix,form[:,7:9])
    zero = np.zeros(len(base))
    methods = {"原分步":old,"专项语境":specialized,"语义直接":(expit(neural[:,2]),zero),
               "句式直接":(expit(form[:,4]),zero),"前后文分步":new}
    marked = base.mark.to_numpy()
    pred_old = e.predict(*old,"分别",.30,.45)
    pred_new = e.predict(*new,"联合",.22,0)
    out = base.copy()
    out["期待分"],out["已答分"] = [np.where(marked,x,y) for x,y in zip(old,new)]
    out["原分步"] = pred_old.astype(int)
    out["机器"] = np.where(marked,pred_old,pred_new).astype(int)
    out["复核排序分"] = np.where(marked,0,m.risk(methods,pred_new))
    return out


def review_ids(f,seed):
    ix = np.flatnonzero(~f.mark.to_numpy())
    if len(ix)<8:
        return np.array([],dtype=int)
    choice = m.rank_for_review(f["复核排序分"].to_numpy()[ix],f["机器"].to_numpy()[ix],len(ix)//8)
    ids = np.random.default_rng(seed).permutation(ix[choice])
    if len(set(ids))!=len(ix)//8 or f.mark.to_numpy()[ids].any():
        raise ValueError("Invalid routing")
    return ids


def check_replay(out,prior,question):
    if not np.array_equal(out.video_id,prior.video_id):
        raise ValueError("Reordered benchmark")
    cols = [("期待分","期待分"),("已答分","已答分")] if question else [
        ("期待分","第一分"),("已答分","第二分"),("复核排序分","复核排序分")]
    errors = [np.abs(out[k].to_numpy()-prior[p].to_numpy()).max() for k,p in cols]
    if (not np.isfinite(errors).all() or max(errors)>.001 or
            not np.array_equal(out["机器"],prior["新模型" if question else "机器"])):
        raise ValueError(f"Unreproduced predictions {question}, deviation {errors}")
    if not question and set(review_ids(out,SEED))!=set(np.flatnonzero(prior["复核编号"].gt(0))):
        raise ValueError("Different historical shortlist")
    return float(max(errors))


def predict():
    verify("还原")
    if any((OUT/k).exists() for k in ["机器.json","复核.tsv","复核.txt","A.tsv","B.tsv"]):
        raise ValueError("No predictions after shortlisting")
    d = source()
    m.verify("预测冻结")
    e.verify("冻结")
    a = pd.read_csv(e.OUT/"新旧预测.csv",dtype={"video_id":str}).query("mark").reset_index(drop=True)
    z = pd.read_csv(m.OUT/"全部预测.csv",dtype={"video_id":str})
    test = read("样本")
    stack = pd.concat([a[KEYS],z[KEYS],test[KEYS]],ignore_index=True)
    if not stack[KEYS].equals(d.loc[stack.row,KEYS].reset_index(drop=True)) or not stack.row.is_unique:
        raise ValueError("Control mismatch")
    raw = d.loc[stack.row,"caption"].to_numpy()
    stack["mark"] = pd.Series(raw).str.contains(i.MARK)
    form = form_scores(raw)
    print("Structural scores ready",len(stack),flush=True)
    neural = text_scores([i.words(t) for t in raw])
    out = apply_rules(stack,form,neural)
    err1 = check_replay(out.iloc[:len(a)],a,True)
    err2 = check_replay(out.iloc[len(a):-N],z,False)
    f = out.tail(N).reset_index(drop=True)
    if not f[test.columns].equals(test):
        raise ValueError("Incorrect test order")
    ids = review_ids(f,SEED+11)
    save(f,"盲样机器")
    textfile("复核",raw[-N:][ids])
    seal("机器",["还原.json","盲样机器.csv","复核.tsv",GUIDE],review=len(ids),
         matched=[len(a),len(z)],max_errors=[err1,err2])
    print("replay",len(a),len(z),err1,err2,"review",len(ids))


def order(who):
    return np.random.default_rng(SEED+{"A":87,"B":319}[who]).permutation(N)


def completed():
    spec = verify("机器")
    verify("还原")
    f = read("盲样机器")
    if not f[KEYS+["mark"]].equals(read("样本")):
        raise ValueError("Different sample")
    raw = source().loc[f.row,"caption"].to_numpy()
    ids = review_ids(f,SEED+11)
    if spec["review"]!=len(ids) or read_lines(OUT/"复核.tsv",len(ids))!=list(raw[ids]):
        raise ValueError("Mismatched review material")
    codes = e.parse(OUT/"复核.txt",len(ids))
    return m.combine(f,ids,codes).rename(columns={"机器加复核":"混合"}),raw


def freeze():
    if any((OUT/k).exists() for k in ["冻结.json","A.tsv","B.tsv","A.txt","B.txt"]):
        raise ValueError("No second freeze")
    sig = digest(["复核.txt"])
    f,raw = completed()
    save(f,"冻结预测")
    if digest(["复核.txt"])!=sig:
        raise ValueError("Changed review")
    for who in "AB":
        textfile(who,raw[order(who)])
    seal("冻结",["机器.json","复核.txt","冻结预测.csv",GUIDE,"A.tsv","B.tsv"],main="A",method="混合")


def passes(tp,fp,fn):
    return (2*tp*10>7*(2*tp+fp+fn) and 5*tp>=3*(tp+fp) and 5*tp>=3*(tp+fn))


def score(d,p):
    if not d.y.isin([0,1]).all() or not np.isin(p,[0,1]).all() or len(p)!=len(d):
        raise ValueError("Incomplete scores")
    r = i.metric(d,p)
    r["passed"] = bool(passes(r["tp"],r["fp"],r["fn"]))
    return r


def audit():
    from sklearn.metrics import cohen_kappa_score
    lock = verify("冻结")
    if lock["main"]!="A" or lock["method"]!="混合":
        raise ValueError("Unexpected rule")
    files = ["冻结.json","A.txt","B.txt"]
    sig = digest(files)
    out,raw = completed()
    pd.testing.assert_frame_equal(out,read("冻结预测"),check_dtype=False,check_exact=True)
    if (OUT/"双判.json").exists():
        verify("双判")
    scores,ci,labels,rel = [],[],{},[]
    for who in "AB":
        ids = order(who)
        if list(raw[ids])!=read_lines(OUT/(who+".tsv"),N):
            raise ValueError("Mismatched text")
        codes = e.parse(OUT/(who+".txt"),N)[np.argsort(ids)]
        d = labels[who] = e.targets(codes)
        out[who+"编号"] = np.argsort(ids)+1
        out[who] = codes
        out[who+"缺口"] = d.y
        for part,mask in s.subsets(out.mark.to_numpy()):
            for k in ["原分步","机器","混合"]:
                scores.append(dict(reader=who,part=part,method=k,**score(d[mask],out.loc[mask,k])))
        samples = out.rename(columns={"原分步":"旧模型","混合":"机器加复核"})
        ci.append(m.paired(samples,who))
    if sig!=digest(files):
        raise ValueError("Changed inputs")
    if not (OUT/"双判.json").exists():
        seal("双判",files)
    out["文案"] = escape_text(pd.Series(raw))
    for part,mask in s.subsets(out.mark.to_numpy()):
        a,z = [labels[k].loc[mask,"y"] for k in "AB"]
        rel.append(dict(part=part,n=len(a),both=int((a*z).sum()),only_a=int((a>z).sum()),only_b=int((a<z).sum()),
                        agree=(a==z).mean(),kappa=cohen_kappa_score(a,z)))
    result = pd.DataFrame(scores)
    iv = pd.concat(ci,ignore_index=True)
    iv.method = iv.method.str.replace("旧模型","原分步").str.replace("机器加复核","混合")
    for name,table in [("混合盲测",result),("整体配对区间",iv),("信度",pd.DataFrame(rel))]:
        save(table,name)
        print(table.to_string(index=False))
    save(out,"混合盲测逐条")
    save(out[out["A缺口"]!=out["混合"]],"盲测错例")
    row = result.query("reader=='A' and method=='混合' and part=='全部'").iloc[0]
    if not (OUT/"准入.json").exists():
        seal("准入",["双判.json","混合盲测.csv","混合盲测逐条.csv","整体配对区间.csv","信度.csv"],
             passed=bool(row.passed),n=int(row.n))
    verify("准入")
    print("A passed",bool(row.passed))


def require_pass():
    verify("抽样")
    verify("机器")
    verify("还原")
    verify("冻结")
    verify("双判")
    spec = verify("准入")
    f = read("混合盲测逐条")
    truth = e.targets(e.parse(OUT/"A.txt",N)[np.argsort(order("A"))])
    frozen = read("冻结预测")
    if (spec["passed"] is not True or spec["n"]!=N or len(f)!=N or not f["混合"].equals(frozen["混合"])
            or not f.video_id.equals(frozen.video_id) or not f["A"].equals(truth.code)
            or not score(truth,f["混合"])["passed"]):
        raise ValueError("Full inference requires a passing primary test")


def run_form(task):
    name,ids,raw = task
    path = OUT/"分批"/name
    log = "分批/"+name+".校验"
    if not (OUT/(log+".json")).exists():
        vals = form_scores(raw)
        np.savez(path.with_suffix(".part.npz"),rows=ids,features=vals)
        path.with_suffix(".part.npz").replace(path)
        seal(log,["分批/"+name,"批次来源.json"])
    verify(log)
    return name


def run_neural(words):
    # Length sorting only reduces padding. Restore original indices before rank selection.
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(b.r.CHECKPOINT,local_files_only=True)
    sizes = []
    for lo in range(0,len(words),4000):
        sizes.extend(map(len,tokenizer(words[lo:lo+4000],max_length=160,truncation=True)["input_ids"]))
    ids = np.argsort(sizes,kind="stable")
    items = [words[k] for k in ids]
    parts = []
    for stem in ["旧期待","旧作答","语义"]:
        logits = []
        for k in (3,4):
            name = stem+str(k)
            path = OUT/"分批"/(name+".npz")
            log = "分批/"+name+".校验"
            if not (OUT/(log+".json")).exists():
                v = e.prior_semantic(items,m.OUT/(name+".pt"))
                np.savez(path.with_suffix(".part.npz"),order=ids,scores=v)
                path.with_suffix(".part.npz").replace(path)
                seal(log,["分批/"+path.name,"批次来源.json"])
            verify(log)
            with np.load(path) as z:
                if not np.array_equal(z["order"],ids):
                    raise ValueError("Semantic cache order changed")
                scores = np.empty(len(ids))
                scores[ids] = z["scores"]
            if len(scores)!=len(ids) or not np.isfinite(scores).all():
                raise ValueError("Invalid semantic cache")
            logits.append(scores)
            print("scored",name,flush=True)
        parts.append(np.mean(logits,axis=0))
    return np.column_stack(parts)


def batches(ids):
    return [(f"全量复核{k:02d}",ix) for k,ix in enumerate(np.array_split(ids,9),1)]


def full():
    import fcntl
    require_pass()
    with (OUT/"全量运行.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        full_locked()


def full_locked():
    import os
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    require_pass()
    if (OUT/"全量名册.json").exists() or any(OUT.glob("全量复核*.txt")):
        raise ValueError("Full predictions already fixed")
    data = source()
    raw = data.caption.to_numpy()
    base = data[KEYS].copy()
    base["mark"] = data.caption.str.contains(i.MARK)
    if base.mark.sum()!=14074:
        raise ValueError("Different scope")
    path = OUT/"分批"
    path.mkdir(exist_ok=True)
    if not (OUT/"批次来源.json").exists():
        if list(path.glob("*.npz")) or list(path.glob("*.npy")):
            raise ValueError("Unidentified batch cache")
        seal("批次来源",["抽样.json","还原.json","准入.json"],n=len(raw))
    verify("批次来源")
    os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",VECLIB_MAXIMUM_THREADS="1",
                      TOKENIZERS_PARALLELISM="false")
    work = [(f"part_{lo:06d}.npz",np.arange(lo,min(lo+4500,len(raw))),raw[lo:lo+4500])
            for lo in range(0,len(raw),4500)]
    with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(run_form,w) for w in work]
        neural = run_neural([i.words(t) for t in raw])
        for j in jobs:
            j.result()
    out = []
    for name,ids,_ in work:
        with np.load(path/name) as z:
            if not np.array_equal(ids,z["rows"]):
                raise ValueError("Wrong batch order")
            out.append(apply_rules(base.iloc[ids],z["features"],neural[ids]))
    f = pd.concat(out,ignore_index=True)
    if not f[KEYS].equals(base[KEYS]):
        raise ValueError("Wrong full order")
    blind = read("盲样机器")
    match = f.loc[blind.row].reset_index(drop=True)
    if not match[KEYS+["mark","机器","原分步"]].equals(blind[KEYS+["mark","机器","原分步"]]):
        raise ValueError("Different decisions on mixed sample")
    err = max(abs(match[k]-blind[k]).max() for k in ["期待分","已答分","复核排序分"])
    if err>.001:
        raise ValueError("Different mixed scores")
    ids = review_ids(f,SEED+19)
    save(f,"全量机器")
    files = ["批次来源.json","全量机器.csv",GUIDE]
    for name,index in batches(ids):
        tsv = OUT/(name+".tsv")
        if not tsv.exists():
            textfile(name,raw[index])
        if read_lines(tsv,len(index))!=list(raw[index]):
            raise ValueError("Changed review material")
        files.append(tsv.name)
        print(name,len(index))
    seal("全量名册",files,n=len(f),review=len(ids),max_difference=float(err))


def export():
    require_pass()
    verify("批次来源")
    spec = verify("全量名册")
    d = source()
    if (OUT/"全量完成.json").exists():
        raise ValueError("Full panel already written")
    f = read("全量机器")
    if not f[KEYS].equals(d[KEYS]):
        raise ValueError("Different order")
    ids = review_ids(f,SEED+19)
    if len(ids)!=spec["review"] or len(ids)!=21526:
        raise ValueError("Wrong review count")
    batch = batches(ids)
    keys = [k+".txt" for k,_ in batch]
    sig = digest(keys)
    codes = []
    for name,index in batch:
        if read_lines(OUT/(name+".tsv"),len(index))!=d.caption.iloc[index].tolist():
            raise ValueError("Wrong review IDs")
        codes.extend(e.parse(OUT/(name+".txt"),len(index)))
    x = m.combine(f,ids,codes)
    if ((x.mark & x["复核编号"].gt(0)).any() or not x["机器加复核"].isin([0,1]).all()
            or not x.loc[x.mark,"机器加复核"].equals(x.loc[x.mark,"原分步"])):
        raise ValueError("Branch changed")
    # Preserve each original cell, including its formatting, for round-trip checking.
    whole = pd.read_csv(PANEL,dtype=str,keep_default_na=False)
    if not whole.video_id.equals(x.video_id):
        raise ValueError("Panel shifted")
    whole["source_row"] = x.row
    whole["question_mark"] = x.mark.astype(int)
    whole["expect_mixed"] = x["期待分"]
    whole["answered_mixed"] = x["已答分"]
    whole["gap_twostage"] = x["原分步"]
    whole["gap_auto"] = x["机器"]
    whole["review_no"] = x["复核编号"]
    whole["review_code"] = x["复核标签"]
    whole["gap_mixed"] = x["机器加复核"]
    whole["joint_mixed"] = whole.has_emotion.astype(int)*whole.gap_mixed
    whole["interaction_mixed"] = whole.emotion.astype(float)*whole.gap_mixed
    whole["in_mixed_audit"] = x.row.isin(read("样本").row).astype(int)
    oldfit,_ = e.extended()
    newfit,_ = m.training()
    fit_ids = np.union1d(oldfit.loc[oldfit.role.eq("fit"),"row"],newfit.loc[newfit.role.eq("fit"),"row"])
    whole["in_model_fit"] = x.row.isin(fit_ids).astype(int)
    if (whole.in_model_fit*whole.in_mixed_audit).sum():
        raise ValueError("Test in training")
    save(whole,"七家混合全量")
    if sig!=digest(keys):
        raise ValueError("Reviews changed")
    seal("全量完成",keys+["全量名册.json","七家混合全量.csv"],n=len(x),reviews=len(ids),
         positives=int(whole.gap_mixed.sum()),changes=int((whole.gap_mixed!=whole.gap_auto).sum()))
    print(pd.crosstab([whole.question_mark,whole.review_no.gt(0)],whole.gap_mixed))


def production_check():
    require_pass()
    verify("全量完成")
    check = read("混合盲测逐条")
    cols = ["source_row","video_id","gap_auto","gap_mixed","question_mark","review_no"]
    df = pd.read_csv(OUT/"七家混合全量.csv",usecols=cols,dtype={"video_id":str})
    actual = df.iloc[check.row].reset_index(drop=True)
    if (not actual.video_id.equals(check.video_id) or not actual.source_row.equals(check.row)
            or not actual.gap_auto.equals(check["机器"]) or not np.array_equal(actual.question_mark,check.mark)):
        raise ValueError("Different predictions")
    same_review = actual.review_no.gt(0)&check["复核编号"].gt(0)
    neither = actual.review_no.eq(0)&check["复核编号"].eq(0)
    if not np.array_equal(actual.gap_mixed[neither],check.loc[neither,"混合"]):
        raise ValueError("Changed automatic labels")
    summaries = []
    for who in "AB":
        ref = e.targets(check[who].to_numpy())
        for label,mask in s.subsets(check.mark.to_numpy()):
            summaries.append(dict(reader=who,part=label,**score(ref[mask],actual.gap_mixed[mask])))
    changed = actual.gap_mixed.ne(check["混合"])
    compare = pd.DataFrame({"sample_review":check["复核编号"].gt(0),"full_review":actual.review_no.gt(0),
                            "changed":changed}).groupby(["sample_review","full_review"]).agg(n=("changed","size"),
                            changes=("changed","sum")).reset_index()
    print("Both reviewed",int(same_review.sum()),"classification changes",int(changed.sum()))
    print(compare.to_string(index=False))
    metrics = pd.DataFrame(summaries)
    print(metrics.to_string(index=False))
    save(compare,"复核范围变动")
    save(metrics,"交付标签回查")


if __name__=="__main__":
    commands = {"prepare":prepare,"models":models,"predict":predict,"freeze":freeze,"audit":audit,
                "full":full,"export":export,"recheck":production_check}
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=commands)
    commands[parser.parse_args().action]()
