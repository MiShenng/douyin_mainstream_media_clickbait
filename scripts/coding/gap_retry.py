"""Second training round. Never use fresh 2026 references to fit or select a model."""
from pathlib import Path
import argparse
import json
import re
import hashlib

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from scipy.special import expit
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support
from sklearn.linear_model import LogisticRegression

import gap3 as g
from seven import digest

OUT = g.OUT.parent/"七家缺口再训练_201901-202611"
BLIND = OUT/"盲判"
CHECKPOINT = g.PREV/"复现材料/初始模型"
SEED = 291227
N_TEST = 16*7*11
N_EXTRA = 1600
TASKS = ["refany","core"]
HINT = re.compile(
    r"为什么|为何|怎么|有何|如何|何以|原因|背后|有多|做对|经历了什么|怎样|秘诀|意义|哪些|细节|过程|区别|反应|何处|如何做到")
TEASE = re.compile(
    r"哪[几个种]|什么|谁|能否|下一秒|[?？]|揭晓|揭秘|答案|反转|没想到|结果|居然|意外|后续|这样|这一|这位|这名|这件|这番|一句|举动|动作|画面|真相|到底|回应|他说|他们说|他却|她却|接下来|几句话|说了|回答|这段|看完|这招|戳|亮了|结局|猜|原因|…")


def write(df, name):
    df.to_csv(OUT/(name+".csv"), index=False, encoding="utf-8-sig", float_format="%.10g")


def choose_rows(d, used, per_cell=16, sizes=(650,650,300)):
    rng = np.random.default_rng(SEED)
    group = d.caption.map(lambda t: g.normalize(g.clean_text(t) or t))
    seen = set(group.loc[used])
    rows = []

    def sample(block, wanted, role):
        for r in rng.permutation(block.index):
            if group[r] not in seen:
                rows.append((r,role))
                seen.add(group[r])
                wanted -= 1
                if wanted == 0:
                    return
        raise ValueError(f"Insufficient unseen captions for {role}: short {wanted}")

    future = d.month.ge("2026-01")
    for _, sub in d[future].groupby(["account","month"],sort=True):
        sample(sub,per_cell,"fresh")
    hist = d[~future]
    sample(hist[hist.caption.str.contains(HINT)],sizes[0],"detail")
    sample(hist[hist.caption.str.contains(TEASE)],sizes[1],"hint")
    sample(hist,sizes[2],"random")
    rng.shuffle(rows)
    ix = pd.DataFrame(rows,columns=["row","source"])
    ix["id"] = np.arange(1,len(ix)+1)
    for key in ("video_id","fold"):
        ix[key] = d.loc[ix.row,key].to_numpy()
    return ix


def make_input(d,z,create=False):
    ix = choose_rows(d,z.row)
    if (len(ix)!=N_TEST+N_EXTRA or ix.source.eq("fresh").sum()!=N_TEST
            or not np.array_equal(ix.source.eq("fresh"),d.loc[ix.row,"month"].ge("2026-01"))):
        raise ValueError("Blind selection invalid")
    raw = "".join(f"{i}\t{d.at[k,'caption']}\n" for i,k in zip(ix.id,ix.row))
    path = BLIND/"blind.tsv"
    if create:
        BLIND.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            path.write_text(raw)
            write(ix,"抽样索引")
    if path.read_text()!=raw or not ix.equals(pd.read_csv(OUT/"抽样索引.csv",dtype={"video_id":str})):
        raise ValueError("Blind order or source changed")
    print(ix.groupby("source").size(),digest(path),flush=True)
    return ix


METHODS = ["feature","neural","blend","feature_neural"]
FOLDS = range(5)


def new_labels(ix):
    records = ix.copy()
    for who in "AB":
        records["grade"+who] = g.parse((BLIND/(who+".txt")).read_text(),len(ix))
    records["ref3"],records["refany"],records["core"] = g.targets(
        records.gradeA.values,records.gradeB.values)
    return records


def historical(ix,z):
    new = new_labels(ix)
    new = new.loc[new.source!="fresh"]
    fields = ["row","video_id","source","fold","gradeA","gradeB","ref3","refany","core"]
    hist = z[z.role!="test2026"].rename(columns={"role":"source"})
    tr = pd.concat((hist[fields],new[fields]),ignore_index=True)
    if not tr.row.is_unique or not tr.video_id.is_unique:
        raise ValueError("Duplicate labels")
    return tr


def split(tr,k):
    # Rotate two historical strata set aside for calibration; training-only supplements
    # are excluded from their prediction fold, but never used in calibration.
    regular = tr.source.isin(g.ROLES)
    hold = tr.fold==k
    calibration = regular & tr.fold.isin([(k+1)%5,(k+2)%5])
    return tr[~hold & ~calibration],tr[calibration],tr[hold & regular]


def arrays(d):
    text = d.caption.to_numpy()
    vpath = g.PREV/"vectors.npz"
    meta = json.loads((g.PREV/"panel.json").read_text())
    if digest(vpath)!=meta["vectors.npz"]:
        raise ValueError("Embeddings changed")
    with np.load(vpath) as vec:
        if not np.array_equal(vec["ids"],d.video_id):
            raise ValueError("Embedding order")
        v = vec["v"]
    cache = OUT/"文案特征.npz"
    stamp = (digest(Path(g.__file__))+digest(Path(g.__file__).with_name("seven_validate.py"))
             +hashlib.sha256("\n".join(text).encode()).hexdigest())
    if cache.exists():
        with np.load(cache) as saved:
            if saved["stamp"].item()==stamp and np.array_equal(saved["ids"],d.video_id):
                matrix = saved["x"]
                if (matrix.shape != (len(text),g.features(text[:1]).shape[1])
                        or not np.isfinite(matrix).all()):
                    raise ValueError("Invalid text features")
                return text,v,matrix
    x = g.features(text)
    if not np.isfinite(x).all():
        raise ValueError("Invalid structure")
    if cache.exists():
        with np.load(cache) as prior:
            if not np.array_equal(prior["x"],x) or not np.array_equal(prior["ids"],d.video_id):
                raise ValueError("Feature mismatch during experiment")
    else:
        np.savez(cache,ids=d.video_id.to_numpy(dtype="U19"),stamp=stamp,x=x)
    return text,v,x


def feature_predict(arr,tr,rows,k):
    tok = g.TfidfVectorizer(analyzer="char",ngram_range=(1,3),min_df=2,sublinear_tf=True,dtype=np.float32)
    text,vec,x = arr
    ids = tr.row.to_numpy()
    tok.fit(text[ids])
    def build(ix):
        return g.hstack([g.csr_matrix(vec[ix]*2.7),tok.transform(text[ix]),g.csr_matrix(x[ix]*.65)],format="csr")
    fitted = []
    mat = build(ids)
    for task in TASKS:
        use = tr[task].notna().values
        target = tr[task].values[use].astype(int)
        lr = LogisticRegression(C=2,max_iter=600).fit(mat[use],target)
        tree = g.HistGradientBoostingClassifier(learning_rate=.07,max_iter=85,max_leaf_nodes=9,
            min_samples_leaf=12,l2_regularization=2,early_stopping=False,random_state=SEED+k)
        tree.fit(x[ids[use]],target)
        fitted.append((lr,tree))
    numbers = []
    for j in range(0,len(rows),2500):
        ix = rows[j:j+2500]
        m = build(ix)
        numbers.append(np.column_stack([.6*lr.decision_function(m)+.4*tree.decision_function(x[ix])
                                        for lr,tree in fitted]))
    return np.vstack(numbers)


def neural(arr,tr,rows,k,train):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from transformers import AutoTokenizer, AutoModel
    text,_,x = arr
    torch.set_num_threads(4)
    torch.manual_seed(SEED+k)
    rng = np.random.default_rng(SEED+k)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(CHECKPOINT,local_files_only=True)
    encoder = AutoModel.from_pretrained(CHECKPOINT,local_files_only=True,use_safetensors=True,
                                         attn_implementation="eager")
    encoder.embeddings.requires_grad_(False)
    encoder.encoder.layer[:2].requires_grad_(False)
    encoder.to(device)
    head = nn.Sequential(nn.Dropout(.15),nn.Linear(2*encoder.config.hidden_size+x.shape[1],128),
                         nn.GELU(),nn.Dropout(.15),nn.Linear(128,3)).to(device)
    weights = OUT/f"微调{k}.pt"
    def apply(ix):
        batch = tok(text[ix].tolist(),padding=True,truncation=True,max_length=176,
                    pad_to_multiple_of=8,return_tensors="pt").to(device)
        h = encoder(**batch).last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1)
        avg = (h*mask).sum(1)/mask.sum(1).clamp(min=1)
        return head(torch.cat((h[:,0],avg,torch.from_numpy(x[ix]).to(device)),1))
    if train:
        params = [p for p in encoder.parameters() if p.requires_grad]
        opt = torch.optim.AdamW([dict(params=params,lr=5e-5),dict(params=head.parameters(),lr=.0016)],
                                 weight_decay=.01,foreach=False)
        y = tr[TASKS].fillna(-1).to_numpy(dtype="float32")
        ids = tr.row.to_numpy()
        lens = np.array([len(s) for s in text[ids]])
        for epoch in range(4):
            encoder.train()
            head.train()
            order = np.argsort(lens+rng.uniform(0,20,len(ids)))
            batches = [order[i:i+48] for i in range(0,len(ids),48)]
            rng.shuffle(batches)
            for b in batches:
                opt.zero_grad(set_to_none=True)
                logits = apply(ids[b])
                target = torch.from_numpy(y[b]).to(device)
                # Shared three-way softmax gives exact marginal P(any) and conditional P(core|any).
                anylogit = torch.logsumexp(logits[:,1:],1)-logits[:,0]
                corelogit = logits[:,2]-logits[:,1]
                score = torch.stack((anylogit,corelogit),dim=1)
                losses = F.binary_cross_entropy_with_logits(score,target.clamp(min=0),reduction="none")
                w0 = (target[:,0]>=0).float()*(1+1.1*(target[:,0]>0).float())
                w1 = (target[:,1]>=0).float()*(1+.35*(target[:,1]==0).float())
                loss = (losses[:,0]*w0+1.7*losses[:,1]*w1).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params+list(head.parameters()),1.)
                opt.step()
            print("fold",k,"epoch",epoch+1,"device",device,"training n",len(tr),flush=True)
        torch.save({"encoder":{n:p.detach().cpu() for n,p in encoder.named_parameters() if p.requires_grad},
                    "head":{n:p.detach().cpu() for n,p in head.named_parameters()}},weights)
    else:
        state = torch.load(weights,map_location="cpu",weights_only=True)
        if set(state["encoder"])!={n for n,p in encoder.named_parameters() if p.requires_grad}:
            raise ValueError("Incompatible layers")
        encoder.load_state_dict(state["encoder"],strict=False)
        head.load_state_dict(state["head"])
    encoder.eval()
    head.eval()
    order = np.argsort([len(t) for t in text[rows]])
    output = np.empty((len(rows),2))
    with torch.inference_mode():
        for i in range(0,len(order),128):
            loc = order[i:i+128]
            s = apply(rows[loc])
            output[loc] = torch.stack((torch.logsumexp(s[:,1:],1)-s[:,0],s[:,2]-s[:,1]),dim=1).cpu().numpy()
    if not np.isfinite(output).all():
        raise ValueError("Invalid neural predictions")
    return output


def signature(tr):
    h = hashlib.sha256(tr.to_csv(index=False).encode())
    for f in (CHECKPOINT/"model.safetensors",OUT/"文案特征.npz",BLIND/"blind.tsv"):
        h.update(digest(f).encode())
    return h.hexdigest()


def train_folds(d,tr):
    print("training coverage by source",tr.groupby("source")[["refany","core"]].count(),flush=True)
    arr = arrays(d)
    sig = signature(tr)
    for k in FOLDS:
        train,cal,dev = split(tr,k)
        rows = np.r_[cal.row,dev.row]
        fold = OUT/f"历史{k}.npz"
        print("fit",k,len(train),len(cal),len(dev),flush=True)
        with threadpool_limits(limits=2):
            f = feature_predict(arr,train,rows,k)
        n = neural(arr,train,rows,k,True)
        np.savez(fold,sig=sig,rows=rows,feature=f,neural=n,weight=digest(OUT/f"微调{k}.pt"))
        print("saved",k,flush=True)


def combine(method,f,n):
    if method=="feature":
        return f
    if method=="neural":
        return n
    if method=="blend":
        return (f+n)/2
    if method=="feature_neural":
        return np.column_stack([f[:,0],n[:,1]])
    raise ValueError(method)


def tune(raw,cal):
    params = []
    for j,key in enumerate(TASKS):
        keep = cal[key].notna().values
        y = cal[key].values[keep].astype(int)
        v = raw[keep,j]
        clf = LogisticRegression(C=2,max_iter=500).fit(v[:,None],y)
        a,b = clf.coef_[0,0],clf.intercept_[0]
        if not np.isfinite(a+b):
            raise ValueError("Invalid calibration")
        params.append(dict(task=key,n=len(y),pos=int(y.sum()),a=float(a),b=float(b),
                           cut=float(g.choose(y,expit(a*v+b),j==1))))
    return params


def predict(raw,params):
    q,r = [expit(raw[:,i]*p["a"]+p["b"]) for i,p in enumerate(params)]
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite classifier output")
    grp = (q>=params[0]["cut"])*(1+(r>=params[1]["cut"]).astype(int))
    return pd.DataFrame({"retry3":grp,"retry_any":(grp>0).astype(int),"retry_score":q*(1+r),
                         "r0":1-q,"r1":q*(1-r),"r2":q*r})


def score(s,pred):
    def measures(y,p,labels):
        return precision_recall_fscore_support(y,p,labels=labels,zero_division=0)
    a = s.refany.notna().values
    b = s.ref3.notna().values
    y = s.refany.values[a].astype(int)
    f = (pred[a]>0).astype(int)
    prec,rec,f1,_ = measures(y,f,[1])
    t = s.ref3.values[b].astype(int)
    pp,rr,ff,support = measures(t,pred[b],[0,1,2])
    return dict(n=len(y),actual=int(y.sum()),predicted=int(f.sum()),tp=int((y*f).sum()),
                fp=int(((1-y)*f).sum()),fn=int((y*(1-f)).sum()),
                precision=prec[0],recall=rec[0],f1=f1[0],pass_binary=bool(f1[0]>=.7 and min(prec[0],rec[0])>=.6),
                grade_n=len(t),actual1=support[1],actual2=support[2],p1=pp[1],p2=pp[2],r1=rr[1],r2=rr[2],
                f1_1=ff[1],f1_2=ff[2],macro_f1=ff.mean(),kappa_linear=cohen_kappa_score(t,pred[b],weights="linear"),
                selection=.5*f1[0]+.25*(ff[1]+ff[2]))


def previous(d):
    if digest(g.OUT/"模型数据.csv")!="81bf869c65490b121a1751e81771673afd89377366c8c5603a077766e010061f":
        raise ValueError("Previous predictions changed")
    prev = pd.read_csv(g.OUT/"模型数据.csv",dtype={"video_id":str},usecols=["video_id","gap3","fold"])
    if not prev[["video_id","fold"]].equals(d[["video_id","fold"]]):
        raise ValueError("ID or fold mismatch")
    return prev.gap3.to_numpy()


def check_model(k,sig,tr):
    train,cal,dev = split(tr,k)
    with np.load(OUT/f"历史{k}.npz") as cache:
        if (cache["sig"].item()!=sig or cache["weight"].item()!=digest(OUT/f"微调{k}.pt")
                or not np.array_equal(cache["rows"],np.r_[cal.row,dev.row])):
            raise ValueError("Training inputs, weights or order changed")
        return train,cal,dev,cache["feature"],cache["neural"]


def select(d,tr,save=True):
    sig = signature(tr)
    stages = {}
    frames = []
    for k in FOLDS:
        _,cal,dev,feature,neural_out = check_model(k,sig,tr)
        stages[str(k)] = {}
        tab = dev.copy()
        for method in METHODS:
            raw = combine(method,feature,neural_out)
            params = tune(raw[:len(cal)],cal)
            stages[str(k)][method] = params
            tab[method] = predict(raw[len(cal):],params).retry3.values
        frames.append(tab)
    pooled = pd.concat(frames,ignore_index=True)
    if not pooled.row.is_unique or len(pooled)!=1760:
        raise ValueError("Development rows changed")
    pooled["previous"] = previous(d)[pooled.row]
    report = pd.DataFrame([dict(method=m,**score(pooled,pooled[m].values)) for m in METHODS+["previous"]])
    best = report.iloc[:len(METHODS)].sort_values("selection",ascending=False,kind="stable").iloc[0].method
    settings = {"method":best,"signature":sig,"calibration":stages,
                "models":[digest(OUT/f"历史{k}.npz") for k in FOLDS]}
    if save:
        write(report,"历史选型")
        write(pooled,"历史折外对照")
        (OUT/"选定方案.json").write_text(json.dumps(settings,indent=2))
    print(report.to_string(index=False),"\nChosen",best,flush=True)
    return settings


def frozen_run(d,ix,z):
    tr = historical(ix,z)
    chosen = json.loads((OUT/"选定方案.json").read_text())
    if chosen!=select(d,tr,save=False):
        raise ValueError("Model or thresholds differ from historical selection")
    method = chosen["method"]
    sig = signature(tr)
    if not (sig==chosen["signature"] and all(digest(OUT/f"历史{k}.npz")==chosen["models"][k] for k in FOLDS)):
        raise ValueError("Frozen models changed")
    print("Frozen method",method,flush=True)
    arr = arrays(d)
    fresh = ix[ix.source=="fresh"].row.values
    rank = np.isin(d.index,fresh)
    products = []
    for k in FOLDS:
        train,cal,dev,ff,nn = check_model(k,sig,tr)
        params = chosen["calibration"][str(k)][method]
        rows = np.flatnonzero(d.fold==k)
        test = rows[rank[rows]]
        query = np.r_[dev.row,test,rows[~rank[rows]&~np.isin(rows,dev.row)]]
        if not np.array_equal(rows,np.sort(query)):
            raise ValueError("Fold assignment changed")
        print("predict",k,len(query),flush=True)
        with threadpool_limits(limits=2):
            f = feature_predict(arr,train,query,k)
        n = neural(arr,train,query,k,False)
        if not np.allclose(f[:len(dev)],ff[len(cal):],atol=1e-5):
            raise ValueError("Feature reconstruction")
        delta = np.abs(n[:len(dev)]-nn[len(cal):]).max()
        if delta>.005:
            raise ValueError(f"Neural reconstruction {delta}")
        out = predict(combine(method,f,n),params)
        out.index = query
        products.append(out)
        np.savez(OUT/f"推断{k}.npz",rows=query,feature=f,neural=n,signature=sig)
        print("completed",k,"max logit delta",delta,flush=True)
    pred = pd.concat(products).sort_index()
    if not pred.index.equals(d.index) or pred.isna().any().any():
        raise ValueError("Incomplete panel")
    previous(d)
    export_panel(d,pred)
    validation(ix,z,d,pred)


def export_panel(d,pred):
    for name in ("模型数据","三级全量编码"):
        old = pd.read_csv(g.OUT/(name+".csv"),dtype=str,keep_default_na=False)
        if not np.array_equal(old.video_id,d.video_id):
            raise ValueError("Caption order changed")
        write(pd.concat([old,pred],axis=1),name if name=="模型数据" else "再训练全量编码")
    cross = pd.crosstab(old.gap3,pred.retry3)
    cross.to_csv(OUT/"分级迁移.csv",encoding="utf-8-sig")
    print(cross,flush=True)


def validation(ix,z,d,pred):
    new = new_labels(ix)
    old = z[z.role=="test2026"].rename(columns={"role":"source"})
    base = previous(d)
    metrics,confusion,paired = [],[],[]
    for key,s in [("新留出",new[new.source=="fresh"]),("旧留出",old)]:
        s = s.copy().reset_index(drop=True)
        s["previous"] = base[s.row]
        s["retry"] = pred.retry3.values[s.row]
        s["account"] = d.account.values[s.row]
        s["month"] = d.month.values[s.row]
        for method in ["previous","retry"]:
            metrics.append(dict(sample=key,method=method,**score(s,s[method].values)))
            mat = g.confusion_matrix(s.ref3.dropna().astype(int),s.loc[s.ref3.notna(),method],labels=[0,1,2])
            confusion.extend(dict(sample=key,method=method,reference=i,prediction=j,n=mat[i,j])
                             for i in range(3) for j in range(3))
        if key=="新留出":
            s["caption"] = d.caption.values[s.row]
            esc = d.escaped.values[s.row]==1
            s.loc[esc,"caption"] = "'"+s.loc[esc,"caption"]
            write(s,"新留出核查")
            paired = paired_ci(s)
    write(new,"增补双判")
    write(pd.DataFrame(metrics),"检验结果")
    write(pd.DataFrame(confusion),"检验混淆矩阵")
    write(pd.DataFrame(paired),"新留出配对区间")
    print(pd.DataFrame(metrics).to_string(index=False),pd.DataFrame(paired),flush=True)


def paired_ci(s):
    # Resample whole account-month cells, pairing the two predictions for each video.
    groups = s.groupby(["account","month"],sort=True).indices
    rng = np.random.default_rng(SEED)
    blocks = list(groups.values())
    draws = rng.integers(0,len(blocks),(4000,len(blocks)))
    result = []
    for grade in (None,1,2):
        ref = s["refany" if grade is None else "ref3"].values
        true = ref==(1 if grade is None else grade)
        scores = []
        for col in ["previous","retry"]:
            p = s[col].values
            pred = p>0 if grade is None else p==grade
            counts = np.stack([(true & pred),true,(pred & np.isfinite(ref))],axis=1)
            bygroup = np.stack([counts[rows].sum(0) for rows in blocks])
            totals = bygroup[draws].sum(axis=1)
            scores.append(2*totals[:,0]/np.maximum(1,totals[:,1]+totals[:,2]))
        for k,values in [("previous",scores[0]),("retry",scores[1]),("difference",scores[1]-scores[0])]:
            lo,hi = np.quantile(values,[.025,.975])
            result.append(dict(metric="any" if grade is None else str(grade),method=k,lo=lo,hi=hi))
    return result


def restore(folds,chosen,load):
    parts = []
    for k in FOLDS:
        with load(k) as a:
            rows = a["rows"]
            if (not np.array_equal(np.sort(rows),np.flatnonzero(folds==k))
                    or a["signature"].item()!=chosen["signature"]):
                raise ValueError("Wrong predictions for this fold")
            params = chosen["calibration"][str(k)][chosen["method"]]
            part = predict(combine(chosen["method"],a["feature"],a["neural"]),params)
            part.index = rows
            parts.append(part)
    return pd.concat(parts).sort_index()


def verify(d,ix,z):
    chosen = json.loads((OUT/"选定方案.json").read_text())
    if chosen!=select(d,historical(ix,z),save=False):
        raise ValueError("Selection not reproducible")
    pred = restore(d.fold.values,chosen,lambda k:np.load(OUT/f"推断{k}.npz"))
    for name in ("模型数据","再训练全量编码"):
        data = pd.read_csv(OUT/(name+".csv"),usecols=["video_id",*pred.columns],dtype={"video_id":str})
        if not (data.video_id.equals(d.video_id) and np.allclose(data[pred.columns],pred,rtol=1e-8,atol=1e-10)):
            raise ValueError("Restored predictions differ")
    both = new_labels(ix)
    summary = []
    for subset,s in [("历史增补",both[both.source!="fresh"]),("新留出",both[both.source=="fresh"])]:
        known = s.dropna(subset=["gradeA","gradeB"])
        summary.append(dict(sample=subset,n=len(s),agreed_grade=s.ref3.count(),agreed_binary=s.refany.count(),
                    grade1=(s.ref3==1).sum(),grade2=(s.ref3==2).sum(),
                    kappa_linear=cohen_kappa_score(known.gradeA,known.gradeB,weights="linear")))
    write(pd.DataFrame(summary),"新增一致性")
    print("Verified",len(pred),"rows",digest(OUT/"选定方案.json"),"\n",pd.DataFrame(summary))


def main():
    args = argparse.ArgumentParser()
    args.add_argument("step",choices=["draw","train","select","predict","verify"])
    cmd = args.parse_args().step
    d,z = g.load_panel()
    ix = make_input(d,z,cmd=="draw")
    if cmd=="train":
        train_folds(d,historical(ix,z))
    if cmd=="select":
        select(d,historical(ix,z))
    if cmd=="predict":
        frozen_run(d,ix,z)
    if cmd=="verify":
        verify(d,ix,z)


if __name__=="__main__":
    main()
