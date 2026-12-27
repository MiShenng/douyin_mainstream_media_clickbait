"""Exploratory cross-fitted caption coding. Never train on publisher, time or engagement."""
import json
import random
import copy
import shutil
import hashlib
import re

import numpy as np
import pandas as pd
from sklearn.metrics import (precision_recall_fscore_support, cohen_kappa_score,
                             average_precision_score, accuracy_score, f1_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from ml_panel import OUT,LABELS,DB,frame,SEED,save
from seven import OUT as OLD, digest
from seven_validate import sample,read_pass,cues,metrics
from seven_models import DEFAULT_MODEL

V=np.array(list("OPNM"))
N=5


def load_labels(d):
    old=json.loads((OLD/"验证校验.json").read_text())
    for name in ("A.txt","B.txt","blind.tsv"):
        if digest(OLD/name)!=old[name]:
            raise ValueError("Prior labels changed")
    a=sample(d).rename(columns={"index":"row"})
    a["role"]="prior"
    b=pd.read_csv(OUT/"index.csv",dtype={"video_id":str})
    if not np.array_equal(b.video_id,d.loc[b.row,"video_id"]):
        raise ValueError("Sample shifted")
    text="".join(f"{i}\t{d.at[k,'title_clean']}\n" for i,k in zip(b.id,b.row))
    if text!=(OUT/"blind.tsv").read_text():
        raise ValueError("Text changed")
    for key in "AB":
        codes=read_pass(LABELS/(key+".txt"),digest(OUT/"blind.tsv"),len(b))
        b["e"+key]=codes.str[0].astype(int)
        b["v"+key]=codes.str[1]
        b["g"+key]=codes.str[2]
        shutil.copyfile(LABELS/(key+".txt"),OUT/(key+".txt"))
    cols=["row","video_id","role","id","eA","eB","vA","vB","gA","gB"]
    z=pd.concat([a[cols],b[cols]],ignore_index=True)
    z["emotion"]=(z.eA+z.eB)/6
    z["gap"]=pd.to_numeric(z.gA.where(z.gA==z.gB),errors="coerce")
    z["valence"]=z.vA.where(z.vA==z.vB,"U")
    z["group"]=d.loc[z.row,"group"].to_numpy()
    if not z.row.is_unique or not np.array_equal(z.role.eq("test2026"),d.loc[z.row,"month"].ge("2026-01")):
        raise ValueError("Label overlap/time leakage")
    if set(z.loc[z.role=="test2026","group"]) & set(z.loc[z.role!="test2026","group"]):
        raise ValueError("Identical text in training and test")
    return z


def folds(d,z):
    past=z[z.role!="test2026"]
    strat=past.gap.fillna(-1).astype(int).astype(str)+"_"+past.role.eq("extra").astype(str)
    split=StratifiedGroupKFold(n_splits=N,shuffle=True,random_state=SEED)
    lookup={}
    for f,(_,test) in enumerate(split.split(past,strat,past.group)):
        for key in past.iloc[test].group:
            if lookup.setdefault(key,f)!=f:
                raise ValueError("group split")
    return np.array([lookup[key] if key in lookup else int(hashlib.sha256(key.encode()).hexdigest()[:8],16)%N
                     for key in d.group],dtype=int)


def signals(texts):
    extra=[r"[^？?][?？][^#？?]{0,5}(?:#\S+\s*)*$",r"为[何啥]|怎么回事|如何|何以|几种|为什么|意味着什么",
           r"[?？].{0,10}(?:回应|答复|解释|这么说|这样说|发声|来看|告诉|来了)[！!。]?(?:\s*#\S+)*$",
           r"[?？].{5,}(?:是|因为|可以|在|称|表示|说|将|已|要|为|有|了|让|：)",
           r"(?:你|您).{0,10}(?:觉得|支持|愿意|想|看法|知道|认为|什么|记得|敢|吗|呢|怎么看|见过|选|喜欢)",
           r"(?:你怎么看|你觉得|你会|你最|你有|你愿意|你想|你呢|留言|猜一猜|转发|点赞|看懂了吗|难道|谁能不)",
           r"做了什么|说了什么|几个字|这句话|这[样么]说|一句话|结局|这一幕|一个动作|这件事|网友的评论|一番话|结果却|下[一1]秒|这[几些]个?|这样做",
           r"(?:这一幕|下一秒|一件事|一个动作|这个举动|这句话|这个回答|一番话|看完|结局|后续|他的回答|这句话).{0,12}[!！。]?(?:\s*#\S+)*$",
           r"(?:回应|回击|发声|这么说|这样说|这样答|真相|答案|原因|结局|后续|揭秘|来了|亮了|这件事|这句话)[！!。]?(?:\s*#\S+)*$",
           r"(?:如何|什么|哪些|哪个|几[位种个]|是否|怎么|有何|为何|能否|谁|吗|哪[儿里]).{0,8}[?？]",
           r"[:：][^#]{6,}$",r"给出|告诉你|带你|教你|听听|说了啥|速看|一起看|划重点|来看|读懂|知道|注意",
           r"太.{1,6}了|超.{1,3}了|看的我|真的|无比|实在|特别|狠狠|非常|真的|十分|忍不住|太太|太好",
           r"点赞|致敬|泪目|感动|厉害|加油|最美|好样|好棒|最可爱|我爱|最帅|感人|祝贺|辛苦了|心疼|爱了|感谢|谢谢|可爱|可敬",
           r"祝|愿|欢迎|好运|期待|盼|希望|晚安|早安|平安|提醒|幸福|注意|小心|保护好",
           r"暖|燃|震撼|激动|喜悦|美好|幸福|自豪|赞|惊艳|真好|笑|浪漫|好看|漂亮|好美|颜值|壮观|开心|帅|棒|威武|安全感",
           r"悲|痛|泪|怒|哭|牵挂|哀|不舍|送别|遗憾|伤心|噩耗|悼|怀念|可恶|冷血|揪心|难受|可怕|可恨|天理|难过|气愤|心碎|震惊",
           r"加油|我爱你|致敬|感动|泪目|送别|泪|破防|怒|痛心|祝贺|祝福|感谢|哭|太.{0,5}了|严惩|赞|谢谢|转发|致哀|走好|安息|敬礼",
           r"警告|反对|强烈|坚决|绝不|恶意|别有用心|抹黑|制裁|造谣|无耻|卑鄙|批评|愤|必须|坚决|坚信",
           r"现场视频|消息|报道|日电|称|通报|宣布|发布会|调查|数据|截至|会议|考察|出席|指出|介绍|据悉|审查|回应|会见|发生|确诊|新增"]
    regex=[re.compile(k) for k in extra]
    array=np.asarray([[int(bool(p.search(t))) for p in regex]+[min(t.count("！")+t.count("!"),4)/2,
                  min(t.count("？")+t.count("?"),3),min(len(t),100)/70] for t in texts],dtype="float32")
    return np.hstack([cues(texts,"emotion"),cues(texts,"gap"),array]).astype("float32")


def reference(z):
    # Target distributions preserve the two original ordinal ratings.
    emotion=(np.eye(4)[z.eA]+np.eye(4)[z.eB])*.5
    valence=((z.vA.to_numpy()[:,None]==V).astype(float)+(z.vB.to_numpy()[:,None]==V).astype(float))*.5
    return np.column_stack([emotion,z.gap.fillna(-1),valence]).astype("float32")


def feature_model(text,vec,x,z,query):
    ids=z.row.to_numpy()
    tok=TfidfVectorizer(analyzer="char",ngram_range=(1,3),min_df=2,sublinear_tf=True,dtype=np.float32)
    tok.fit(text[ids])
    def build(k):
        return hstack([csr_matrix(vec[k]*2.7),tok.transform(text[k]),csr_matrix(x[k]*.67)],format="csr")
    train=build(ids)
    e=LogisticRegression(C=2,max_iter=600).fit(train[np.tile(np.arange(len(z)),2)],np.r_[z.eA,z.eB])
    g=z.gap.notna().to_numpy()
    gap=LogisticRegression(C=2,max_iter=600).fit(train[g],z.gap.to_numpy()[g])
    val=LogisticRegression(C=2,max_iter=600).fit(train[np.tile(np.arange(len(z)),2)],
                           np.r_[z.vA,z.vB])
    output=[]
    for k in range(0,len(query),2500):
        m=build(query[k:k+2500])
        output.append(np.column_stack([e.predict_proba(m),gap.predict_proba(m)[:,1],
                           val.predict_proba(m)[:,[list(val.classes_).index(c) for c in V]]]))
    return np.vstack(output)


def network(text, x, train, query, fold):
    import torch
    from torch import nn
    import torch.nn.functional as F
    from transformers import AutoModel,AutoTokenizer
    torch.set_num_threads(4)
    torch.manual_seed(SEED+fold)
    device="mps" if torch.backends.mps.is_available() else "cpu"
    rng=np.random.default_rng(SEED+fold)
    tok=AutoTokenizer.from_pretrained(DEFAULT_MODEL,local_files_only=True)
    enc=AutoModel.from_pretrained(DEFAULT_MODEL,local_files_only=True,use_safetensors=True,
                                  attn_implementation="eager").to(device)
    width=enc.config.hidden_size
    head=nn.Sequential(nn.Dropout(.12),nn.Linear(2*width+x.shape[1],128),nn.GELU(),
                       nn.Dropout(.12),nn.Linear(128,9)).to(device)
    opt=torch.optim.AdamW([dict(params=enc.parameters(),lr=3e-5),dict(params=head.parameters(),lr=.0015)],
                          weight_decay=.01,foreach=False)
    def run(ix):
        batch=tok(text[ix].tolist(),padding=True,pad_to_multiple_of=8,max_length=256,
                  truncation=True,return_tensors="pt").to(device)
        hidden=enc(**batch).last_hidden_state
        mask=batch.attention_mask.unsqueeze(-1)
        mean=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
        return head(torch.cat([hidden[:,0],mean,torch.from_numpy(x[ix]).to(device)],dim=1))
    y=reference(train)
    tr=train.row.to_numpy()
    # Fixed epoch count and loss weights, no test-driven early stopping.
    for epoch in range(4):
        enc.train()
        head.train()
        rand=rng.permutation(len(tr))
        for j in range(0,len(rand),32):
            jj=rand[j:j+32]
            opt.zero_grad(set_to_none=True)
            b=run(tr[jj])
            a=torch.from_numpy(y[jj]).to(device)
            e=F.cross_entropy(b[:,:4],a[:,:4])
            v=F.cross_entropy(b[:,5:],a[:,5:])
            flag=(a[:,4]>=0).float()
            g=F.binary_cross_entropy_with_logits(b[:,4],a[:,4].clamp(0,1),reduction="none")
            loss=e+.5*v+1.25*(g*flag*(1+2*(a[:,4]>0).float())).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters())+list(head.parameters()),1.)
            opt.step()
        print("fold",fold,"epoch",epoch+1,"loss",round(loss.item(),4),flush=True)
    head.eval()
    enc.eval()
    order=np.argsort([len(t) for t in text[query]])
    pred=np.zeros((len(query),9),dtype="float32")
    with torch.inference_mode():
        for j in range(0,len(query),128):
            sel=order[j:j+128]
            b=run(query[sel])
            pred[sel]=torch.cat([b[:,:4].softmax(1),b[:,4:5].sigmoid(),b[:,5:].softmax(1)],1).cpu().numpy()
    return pred


def fit():
    info=json.loads((OUT/"panel.json").read_text())
    for name,h in info.items():
        if digest(DB if name=="db" else OUT/name)!=h:
            raise ValueError("Source or cache changed: "+name)
    d,_=frame()
    z=load_labels(d)
    f=folds(d,z)
    z["fold"]=f[z.row]
    save(z.drop(columns="group"),"双判索引.csv")
    print("Joined labels",z.groupby("role").size().to_dict(),flush=True)
    with np.load(OUT/"vectors.npz") as file:
        if file["source"].item()!=info["db"] or not np.array_equal(file["ids"],d.video_id):
            raise ValueError("Vector order")
        vec=file["v"]
    text=d.title_clean.to_numpy()
    x=signals(text)
    if not np.isfinite(vec).all() or not np.isfinite(x).all():
        raise ValueError("Nonfinite feature")
    signature="".join(digest(p) for p in [OUT/"panel.json",OUT/"双判索引.csv",DEFAULT_MODEL/"model.safetensors",
                                           __import__("pathlib").Path(__file__)])
    with threadpool_limits(limits=2):
        for i in range(N):
            p=OUT/f"fold{i}.npz"
            test=np.flatnonzero(f==i)
            train=z[(z.role!="test2026")&(z.fold!=i)]
            if set(d.loc[test,"group"]) & set(train.group):
                raise ValueError("Leakage")
            if p.exists():
                with np.load(p) as cache:
                    if cache["sig"].item()==signature and np.array_equal(cache["row"],test):
                        continue
            print("Train fold",i,len(train),len(test),flush=True)
            baseline=feature_model(text,vec,x,train,test)
            neural=network(text,x,train,test,i)
            if any(a.shape!=(len(test),9) or not np.isfinite(a).all() for a in (baseline,neural)):
                raise ValueError("Invalid predictions")
            np.savez(p,sig=signature,row=test,baseline=baseline,neural=neural)
            print("Predicted fold",i,flush=True)
    (OUT/"folds.sha").write_text(signature)
    print("All folds ready",flush=True)


if __name__=="__main__":
    fit()
