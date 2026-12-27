"""Offline binary gap experiment with disjoint, previously unseen evaluation texts."""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import gap_binary as b
import gap_context as c
from gap_binary import g
from clean import MARKUP

OUT=b.OUT.parent/"七家隐性缺口验证_201901-202611"
SEED=512272
PER_YEAR=15
N=7*8*PER_YEAR
TRAIN_SIZE=640
MARK=r"[?？]"


def save(s,name):
    s.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig",float_format="%.10g")


def fingerprint(files):
    return {f:g.digest(OUT/f) for f in files}


def check(lock):
    if lock!=fingerprint(lock):
        raise ValueError("Frozen experiment has changed")


def labels(path,n):
    v=g.parse(path.read_text(),n)
    if not np.isfinite(v).all():
        raise ValueError("Missing grade")
    return v.astype(int)


def metric(frame,p):
    m=b.metric(frame,p)
    m["passed"]=bool(m["f1"]>.70 and min(m["precision"],m["recall"])>=.60)
    return m


def previous():
    d,z=b.read_data()
    base=z[["row","source","refany"]].rename(columns={"refany":"y"})
    blocks=[base]
    for name,path,n in [("old770",b.OUT/"独立抽样核查.csv",770),("old663",c.OUT/"逐条核查.csv",663)]:
        s=pd.read_csv(path,dtype={"video_id":str})
        if (len(s)!=n or not np.array_equal(s.video_id,d.loc[s.row,"video_id"])
                or not np.array_equal(s.y,s.grade.gt(0))):
            raise ValueError("Existing audit mismatch")
        blocks.append(s[["row","y"]].assign(source=name))
    used=pd.concat(blocks,ignore_index=True)
    if not used.row.is_unique:
        raise ValueError("Prior label overlap")
    return d,used


def reserve(d,seen,rng,n):
    take=[]
    by=d.groupby(["account",d.month.str[:4]],sort=True)
    for key,s in sorted(by,key=lambda z:len(z[1])):
        left=n
        for i in rng.permutation(s.index):
            k=d.at[i,"keys"]
            if k and k not in seen:
                seen.add(k)
                take.append(i)
                left-=1
                if left==0:
                    break
        if left:
            raise ValueError(f"Not enough unused captions for {key}")
    rng.shuffle(take)
    return take


def enrich(pool,rng):
    t=pool.caption
    missed=pool.gap_any.eq(0)&pool.retry_any.eq(0)
    # Enrich missing answers, then include superficially similar completed stories.
    a=t.str.contains(r"这[几些类种个一份句话组番样段件招]|那[一几]|这样|这么|几[个条点]|[一二三四五六七八九十0-9][大个条件点种句份招].{0,4}(?:方法|建议|数字|细节|话|误区|人|事|标准|特征|词|字|举动|重点|问题|方式|步骤|办法|招|信号|提醒|点|指标)")
    v=t.str.contains(r"心愿|祝福|愿望|问题|特别|意外|惊喜|秘密|礼物|约定|回复|答案|一番|举动|动作|操作|反应|一招|这样|背后|回应|细节|决定|秘诀|发现|真相|结果|转折|大招|妙招|神秘|下一秒|结局|约好|没想到|谁知|随后|接下来|下[一1]刻|泪目|做法|身影|画面|一幕|对话|亮了")
    h=t.str.contains(r"定了|揭晓|出炉|公布|揭开|变化|亮了|告诉你|公布|划重点|当心|请注意|千万|注意了|不[能要得享]|避险|危险|这样|这么|来看看|需要|警惕|记住|一定要|提醒|帮你|教你|原来|别再|掌握|请查收|重要通知|最好|来听|解答|猜你|猜猜|哪[个些]|什么|怎么|如何|何以|何时|多少|是[谁啥]|为什么|不能|能否|看完")
    rich=t.str.contains(r"[这那]些|这样|[这那][个种类几一组]|这么|特别的|特殊的|[一几0-9]个.{0,4}(?:惊喜|愿望|问题|秘密)|\.{3,}|……|…$|下一秒|[一这][招句番]|举动|亮了|[话幕]让|反应|揭秘|好消息|未解|竟是|时间|日期|答案|细节|何|怎样|哪里|怎么|看看|分[享清]|哪[些几]|什么|懂了|你知道|看[到完]|揭秘|哪[种个]|多少|背后|结果|真相|[一二三四五六七八九十0-9][大个条件点种]{1,2}")
    chosen=[]
    taken=set()
    def sample(mask,n,name):
        rows=pool.index[mask & ~pool.index.isin(taken)]
        if len(rows)<n:
            raise ValueError(f"{name} needs {n}, has {len(rows)}")
        picked=rng.choice(rows,n,replace=False)
        taken.update(picked)
        chosen.extend((i,name) for i in picked)
    sample(missed&a&h,115,"指代和提醒")
    sample(missed&v&rich&~t.str.contains(r"[:：]"),130,"叙事留白")
    sample(missed&h&rich,100,"结果和解说")
    sample(missed&v&rich,65,"相似措辞")
    sample(~missed,115,"旧版检出")
    sample(missed,115,"共同阴性随机")
    rng.shuffle(chosen)
    return pd.DataFrame(chosen,columns=["row","stratum"])


def validate(d,prior,train,test):
    if not train.row.is_unique or not test.row.is_unique:
        raise ValueError("Repeated row")
    new=d.loc[np.r_[train.row,test.row],"keys"]
    if new.duplicated().any() or new.isin(d.loc[prior,"keys"]).any() or new.eq("").any():
        raise ValueError("Caption overlap")
    if d.loc[train.row,"caption"].str.contains(MARK).any():
        raise ValueError("Question mark in supplemental material")


def prepare():
    OUT.mkdir(exist_ok=True)
    if (OUT/"抽样.json").exists():
        raise ValueError("Sampling plan already exists")
    d,used=previous()
    rng=np.random.default_rng(SEED)
    seen=set(d.loc[used.row,"keys"])|{""}
    test=pd.DataFrame({"row":reserve(d,seen,rng,PER_YEAR)})
    avail=d[~d["keys"].isin(seen)&~d.caption.str.contains(MARK)]
    train=enrich(avail.drop_duplicates("keys"),rng)
    validate(d,used.row,train,test)
    if len(train)!=TRAIN_SIZE or len(test)!=N:
        raise ValueError("Wrong sample size")
    for ix,name in [(train,"增补"),(test,"留出")]:
        ix.insert(0,"id",np.arange(1,len(ix)+1))
        ix["video_id"]=d.loc[ix.row,"video_id"].values
        save(ix,name+"索引")
    raw="".join(f"{i}\t{d.at[j,'caption']}\n" for i,j in zip(train.id,train.row))
    (OUT/"增补.tsv").write_text(raw)
    files=fingerprint(["增补索引.csv","留出索引.csv","增补.tsv"])
    (OUT/"抽样.json").write_text(json.dumps(files,ensure_ascii=False))
    print(len(used),len(test),train.stratum.value_counts(),g.digest(OUT/"抽样.json"),sep="\n")


def read_split():
    if g.digest(OUT/"抽样.json")!="c113880c59370a5b91068f6c3cbaf4e140c30473cc07314bbeb3168c1cf41dce":
        raise ValueError("Unexpected sampling plan")
    check(json.loads((OUT/"抽样.json").read_text()))
    d,u=previous()
    more,test=[pd.read_csv(OUT/(name+"索引.csv"),dtype={"video_id":str}) for name in ("增补","留出")]
    validate(d,u.row,more,test)
    for block in (more,test):
        if (not np.array_equal(block.video_id,d.loc[block.row,"video_id"]) or
                not np.array_equal(block.id,np.arange(1,len(block)+1))):
            raise ValueError("Index changed")
    more["grade"]=labels(OUT/"增补判读.txt",TRAIN_SIZE)
    more["y"]=more.grade.gt(0).astype(int)
    more["source"]="supplement"
    dev=u[u.source.isin(["old770","old663"])].copy()
    prior=u[~u.source.isin(["old770","old663"])&u.y.notna()].copy()
    if set(d.loc[dev.row,"keys"]) & set(d.loc[prior.row,"keys"]):
        raise ValueError("Development overlap")
    table=pd.concat([prior,more,dev,test.assign(source="test")],ignore_index=True)
    return d,table,more


def words(t,aligned=True):
    # Keep hashtags that can supply the missing answer.
    t=re.sub(r"#[ ]*(?:媒体原创|媒体精选计划|精选主播说|媒体人精选计划|创作阶梯计划|媒体精选推荐|抖音热点记忆20\d\d)", "", t)
    t=b.TRAILER.sub("",t)
    if aligned:
        t=MARKUP.sub("",t)
    else:
        t=re.sub(r"@[^ @#，。？！：…）)]+","",t)
    return re.sub(r"\s+","",t.replace("#"," "))


def train_sets(tab):
    train=tab.y.notna()&~tab.source.isin(["old770","old663","test"])
    before=np.flatnonzero(train&tab.source.ne("supplement"))
    after=np.flatnonzero(train)
    output=np.flatnonzero(~train)
    return before,after,output


def neural(tab,text,ix,out,arm,*,penultimate=None):
    import torch
    from torch import nn
    from transformers import AutoModel,AutoTokenizer
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    rng=np.random.default_rng(SEED)
    device="mps" if torch.backends.mps.is_available() else "cpu"
    tok=AutoTokenizer.from_pretrained(b.r.CHECKPOINT,local_files_only=True)
    encoder=AutoModel.from_pretrained(b.r.CHECKPOINT,local_files_only=True,
        use_safetensors=True,attn_implementation="eager")
    encoder.embeddings.requires_grad_(False)
    encoder.encoder.layer[0].requires_grad_(False)
    enc_width=encoder.config.hidden_size
    net=nn.ModuleDict({"bert":encoder,"head":nn.Sequential(nn.Dropout(.15),
        nn.Linear(2*enc_width,112),nn.GELU(),nn.Dropout(.10),nn.Linear(112,1))}).to(device)
    pars=[p for p in encoder.parameters() if p.requires_grad]
    opt=torch.optim.AdamW([dict(params=pars,lr=4e-5),dict(params=net.head.parameters(),lr=.0012)],
                           weight_decay=.01,foreach=False)
    y=tab.y.values.astype("float32")
    w=np.where(tab.source.eq("supplement"),1.65,1.).astype("float32")
    tokens=tok(text.tolist(),padding=False,truncation=True,max_length=160)["input_ids"]
    lens=np.array(list(map(len,tokens)))
    def forward(idx):
        pad=((lens[idx].max()+7)//8)*8
        ids=np.full((len(idx),pad),tok.pad_token_id,dtype="int64")
        for j,i in enumerate(idx):
            ids[j,:len(tokens[i])]=tokens[i]
        ids=torch.as_tensor(ids,device=device)
        mask=(ids!=tok.pad_token_id).long()
        h=net.bert(input_ids=ids,attention_mask=mask).last_hidden_state
        avg=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True)
        return net.head(torch.cat((h[:,0],avg),1)).squeeze(-1)
    pred=[]
    print(arm,device,len(ix),"rows",flush=True)
    for epoch in range(4):
        net.train()
        order=ix[np.argsort(lens[ix]+rng.uniform(0,22,len(ix)))]
        parts=[order[i:i+48] for i in range(0,len(ix),48)]
        rng.shuffle(parts)
        for rows in parts:
            opt.zero_grad(set_to_none=True)
            score=forward(rows)
            target=torch.as_tensor(y[rows],device=device)
            weights=torch.as_tensor(w[rows],device=device)*(1+.65*target)
            loss=nn.functional.binary_cross_entropy_with_logits(score,target,weight=weights)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
        net.eval()
        logits=np.empty(len(tab),dtype="float32")
        ordered=out[np.argsort(lens[out])]
        with torch.no_grad():
            for i in range(0,len(ordered),64):
                rows=ordered[i:i+64]
                logits[rows]=forward(rows).cpu().numpy()
        pred.append(logits[out])
        if not np.isfinite(pred[-1]).all():
            raise ValueError("Nonfinite output")
        if epoch==2 and penultimate is not None:
            torch.save({k:v.detach().cpu() for k,v in net.state_dict().items() if
                        not k.startswith(("bert.embeddings.","bert.encoder.layer.0.","bert.pooler."))},
                       penultimate)
        print(arm,"epoch",epoch+1,"complete",flush=True)
    torch.save({k:v.detach().cpu() for k,v in net.state_dict().items() if
                not k.startswith(("bert.embeddings.","bert.encoder.layer.0.","bert.pooler."))},
               OUT/(arm+".pt"))
    return np.stack(pred)


def train():
    if (OUT/"训练.json").exists() or (OUT/"冻结.json").exists():
        raise ValueError("Saved training run")
    d,tab,more=read_split()
    before,after,out=train_sets(tab)
    text=np.array([words(t,aligned=False) for t in d.loc[tab.row,"caption"]],dtype=object)
    for arm,ix in (("原训练集",before),("补充训练集",after)):
        scores=neural(tab,text,ix,out,arm)
        np.savez(OUT/(arm+".npz"),row=tab.row.values[out],scores=scores)
    save(more.groupby("stratum").agg(n=("y","size"),positive=("y","sum")).reset_index(),"增补分布")
    files=["增补判读.txt","抽样.json","原训练集.npz","补充训练集.npz","原训练集.pt","补充训练集.pt"]
    (OUT/"训练.json").write_text(json.dumps(fingerprint(files),ensure_ascii=False))


def run_data():
    check(json.loads((OUT/"训练.json").read_text()))
    d,t,_=read_split()
    base,more,out=train_sets(t)
    s=t.loc[out,["row","source","y"]].reset_index(drop=True)
    s[["video_id","account","month","caption","gap_any","retry_any"]]=d.loc[
        s.row,["video_id","account","month","caption","gap_any","retry_any"]].to_numpy()
    s["mark"]=s.caption.str.contains(MARK)
    s["id"]=s.groupby("source",sort=False).cumcount()+1
    return d,t,base,more,out,s


def apply_cut(scores,dev,y):
    if not np.isfinite(scores).all() or not np.isfinite(y[dev]).all():
        raise ValueError("Test labels must stay out of selection")
    cut=b.balanced_cut(y[dev],scores[dev])
    return cut,(scores>=cut).astype(int)


def load_score(arm,s):
    with np.load(OUT/(arm+".npz")) as data:
        if not np.array_equal(data["row"],s.row) or data["scores"].shape!=(4,len(s)):
            raise ValueError("Wrong prediction order")
        return data["scores"][-1].astype(float)


def compare_dev(s,methods):
    dev=s.source.ne("test").to_numpy()
    rows=[]
    choices={}
    for name,prob in methods.items():
        if name=="旧二版":
            cut,pred=np.nan,prob.astype(int)
        else:
            cut,pred=apply_cut(prob,dev,s.y.to_numpy())
        choices[name]=(cut,pred)
        for label,mask in [("全部",dev),("无问号",dev&~s.mark.values),("有问号",dev&s.mark.values)]:
            rows.append(dict(method=name,part=label,threshold=cut,**metric(s.loc[mask],pred[mask])))
    return pd.DataFrame(rows),choices


def compare():
    _,_,_,_,_,s=run_data()
    methods={name:b.expit(load_score(name,s)) for name in ["原训练集","补充训练集"]}
    methods["旧二版"]=s.retry_any.to_numpy(dtype=float)
    results,_=compare_dev(s,methods)
    print(results.to_string(index=False))
    save(results,"初步开发比较")


SECOND=400


def extra_pool(candidates,rng,count=100):
    cues=[
        r"(?:时间|日期|方案|分数线|标准|清单|名单|细节|原因|真相|结果|价格|待遇|奖励|安排|信息|行程|过程|计划|身份|办法|细则|细节|数据|数字|情况|考题|答案|结论).{0,4}(?:定了|确定|公布|出炉|有变|敲定|揭晓|查明|曝光|披露|公开|来了|发布|揭开)|最新消息|透露.{0,6}细节|好消息|新变化|揭晓",
        r"(?:这[几类些种]|这[一二三四五六七八九十个两0-9]+|[一二三四五六七八九十几两0-9]+[大个组项种条点份类个句])[一二三四五六七八九十两0-9个大类种小项]?(?:新规|措施|标志|指标|问题|人群|话|行为|方法|意见|建议|办法|工具|规则|列车|信息|车|条件|食|动作|技巧|误区|秘密|信号|事项|症状|地区|岗位|人|真相|东西|内容|重要|字|事|地方|改变|场|方式|姿势|情况|要点|招|习惯|变化)|[几一二三四五六七八九0-9]+个[“‘]|小妙招",
        r"(?:这样|这么)(?:回|说|解释|做|处理|讲|练|走|防|救|选|预|对|避|用|保护|吃|教|答|解决|形成|描|评|反|帮|看|问|形容)|(?:他的|她的|这个|一个|[的这]一|一句|一番|[的这]小小|一[句话]|的)(?:举动|做法|回答|手势|动作|操作|反应|回复|话|行为|举动|表情|对话|决定|处理|回应|选择|眼神|解释|举措|[一几]句话|提问)|(?:话|举动|反应|举措|回答|处理|对话|行为|做法|操作|动作|眼神|表情).{0,6}(?:暖|赞|亮|帅|动容|让人|看哭|破防|泪|逗|笑)",
        r"一.{0,6}(?:秘密|心愿|愿望|问题|约定|惊喜|特殊的|神秘的|好消息|礼物|考验|名字|回答|例子)|里面藏|藏着什么|亮了|居然是|没想到.{0,3}[…\.]|(?:结果|接下来|最后|下一秒|随后|竟然|原来).{0,6}(?:[…\.]{2,}|暖心|感动|感人|泪目)|画面.{0,4}(?:哭笑不得|惊呆)|真相.{0,6}(?:泪|惊|在|来了)|教你|教您|[猜看]一猜|猜猜|啥|怎么回事|教大家|为何|能否|是什么|[哪几]些|有没有你"
    ]
    rows=[]
    picked=set()
    for name,pattern in zip(["结果","清单","言行","结局或解说"],cues):
        matched=candidates.caption.str.contains(pattern)
        available=candidates.index[matched&~candidates.index.isin(picked)]
        if len(available)<count:
            raise ValueError(f"Insufficient candidates in {name}")
        new=rng.choice(available,count,replace=False)
        rows.extend((j,name) for j in new)
        picked.update(new)
    rng.shuffle(rows)
    return pd.DataFrame(rows,columns=["row","stratum"])


def extra():
    if (OUT/"增补二.json").exists():
        raise ValueError("Extra sample exists")
    check(json.loads((OUT/"训练.json").read_text()))
    check(json.loads((OUT/"抽样.json").read_text()))
    d,used=previous()
    more,test=[pd.read_csv(OUT/(name+"索引.csv"),dtype={"video_id":str}) for name in ("增补","留出")]
    exclude=set(d.loc[np.r_[used.row,more.row,test.row],"keys"])|{""}
    pool=d[~d["keys"].isin(exclude)&~d.caption.str.contains(MARK)]
    sel=extra_pool(pool.drop_duplicates("keys"),np.random.default_rng(SEED+1))
    validate(d,used.row,pd.concat([more,sel]),test)
    sel.insert(0,"id",np.arange(1,len(sel)+1))
    sel["video_id"]=d.loc[sel.row,"video_id"].values
    save(sel,"增补二索引")
    (OUT/"增补二.tsv").write_text("".join(f"{i}\t{d.at[j,'caption']}\n" for i,j in zip(sel.id,sel.row)))
    (OUT/"增补二.json").write_text(json.dumps(fingerprint(["增补二索引.csv","增补二.tsv","训练.json"]),ensure_ascii=False))
    print(sel.groupby("stratum").size(),g.digest(OUT/"增补二.json"))


def loose_key(t):
    return re.sub(r"\W+","",g.normalize(words(t)))


def dedup_train(text,fit,dev,test):
    keys=[loose_key(t) for t in text]
    seen={keys[j] for j in np.r_[dev,test]}|{""}
    keep=[]
    # In a tie, prefer the newly reviewed captions.
    for i in fit[::-1]:
        if keys[i] not in seen:
            keep.append(i)
            seen.add(keys[i])
    return np.array(keep[::-1],dtype=int)


def final_data():
    if g.digest(OUT/"增补二.json")!="df308b298af53d8d1124ca7a7b21201fe7cbfa29faac70eaae66969884a14202":
        raise ValueError("New sample changed")
    check(json.loads((OUT/"增补二.json").read_text()))
    d,t,base,more,out,s=run_data()
    extra=pd.read_csv(OUT/"增补二索引.csv",dtype={"video_id":str})
    if (not np.array_equal(extra.video_id,d.loc[extra.row,"video_id"]) or
            not np.array_equal(extra.id,np.arange(1,SECOND+1))):
        raise ValueError("Invalid additional data")
    extra["grade"]=labels(OUT/"增补二判读.txt",SECOND)
    extra["y"]=extra.grade.gt(0).astype(int)
    extra["source"]="second"
    if d.loc[extra.row,"caption"].str.contains(MARK).any() or set(d.loc[extra.row,"keys"])&set(d.loc[t.row,"keys"]):
        raise ValueError("Additional samples overlap")
    fit=np.r_[more,len(t)+np.arange(SECOND)]
    t=pd.concat([t,extra],ignore_index=True)
    raw=d.loc[t.row,"caption"].to_numpy()
    dev=out[s.source.ne("test").values]
    test=out[s.source.eq("test").values]
    keep=dedup_train(raw,fit,dev,test)
    return d,t,raw,keep,out,s


def retrain():
    if (OUT/"复训.json").exists() or (OUT/"冻结.json").exists():
        raise ValueError("Run already saved")
    from transformers import AutoTokenizer
    _,t,raw,fit,out,s=final_data()
    norm=np.array([words(x) for x in raw],dtype=object)
    tok=AutoTokenizer.from_pretrained(b.r.CHECKPOINT,local_files_only=True)
    ids=tok(norm.tolist(),truncation=True,max_length=160)["input_ids"]
    dev=out[s.source.ne("test").values]
    test=out[s.source.eq("test").values]
    train_set,val_set,test_set=[{tuple(ids[i]) for i in ix} for ix in (fit,dev,test)]
    if train_set&val_set or train_set&test_set or val_set&test_set or len(test_set)!=N:
        raise ValueError("Token collision")
    print("Actual token overlaps: 0")
    print("Prior weak matches against test:",len({loose_key(raw[i]) for i in np.r_[dev,fit]}&
                                                 {loose_key(raw[i]) for i in test}))
    print("Earlier training sets vs test before stricter deduplication",len({loose_key(raw[i]) for i in
        np.flatnonzero(t.y.notna()&~t.source.isin(["old663","old770","second"]))}&
        {loose_key(raw[i]) for i in test}))
    stat=t.loc[fit].groupby("source").agg(n=("y","size"),positive=("y","sum"))
    save(stat.reset_index(),"复训样本")
    print(stat)
    t.loc[t.source.eq("second"),"source"]="supplement"
    scores=neural(t,norm,fit,out,"定向复训")
    np.savez(OUT/"定向复训.npz",row=t.row.values[out],fit=t.row.values[fit],scores=scores)
    files=["增补二判读.txt","增补二.json","定向复训.npz","定向复训.pt","复训样本.csv"]
    (OUT/"复训.json").write_text(json.dumps(fingerprint(files),ensure_ascii=False))


# Cue families represent unanswered slots, completed answers and rhetorical questions.
SLOTS=[
    r"(?:这些|这类|这种|这几|这[一二三四五六七八九十两0-9]+[个项种组大条类]?).{0,4}(?:车型|人|食|车|专业|做法|方式|药|习惯|岗位|地方|地区|产品|情况|话|举动|方法|招|行为|技巧|守则|误区|细节|特征|处理|措施|条件|新规|变化|规定|动作|建议|问题|症状|事项|信息|信号|变化|项目|要点|数字|规则|名字|信件|名称|福利|要领|风险|物品|消息|工具|规定|物资|措施|关键词|错误|隐患|场所|场合|东西|技能|知识|时间|细节|待遇|分数|名单|操作|好处|指标)",
    r"(?:几|[一二两三四五六七八九十0-9]+)[大条个点种句招项组份类段].{0,4}(?:话|举动|态度|方式|字|问题|细节|攻略|方法|技巧|妙招|秘诀|硬指标|信号|要点|建议|回复|做法|声音|食物|动作|变化|意见|误区|特征|案例|事项|错误|好消息|消息|反应|习惯|数字|例子|对话|场景|标志|看点|礼物|秘密|警示|禁忌)|[一二三四五六七八九十0-9]+个“[^”]{1,7}”|[两几一二三四五六七八九0-9]+(?:句话|连问|招|点意见|个字|[大条点]变化)",
    r"(?:时间|日期|分数线|安排|名单|结果|价格|身份|原因|真相|细节|详情|答案|规则|标准|考题|细则|名次|费用|过程|奖金|数量|要求|计划|办法|分数|年龄).{0,6}(?:定了|确定|公布|出炉|官宣|有变|来了|揭晓|曝光|揭开|查明|查清|披露|发布|公开)|公布.{0,18}(?:日期|时间|名单|结果|细节|真相|原因)|最新进展|新变化|揭晓|真相在",
    r"(?:[这那]样|这么|如此)(?:回|答|说|用|做|引|解释|写|诠释|选|吃|喝|救|自救|避|预|防|穿|处理|判断|教|勉励|形容|讲|概括|强调|分析|表|保护|练|感受|对待|帮助|处置|解决|应对|打包|看待|过|训练|操作|介绍|度过)|[是就]这[样么].{1,7}的|他的回答|[他她]的反应",
    r"(?:[这那]一?|的|一句|一个|一段|一番|最后|接下来|下一秒|之后|最后一|一个小).{0,4}(?:动作|举动|回复|话语|行为|说法|身影|决定|眼神|表情|处理|做法|回答|回应|动作|对话|一句话|话|反应|选择|操作|礼物|问题|决定|表现|细节|瞬间|答案|方式|提问|结局|一句|一幕).{0,10}(?:让人|心疼|动容|泪|笑|可爱|贴心|出乎|惊|逗|哭|破防|暖|意外|亮|感|帅|燃|真|太|，让|让在场|赞|绝)",
    r"(?:特别|特殊|神秘|一个|一件|一份|一番|意外|一段|一[个份].{1,7}的|收到|送上|送出|最后的|提出|带来).{0,6}(?:惊喜|消息|礼物|心愿|愿望|请求|秘密|约定|承诺|名字|举动|动作|细节|信件|祝福|答案|话语|例子|问题|纸条|条件|回复|信号)",
    r"(?:最后|结果|没想到|下[一1]秒|于是|竟是|原来|却|真相|接下来|才发现|随后|竟然|背后|一幕|才知道|结局).{0,6}(?:\.{2,}|…)|(?:接下来|下一秒|转身|最后|结尾|结果).{0,9}(?:泪|暖|亮了|感动|惊呆|惊讶|意外|哭)|(?:亮了|神操作|神配合|太意外|意想不到|竟然是|简直没想到|意外之喜|结果却|一语道破|没有想到|万万没想到|[.]{4}|[—_]{3})",
    r"(?:教[你您]|教大家|教会|妙招|小技巧|窍门|小秘诀|一招|支招|收藏|记住|小方法|揭秘|转存|揭开|提醒|千万|切勿|注意|小心|当心|谨防|别再|来学|告诉你|来听听|一文看|给出答案|划重点|请收好|一起来看|速览|看过来|戳|→|👇|看视频|有答案|答案在|细节|真相)",
    r"谁是|是谁|怎样|为什么|怎么|为何|有多|如何|有什么|多久|有多少|几个|何以|何时|哪几|哪些|多少|哪种|究竟|能否|怎么样|是否|到底|什么样|怎么办|是啥|看看.{0,10}啥|什么是|什么信号|说明什么|释放什么|哪[里个些]|为啥|是什么|意味着什么|啥情况|哪儿|哪位|怎么回事|猜一猜|猜猜|啥样|有没有|值得吗",
    r"为何|怎么|谁|哪里|哪[个种些]|为什么|能否|如何|到底|什么|几[条项件种个]|有何|有多|多少|何时|你见过|怎么|涉及|请查收|告诉你|揭秘|意外|竟然|太暖|太感|眼神|表情|动作|举动|几个字|这[样些么]|一[番个句]|小妙招|一幕|这个|最新消息|结果|处理|提示|信号|突然|定了|时间|答案|秘密|反应|亮了|发出|下[一1]秒",
]
RULES=[re.compile(p) for p in SLOTS]
COMPLETE=re.compile(r"[：:][^：:]{2,}|原来是|答案是|分别|例如|提醒[：:]|[一二三]是[，、]?|其实是|因为|比如|包括|由于|原因是|[，。、]即|[①②③]|如下|就是[一这]|关键是|早已|并未|已被|成功[获救]|通过.{0,8}实现|是因为|在于|有了答案")
NOINFO=re.compile(r"[，。！？]?(?:特约)?(?:发言人|国台办|外交部|[中美俄]方|外交部发言人|中国海警|使馆|警方|公安|商务部|国防部|本人|律师|官方|国台办发言人|中使馆|当事人|对方|政府|当地|国务院|部委).{0,6}(?:回应|通报|声明|发声|提醒|回应了|表态)[！。]*$|尚在调查|尚未查明|未确定|正在调查|原因不明|原因.{0,6}(?:调查|核查)中|后续情况|无人伤亡|注意安全|尚无定论")
SOCIAL=re.compile(r"(?:你|您).{0,8}(?:觉得|会不会|看好|怎么看|还敢|喜欢|想说|想去|选谁|期待|认识|心动|支持|有多久|听过|愿意|认为|会选|学会|懂了|还记得|准备好|赞同|想要|见过吗|看到了|知道吗|去过|会吗|爱了|认识吗)|谁还|谁会不|谁能不|你呢|你有没有|有同款|多少人的|评论区|打几分|留言|网友[：:]|谁说|谁不|谁敢|何必|怎能|哪里是|难道|岂|何尝|不香吗|哪有|不得不说|怎么能")
EMPH=re.compile(r"太|特别|特殊|大家|什么|揭秘|怎么办|如何|暖|让|感人|举动|举例|泪|可爱|惊|收到|给出|哭|有趣|亮|感动|令|原来|绝|了不起|心疼|笑|一次|逗|妙|佩服|感人|惊喜|破防|重要|转发|不许|记住|不要|建议|提醒|心碎|真相|当心|教|注意|安全|到底|以后|不能|关键|一个|有变|最|可以|担心|危险|需要|来听|学会|为啥|选择|知道|告诉|希望|从未|变化|一起来|真|限|提防|竟|必看|尽量|好消息|放心|特点")


def evidence(t):
    full=words(t)
    s=re.split("网友[说评称赞]*[:：]",full)[0] or full
    q=max(s.rfind("？"),s.rfind("?"))
    tail=s[q+1:] if q>=0 else ""
    quot=bool(re.search(r"“[^”]{3,}”",s))
    ans=bool(COMPLETE.search(s))
    listgiven=bool(re.search(r"[①②③]|[一二]是|分别|包括|、.{1,12}、",s))
    quoted=bool(re.search(r"“[^”]*[?？][^”]*”",s))
    rhetorical=bool(SOCIAL.search(s))
    closed=bool(NOINFO.search(s))
    deferred=bool(re.search(r"揭秘|揭晓|剧透|这样[回说做答]|听听|点开|[来去][看听]|你看|答案|教你|告诉你|一起看|详细|戳|给出|为你|解读|解答|解释|带你|为您|看视频|支招|→|👇",tail))
    answered=bool(COMPLETE.search(tail) or (len(tail)>=5 and re.search(r"不是|没有|有望|已经|原因|就是|这样做|取决于|得到|不要|原来|是|不必|为了|正在|其实|站在|当场",tail)))
    cues=[r.search(s) for r in RULES]
    f=[bool(m) for m in cues]
    feat=[len(s)/65,min(len(s),28)/28,quot,ans,listgiven,quoted,rhetorical,closed,
          deferred,answered,len(tail)/20,q>=0,q>=0 and not tail,full!=s,s.count("。"),
          s.count("，")/4,s.count("："),s.count("！")/3,s.count("？"),"#" in t,
          bool(EMPH.search(s)),bool(re.search(r"官方|外交部|国台办|中方|政府|发言人|发布|新华社|中国海警|企业|会议|中共|外交|习主席|总书记|发表|主席",s))]
    for match in cues:
        rest=s[match.end():] if match else ""
        feat.extend([bool(match),bool(match and len(rest)<12),bool(COMPLETE.search(rest)),
                     bool(match and not quot and not ans),bool(match and EMPH.search(s)),
                     bool(match and not listgiven),bool(match and len(s)<40)])
    feat.extend(f[i] and f[j] for i in range(9) for j in range(i))
    return feat


def structural(raw,fit,out,t):
    train_text=raw[fit]
    vv=b.TfidfVectorizer(analyzer="char",ngram_range=(1,3),min_df=2,sublinear_tf=True,dtype=np.float32)
    tf=vv.fit_transform([words(z) for z in train_text])
    tfout=vv.transform([words(z) for z in raw[out]])
    x=np.array([evidence(z) for z in raw],dtype="float32")
    bx=np.array([b.features(z) for z in raw],dtype="float32")
    y=t.y.values[fit].astype(int)
    weights=np.where(t.source.values[fit]=="second",1.3,1.)
    tree=b.HistGradientBoostingClassifier(max_iter=130,learning_rate=.058,l2_regularization=1.65,
         max_leaf_nodes=8,min_samples_leaf=12,random_state=SEED,early_stopping=False)
    lr=b.LogisticRegression(max_iter=700,C=2)
    mat=np.hstack([x,bx])
    def combo(a,tr):
        return b.hstack([b.csr_matrix(mat[a]*.42),tr*1.15],format="csr")
    with b.threadpool_limits(limits=2):
        tree.fit(mat[fit],y,sample_weight=weights)
        lr.fit(combo(fit,tf),y,sample_weight=weights)
    return .55*tree.decision_function(mat[out])+.45*lr.decision_function(combo(out,tfout))


def develop():
    if (OUT/"冻结.json").exists():
        raise ValueError("No further selection")
    check(json.loads((OUT/"复训.json").read_text()))
    _,t,raw,fit,out,s=final_data()
    with np.load(OUT/"定向复训.npz") as prev:
        if not np.array_equal(prev["fit"],t.row.values[fit]):
            raise ValueError("Training sample changed")
    logit=load_score("定向复训",s)
    struct=structural(raw,fit,out,t)
    methods={"定向复训":b.expit(logit),"语义加句式":b.expit(.38*logit+.62*struct)}
    results,choices=compare_dev(s,methods)
    save(results,"开发比较")
    print(results.to_string(index=False))
    x=results[results.part.eq("全部")].sort_values("f1",ascending=False,kind="stable")
    best=x.iloc[0].method
    rec=s[["id","row","video_id","account","month","source","mark"]].copy()
    rec["旧二版"]=s.retry_any.astype(int)
    for k,v in methods.items():
        rec[k]=choices[k][1]
        rec[k+"_score"]=v
    held=rec[rec.source.eq("test")].copy()
    if len(held)!=N or not np.array_equal(held.id,np.arange(1,N+1)):
        raise ValueError("Test ID mismatch")
    train_rec=rec[~rec.source.eq("test")].copy()
    train_rec["y"]=s.loc[train_rec.index,"y"].astype(int)
    save(train_rec,"开发预测")
    save(held,"候选预测")
    print("Preferred",best)


def freeze():
    if (OUT/"冻结.json").exists() or (OUT/"检验判读.txt").exists():
        raise ValueError("Already locked")
    check(json.loads((OUT/"复训.json").read_text()))
    d,t,raw,fit,out,s=final_data()
    sample=s[s.source.eq("test")]
    h=pd.read_csv(OUT/"候选预测.csv",dtype={"video_id":str})
    if len(sample)!=N or not np.array_equal(sample.video_id,h.video_id) or not np.array_equal(sample.row,h.row):
        raise ValueError("Mismatch with test frame")
    res=pd.read_csv(OUT/"开发比较.csv")
    winner=res[res.part=="全部"].sort_values("f1",ascending=False,kind="stable").iloc[0].method
    (OUT/"检验.tsv").write_text("".join(f"{i}\t{x}\n" for i,x in zip(sample.id,sample.caption)))
    files=["检验.tsv","候选预测.csv","开发比较.csv","开发预测.csv","复训.json","留出索引.csv"]
    lock=dict(method=winner,hashes=fingerprint(files))
    (OUT/"冻结.json").write_text(json.dumps(lock,ensure_ascii=False))
    print(winner,g.digest(OUT/"冻结.json"))


def paired(s,method,reps=5000,split_batch=False):
    """Stratified pairs bootstrap, keeping 15 observations in each outlet-year cell."""
    strata=["account",s.month.str[:4]]
    if split_batch:
        strata.append("batch")
    groups=list(s.groupby(strata,sort=True).indices.values())
    if len(groups)!=(112 if split_batch else 56) or any(len(x)!=PER_YEAR for x in groups):
        raise ValueError("Invalid test strata")
    rng=np.random.default_rng(SEED+2)
    y=s.y.to_numpy(dtype=int)
    marked=s.mark.to_numpy(dtype=bool)
    preds=[s[k].to_numpy(dtype=int) for k in ("旧二版",method)]
    mat=np.column_stack([np.column_stack([2*p*y,p+y])*mask[:,None] for mask in
        [np.ones(len(s),bool),~marked] for p in preds])
    sums=np.zeros((reps,mat.shape[1]),dtype=int)
    for cell in groups:
        idx=rng.choice(cell,(reps,PER_YEAR),replace=True)
        sums+=mat[idx].sum(axis=1)
    ratio=sums[:,::2]/np.maximum(sums[:,1::2],1)
    rows=[]
    for j,tag in [(0,"全部"),(2,"无问号")]:
        for name,score in [("旧二版",ratio[:,j]),(method,ratio[:,j+1]),("F1差值",ratio[:,j+1]-ratio[:,j])]:
            low,high=np.quantile(score,[.025,.975])
            rows.append(dict(part=tag,method=name,lo=low,hi=high))
    return pd.DataFrame(rows)


def audit():
    p=OUT/"冻结.json"
    if g.digest(p)!="c12662bbc2d4951cf9fcf669899bd94734e6af966dbb170389901a1db4673573":
        raise ValueError("Frozen selection changed")
    spec=json.loads(p.read_text())
    for f in ("复训.json","增补二.json","训练.json","抽样.json"):
        check(json.loads((OUT/f).read_text()))
    check(spec["hashes"])
    winner=spec["method"]
    raw=pd.read_csv(OUT/"检验.tsv",sep="\t",quoting=3,keep_default_na=False,names=["id","caption"])
    sel=pd.read_csv(OUT/"留出索引.csv",dtype={"video_id":str})
    s=pd.read_csv(OUT/"候选预测.csv",dtype={"video_id":str})
    if (len(s)!=N or not np.array_equal(s.id,np.arange(1,N+1)) or not s.id.equals(raw.id)
            or not s[sel.columns].equals(sel) or not s.video_id.is_unique
            or not s.mark.equals(raw.caption.str.contains(MARK))
            or not s[["旧二版",winner]].isin([0,1]).all().all()):
        raise ValueError("Frozen row mismatch")
    s["grade"]=labels(OUT/"检验判读.txt",N)
    s["y"]=s.grade.gt(0).astype(int)
    s["caption"]=raw.caption.str.replace(r"^(\s*[=+@-])",r"'\1",regex=True)
    s["error"]=np.select([s.y.gt(s[winner]),s.y.lt(s[winner])],["漏报","误报"],default="一致")
    s=s[["id","row","video_id","account","month","caption","mark","grade","y","旧二版",winner,winner+"_score","error"]]
    metrics=[]
    grades=[]
    for group,v in [("全部",s),("无问号",s[~s.mark]),("有问号",s[s.mark])]:
        for name in ["旧二版",winner]:
            metrics.append(dict(part=group,method=name,**metric(v,v[name])))
        for level,w in v.groupby("grade"):
            grades.append(dict(part=group,grade=level,n=len(w),old=w["旧二版"].sum(),new=w[winner].sum()))
    results=pd.DataFrame(metrics)
    breakdown=pd.DataFrame(grades)
    ci=paired(s,winner)
    save(results,"盲样验证")
    save(ci,"配对区间")
    save(breakdown,"分级检出")
    save(s,"逐条对照")
    save(s[s.error!="一致"],"盲判分歧")
    print(results.to_string(index=False),breakdown,ci,sep="\n")


def export():
    check(json.loads((OUT/"复训.json").read_text()))
    d,t,raw,fit,_,_=final_data()
    with np.load(OUT/"定向复训.npz") as saved:
        if not np.array_equal(t.row.values[fit],saved["fit"]):
            raise ValueError("Mismatched training index")
    m=t[t.source.isin(["second","supplement"])].copy()
    m["入训"]=m.index.isin(fit)
    m["批次"]=m.source.map({"supplement":1,"second":2})
    m["编号"]=m.groupby("批次").cumcount()+1
    m["账号"]=d.loc[m.row,"account"].values
    m["月份"]=d.loc[m.row,"month"].values
    m["文案"]=pd.Series(raw[m.index],index=m.index).str.replace(r"^(\s*[=+@-])",r"'\1",regex=True)
    m["等级"]=m.grade.astype(int)
    m["有无缺口"]=m.y.astype(int)
    m["样本层"]=m.stratum
    if (len(m)!=TRAIN_SIZE+SECOND or m.video_id.duplicated().any()
            or m.文案.str.contains(MARK).any() or not np.array_equal(m.等级.gt(0),m.有无缺口)):
        raise ValueError("Invalid export")
    fields=["批次","编号","video_id","账号","月份","文案","等级","有无缺口","样本层","入训"]
    save(m[fields],"补充编码")
    print(pd.crosstab([m.批次,m.入训],m.等级))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("step",choices=["prepare","train","compare","extra","retrain","develop","freeze","audit","export"])
    args=p.parse_args()
    if args.step=="prepare":
        prepare()
    elif args.step=="train":
        train()
    elif args.step=="compare":
        compare()
    elif args.step=="extra":
        extra()
    elif args.step=="retrain":
        retrain()
    elif args.step=="develop":
        develop()
    elif args.step=="freeze":
        freeze()
    elif args.step=="audit":
        audit()
    elif args.step=="export":
        export()


if __name__=="__main__":
    main()
