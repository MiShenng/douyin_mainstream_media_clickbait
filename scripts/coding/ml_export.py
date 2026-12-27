"""Create a row-complete research table and separate historical vs. forward validation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (f1_score,cohen_kappa_score,accuracy_score,average_precision_score,
                             brier_score_loss,roc_auc_score,confusion_matrix)
from ml_panel import OUT,frame,save,SEED,DB
from ml_encode import folds,load_labels, V,N,DEFAULT_MODEL,digest
from seven_validate import metrics


def fold_data(f,signature):
    models={s:np.zeros((len(f),9),float) for s in ("baseline","neural")}
    for i in range(N):
        with np.load(OUT/f"fold{i}.npz") as bundle:
            ids=bundle["row"]
            if signature!=bundle["sig"].item() or not np.array_equal(np.flatnonzero(f==i),ids):
                raise ValueError(f"Fold identity mismatch {i}")
            for model,y in models.items():
                y[ids]=bundle[model]
    for y in models.values():
        if not (np.isfinite(y).all() and y.min()>=0 and y.max()<=1
                and np.allclose(y[:,:4].sum(1),1,atol=1e-5) and np.allclose(y[:,5:].sum(1),1,atol=1e-5)):
            raise ValueError("Incomplete or invalid outputs")
    models["ensemble"]=(models["baseline"]+models["neural"])/2
    return models


def calibrate(y,scores):
    x=logit(np.clip(scores,1e-6,1-1e-6)).reshape(-1,1)
    platt=LogisticRegression(C=10,random_state=SEED).fit(x,y)
    phat=platt.predict_proba(x)[:,1]
    cuts=np.arange(10,81,1)/100
    truth=np.asarray(y)[:,None]
    pred=phat[:,None]>=cuts
    fscore=2*(pred*truth).sum(0)/(truth.sum()+pred.sum(0))
    cut=cuts[np.argmax(fscore)]
    return platt,cut


def apply_scores(y,z,f):
    score=np.zeros(len(y))
    threshold=np.zeros(len(y))
    records=[]
    valid=z.role.isin(["prior","train"]) & z.gap.notna()
    for k in range(N):
        train=z[valid & (z.fold!=k)]
        q=np.flatnonzero(f==k)
        if not (f[train.row]!=k).all():
            raise ValueError("Calibration leakage")
        fit,cut=calibrate(train.gap.to_numpy(),y[train.row,4])
        x=logit(np.clip(y[q,4],1e-6,1-1e-6)).reshape(-1,1)
        score[q]=fit.predict_proba(x)[:,1]
        threshold[q]=cut
        records.append(dict(fold=k,n=len(train),n_positive=int(train.gap.sum()),cut=cut,
                            slope=fit.coef_[0,0],intercept=fit.intercept_[0]))
    intensity=np.clip(y[:,:4]@np.arange(4)/3,0,1)
    level=np.argmax(y[:,:4],axis=1)
    val=V[np.argmax(y[:,5:],axis=1)]
    has_emotion=(y[:,0]<.5).astype(int)
    gap=(score>=threshold).astype(int)
    return pd.DataFrame(dict(emotion=intensity,emotion_mode=level,has_emotion=has_emotion,
                        valence=val,valence_confidence=y[:,5:].max(1),gap_score=score,gap_cut=threshold,
                        gap=gap,joint=gap*has_emotion,interaction=gap*intensity)),pd.DataFrame(records)


def validate(z,pred):
    e=z.emotion.to_numpy()
    g=z.gap.notna().to_numpy()
    y=z.gap.to_numpy()[g].astype(int)
    v=z.valence.ne("U").to_numpy()
    p=pred.iloc[z.row]
    pe=p.emotion.to_numpy()
    result=metrics(e,pe,"emotion")
    result["pass_e"]=result.pop("passed")
    gap=p.gap.to_numpy()[g]
    result.update(metrics(y,gap,"gap"))
    result["pass_g"]=result.pop("passed")
    ps=p.gap_score.to_numpy()[g]
    result.update(dict(n=len(z),gap_n=len(y),pearson=np.corrcoef(e,pe)[0,1],
        bias_e=np.mean(pe-e),ref_e=np.mean(e),model_e=np.mean(pe),
        ref_gap=y.mean(),model_gap=gap.mean(),avg_score=ps.mean(),
        brier=brier_score_loss(y,ps),ap=average_precision_score(y,ps),auc=roc_auc_score(y,ps),
        val_acc=accuracy_score(z.valence.to_numpy()[v],p.valence.to_numpy()[v]),
        val_macro_f1=f1_score(z.valence.to_numpy()[v],p.valence.to_numpy()[v],labels=list(V),average="macro",zero_division=0),
        any_emotion_f1=f1_score(e>0,p.has_emotion,zero_division=0),
        joint_f1=f1_score((e[g]>0)*y,p.joint.to_numpy()[g],zero_division=0)))
    result.update(dict(zip(["tn","fp","fn","tp"],confusion_matrix(y,gap,labels=[0,1]).ravel())))
    return result


def agreement(z):
    certain=z.gA.isin(["0","1"])&z.gB.isin(["0","1"])
    return dict(n=len(z),gap_agree=z.gap.notna().sum(),gap_valid=certain.sum(),
        kappa_gap=cohen_kappa_score(z.gA[certain],z.gB[certain]),
        emotion_agree=sum(z.eA==z.eB),kappa_e=cohen_kappa_score(z.eA,z.eB,labels=[0,1,2,3],weights="linear"),
        kappa_v=cohen_kappa_score(z.vA,z.vB))


def export():
    d,_=frame()
    info=json.loads((OUT/"panel.json").read_text())
    if digest(DB)!=info["db"] or any(digest(OUT/p)!=info[p] for p in ("议题.csv","九类.csv","index.csv","blind.tsv")):
        raise ValueError("Data changed")
    z=load_labels(d)
    f=folds(d,z)
    z["fold"]=f[z.row]
    key="".join(digest(p) for p in [OUT/"panel.json",OUT/"双判索引.csv",DEFAULT_MODEL/"model.safetensors",
                                     Path(__file__).with_name("ml_encode.py")])
    if (OUT/"folds.sha").read_text()!=key:
        raise ValueError("Model inputs changed")
    old=pd.read_csv(OUT/"双判索引.csv",dtype={"video_id":str,"gA":str,"gB":str})
    check=["video_id","row","role","id","eA","eB","vA","vB","gA","gB","fold"]
    pd.testing.assert_frame_equal(z[check],old[check],check_dtype=False)
    models=fold_data(f,key)
    z["account"]=d.account.to_numpy()[z.row]
    z["month"]=d.month.to_numpy()[z.row]
    dev=z[z.role.isin(["prior","train"])]
    test=z[z.role=="test2026"]
    sets={"历史分层折外":dev,"2026独立盲样":test}
    scores=[]
    calibration=[]
    results={}
    for model,values in models.items():
        pred,log=apply_scores(values,z,f)
        calibration.append(log.assign(model=model))
        results[model]=pred
        for group,ref in sets.items():
            scores.append(dict(window=group,model=model,**validate(ref,pred)))
    save(pd.DataFrame(scores),"模型评估.csv")
    save(pd.concat(calibration,ignore_index=True),"阈值校准.csv")
    save(pd.DataFrame([dict(window=g,**agreement(s)) for g,s in {**sets,"富集":z[z.role=="extra"]}.items()]),"判读一致性.csv")
    print(pd.DataFrame(scores)[["window","model","n","kappa","mae","f1","precision","recall","pass_e","pass_g"]].to_string(),flush=True)
    p=results["ensemble"].copy()
    for model,suffix in [("baseline","base"),("neural","neural")]:
        for name in ["gap","emotion","gap_score","valence"]:
            p[name+"_"+suffix]=results[model][name]
    p["gap_disagree"]=p.gap_neural.ne(p.gap_base).astype(int)
    p["emotion_delta"]=abs(p.emotion_neural-p.emotion_base)
    p["gap_margin"]=abs(p.gap_score-p.gap_cut)
    p["emotion_disagree"]=p.emotion_delta.ge(1/3).astype(int)
    p["fold"]=f
    p["long_text_flag"]=d.title_length.gt(254).astype(int)
    for name in ("议题.csv","九类.csv"):
        part=pd.read_csv(OUT/name,dtype={"video_id":str})
        if not np.array_equal(part.video_id,d.video_id):
            raise ValueError("Misaligned "+name)
        p=pd.concat([p,part.drop(columns="video_id")],axis=1)
    p=pd.concat([d.drop(columns=["title_clean","text","group"]),p],axis=1)
    if len(p)!=186284 or not p.video_id.is_unique or p[["emotion","gap","joint","valence","gap_score"]].isna().any().any():
        raise ValueError("Bad export")
    p["role"]=p.video_id.map(z.set_index("video_id").role).fillna("unlabelled")
    save(p,"模型数据.csv")
    p["escaped"]=d.title_clean.str.match(r"^[=+@-]").astype(int)
    p["caption"]=d.title_clean.where(p.escaped.eq(0),"'"+d.title_clean)
    p["url"]="https://www.douyin.com/video/"+p.video_id
    head=["account","month","video_id","caption","emotion","gap","gap_score","valence","joint",
          "interaction","like_display","gap_disagree","emotion_delta","topic","url"]
    save(p[head+[x for x in p if x not in head]],"七家全量编码.csv")
    z["interaction"]=z.gap*z.emotion
    z["joint"]=z.gap*z.emotion.gt(0)
    audit=z.drop(columns=["account","month","group","fold","role","row"]).rename(
               columns={k:"ref_"+k for k in ("emotion","gap","valence","interaction","joint")})
    save(p.merge(audit,on="video_id",validate="1:1"),"双判与预测核查.csv")
    for group,ref in sets.items():
        rows=[]
        for a,b in ref.groupby("account"):
            ok=b.gap.notna()
            sub=p.iloc[b.row]
            rows.append(dict(account=a,n=len(b),num_gap=ok.sum(),ref_g=b.gap.mean(),
                    ml_g=sub.gap.to_numpy()[ok].mean(),ref_e=b.emotion.mean(),ml_e=sub.emotion.mean(),
                    mae=np.mean(abs(sub.emotion.to_numpy()-b.emotion.to_numpy())),
                    ref_positive=b.gap.sum(),pred_positive=sub.gap.to_numpy()[ok].sum()))
        save(pd.DataFrame(rows),group+"分账号.csv")
    summaries=[]
    for a,q in list(p.groupby("account"))+[("全部",p)]:
        summaries.append(dict(account=a,videos=len(q),like_n=q.like_display.count(),scaled=(q.display_type=="scaled").sum(),
             id_proxy=(q.month_source=="id_proxy").sum(),gap_n=q.gap.sum(),gap_rate=q.gap.mean(),
             emotion=q.emotion.mean(),joint=q.joint.mean(),score=q.gap_score.mean(),
             model_gap_diff=q.gap_disagree.sum(),model_e_diff=q.emotion_disagree.sum(),
             clickbait=q.clickbait.mean(),strict=q.strict.mean(),long_text=q.long_text_flag.sum()))
    summary=pd.DataFrame(summaries)
    save(summary,"编码概况.csv")
    print(summary.tail(1).to_string(index=False))
    print("Done",len(p),flush=True)


if __name__=="__main__":
    export()
