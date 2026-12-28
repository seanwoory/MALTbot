import json, csv, glob
from math import gcd
from functools import reduce
import pyarrow.parquet as pq
import numpy as np

import os
BASE=os.path.dirname(os.path.abspath(__file__))
REPO=os.path.abspath(os.path.join(BASE,"..",".."))
def reduced_int(counts):
    ints={z:int(c) for z,c in counts.items() if c}
    g=reduce(gcd, ints.values())
    return tuple(sorted((z,v//g) for z,v in ints.items()))

# MPtrj compositions (unique mp_id)
mptrj_comp={}  # mp_id -> reduced comp tuple
rows=0
for fn in sorted(glob.glob(BASE+"/*.parquet")):
    t=pq.read_table(fn, columns=["mp_id","composition"])
    rows+=t.num_rows
    for mp_id, comp in zip(t.column("mp_id").to_pylist(), t.column("composition").to_pylist()):
        if mp_id not in mptrj_comp:
            mptrj_comp[mp_id]=reduced_int({z:c for z,c in enumerate(comp) if c})
    print(fn, t.num_rows, "cum unique mp_id", len(mptrj_comp))
mptrj_comps=set(mptrj_comp.values())
mptrj_systems=set(tuple(z for z,_ in c) for c in mptrj_comps)
print("MPtrj rows",rows,"unique mp_id",len(mptrj_comp),"unique reduced comps",len(mptrj_comps),"unique element systems",len(mptrj_systems))
json.dump(sorted([list(map(list,c)) for c in mptrj_comps]), open(BASE+"/mptrj_reduced_compositions.json","w"))

eform=json.load(open(BASE+"/eform_compositions.json"))
train_pool=json.load(open(BASE+"/fold0_train_pool.json"))["train_pool"]
split=json.load(open(os.path.join(REPO,"results/daily/2026-12-26/reference_frame/perf_mace_atomref_fold0_full/split_fold_0.json")))
val_ds=[train_pool[i] for i in split["fixed_val_indices"]]
inner_ds=[train_pool[i] for i in split["selected_train_indices"][:split["train_pool_size"]]]
def comp_of(i): return tuple(tuple(x) for x in eform[i]["comp"])
inner_comps=set(comp_of(i) for i in inner_ds)

pred_files={
 "seed42":os.path.join(REPO,"results/daily/2026-12-26/reference_frame/perf_mace_atomref_fold0_full/preds_val_fold_0.csv"),
 "seed43":os.path.join(REPO,"results/daily/2026-12-27/kaggle_seed43_44/perf_mace_atomref_fold0_full_seed43/preds_val_fold_0.csv"),
 "seed44":os.path.join(REPO,"results/daily/2026-12-27/kaggle_seed43_44/perf_mace_atomref_fold0_full_seed44/preds_val_fold_0.csv"),
}
y=None; preds={}
for k,p in pred_files.items():
    rows=list(csv.DictReader(open(p)))
    assert len(rows)==5000
    yt=np.array([float(r["y_true"]) for r in rows]); yp=np.array([float(r["y_pred"]) for r in rows])
    if y is None: y=yt
    else: assert np.allclose(y,yt)
    preds[k]=yp
preds["ensemble"]=np.mean([preds[k] for k in ("seed42","seed43","seed44")],axis=0)

val_comps=[comp_of(i) for i in val_ds]
masks={
 "comp_in_mptrj": np.array([c in mptrj_comps for c in val_comps]),
 "system_in_mptrj": np.array([tuple(z for z,_ in c) in mptrj_systems for c in val_comps]),
 "comp_in_inner_train": np.array([c in inner_comps for c in val_comps]),
}
rng=np.random.RandomState(42)
def stats(err, mask):
    out={}
    for name,m in [("in",mask),("out",~mask)]:
        e=err[m]
        if len(e)==0: out[name]={"n":0}; continue
        boot=[np.mean(np.abs(e[rng.randint(0,len(e),len(e))])) for _ in range(2000)] if len(e)>30 else []
        out[name]={"n":int(len(e)),"mae":float(np.mean(np.abs(e))),"bias":float(np.mean(e)),
                   "mae_ci95":[float(np.percentile(boot,2.5)),float(np.percentile(boot,97.5))] if boot else None}
    return out

result={"mptrj_rows":rows,"mptrj_unique_mp_id":len(mptrj_comp),"mptrj_unique_reduced_comps":len(mptrj_comps),
        "val_n":5000,"strata":{}}
for mname,mask in masks.items():
    result["strata"][mname]={"frac_in":float(mask.mean()),"by_model":{}}
    for model,yp in preds.items():
        result["strata"][mname]["by_model"][model]=stats(yp-y, mask)
    print(mname, "frac_in", round(float(mask.mean()),4),
          {m:(round(v["in"].get("mae",float('nan')),6), v["in"]["n"], round(v["out"].get("mae",float('nan')),6), v["out"]["n"]) for m,v in result["strata"][mname]["by_model"].items()})
# whole-dataset composition overlap (no test labels used; compositions only of fold0 pool+val reported, test excluded)
pool_comps=[comp_of(i) for i in train_pool]
result["fold0_pool_frac_comp_in_mptrj"]=float(np.mean([c in mptrj_comps for c in pool_comps]))
print("fold0 pool comp overlap frac", result["fold0_pool_frac_comp_in_mptrj"])
json.dump(result, open(BASE+"/leakage_stratification.json","w"), indent=2)
print(json.dumps(result,indent=2)[:4000])
