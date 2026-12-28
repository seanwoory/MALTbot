import os
BASE=os.path.dirname(os.path.abspath(__file__))
REPO=os.path.abspath(os.path.join(BASE,'..','..'))
import json, csv, random
# sklearn KFold(n_splits=5, shuffle=True, random_state=18012019) reimplementation via numpy if available
import numpy as np
# sklearn shuffle uses RandomState permutation
idx = np.random.RandomState(18012019).permutation(132752)
folds = np.array_split(idx, 5)
test0 = set(folds[0].tolist())
train_pool = [i for i in range(132752) if i not in test0]  # sklearn train indices sorted order
print(len(train_pool), len(test0))
eform = json.load(open(os.path.join(BASE,"eform_compositions.json")))
split = json.load(open(os.path.join(REPO,"results/daily/2026-12-26/reference_frame/perf_mace_atomref_fold0_full/split_fold_0.json")))
val_idx = split["fixed_val_indices"]
preds = list(csv.DictReader(open(os.path.join(REPO,"results/daily/2026-12-26/reference_frame/perf_mace_atomref_fold0_full/preds_val_fold_0.csv"))))
errs=[]
for pos, vi in enumerate(val_idx):
    ds_i = train_pool[vi]
    errs.append(abs(eform[ds_i]["e_form"] - float(preds[pos]["y_true"])))
print("max |e_form - y_true| over val:", max(errs), "mean", sum(errs)/len(errs))
json.dump({"train_pool": train_pool}, open(os.path.join(BASE,"fold0_train_pool.json"),"w"))
