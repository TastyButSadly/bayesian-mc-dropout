"""Matched feedback schedules. Pool labels are used only after querying.
Reproduce with: python acquisition_check.py --dataset {MNIST,XOR} --seed 42 ...
Test examples are shared within a dataset; selection never reads their labels.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from diagnostics import load_images
from model_helpers import (class_one_probability, sample_training_points, mc_probabilities,
                           fit_classifier, digit_fit, nll_per_point, decompose)


def trial(dataset, seed, root, out):
    if dataset=='MNIST':
        tr, labels, te, ys = load_images('MNIST', root)
        rng=np.random.default_rng(seed)
        perm=rng.permutation(len(labels))
        pool_ids,reserve=perm[:2000],perm[2000:]
        classes=[reserve[labels[reserve]==j] for j in range(10)]
        ids=np.concatenate([a[:10] for a in classes])
        slots=np.flatnonzero(labels[ids]==8)[2:]
        others=rng.choice([0,1,2,3,4,5,6,7,9],8,replace=False)
        ids[slots]=[classes[j][10] for j in others]
        order=np.random.default_rng(seed+5000).permutation(100)
        all_ids=np.r_[ids[order],pool_ids]
        x=tr[all_ids].reshape(len(all_ids),-1).astype('float32')/255
        y=labels[all_ids].astype('int64')
        test_ids=np.random.default_rng(830).choice(len(ys),2000,replace=False)
        xt=te[test_ids].reshape(len(test_ids),-1).astype('float32')/255
        yt=ys[test_ids];sub=yt==8
        major=list(range(100,501,50))
        fit_fn=lambda a,b,s:digit_fit(a,b,s,width=128)
        rules=['Random','Entropy','Conditional','BALD']
        stop_single=500
    else:
        outer=sample_training_points(45,0,seed)
        inner=np.random.default_rng(seed+3000).uniform(0,2,(5,2)).astype('float32')
        x=np.vstack([outer,inner,sample_training_points(1536,1,seed+1000)])
        y=(np.random.default_rng(seed+2000).random(len(x))<class_one_probability(x,.005)).astype('int64')
        xt=sample_training_points(500,1,942)
        yt=(np.random.default_rng(943).random(500)<class_one_probability(xt,.005)).astype('int64')
        sub=(xt>0).all(1)
        major=list(range(50,200,12))+[200]
        fit_fn=lambda a,b,s:fit_classifier(a,b,32,seed=s,epochs=300)
        rules=['Random','Entropy','BALD']
        stop_single=200
    pool0=np.arange(major[0],len(x))
    # A pre-drawn random order gives exactly the same random acquisitions at matched budgets.
    random_path=[];left=pool0.copy()
    rand=np.random.default_rng(seed+(700 if dataset=='MNIST' else 500))
    for m in np.diff(major):
        chosen=rand.choice(left,m,replace=False)
        random_path.extend(chosen)
        left=left[~np.isin(left,chosen)]
    records=[];queries=[]
    for rule in rules:
        for step in ([major[1]-major[0]] if rule=='Random' else [major[1]-major[0],1]):
            last=stop_single if step==1 else major[-1]
            idx=np.arange(major[0]);pool=pool0.copy()
            while True:
                budget=len(idx)
                rnd=major.index(budget) if budget in major else len(major)+budget-major[0]
                fit_seed=seed+100+(1000*rnd if dataset=='MNIST' else 0)
                model=fit_fn(x[idx],y[idx],fit_seed)
                if budget in major:
                    mc_seed=seed+(300 if dataset=='MNIST' else 200)+rnd
                    prob=mc_probabilities(model,xt,seed=mc_seed).double().mean(0).numpy()
                    correct=prob.argmax(1)==yt
                    records.append(dict(dataset=dataset,seed=seed,rule=rule,batch=step,labels=budget,
                                        acc=correct.mean(),nll=nll_per_point(prob,yt).mean(),
                                        subgroup=correct[sub].mean()))
                if budget==last:break
                size=min(step,last-budget)
                if rule=='Random':
                    j=budget-major[0]
                    chosen=np.array(random_path[j:j+size])
                else:
                    mc_seed=seed+(600 if dataset=='MNIST' else 200)+rnd
                    _,scores=decompose(mc_probabilities(model,x[pool],seed=mc_seed))
                    chosen=pool[np.argsort(-scores[rule],kind='stable')[:size]]
                for j in chosen:
                    queries.append(dict(dataset=dataset,seed=seed,rule=rule,batch=step,labels_before=budget,
                                        pool_index=int(j-major[0]),revealed_label=int(y[j]),
                                        in_region=(int(np.all(x[j]>0)) if dataset=='XOR' else int(y[j]==8))))
                idx=np.r_[idx,chosen];pool=pool[~np.isin(pool,chosen)]
                assert not np.intersect1d(idx,pool).size and len(np.unique(idx))==len(idx)
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(records).to_csv(out/f'acquisition_{dataset}_{seed}.csv',index=False)
    pd.DataFrame(queries).to_csv(out/f'queries_{dataset}_{seed}.csv',index=False)
    print(f'{dataset} seed {seed} complete',flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--dataset',choices=['MNIST','XOR'],required=True)
    cli.add_argument('--seed',type=int,required=True)
    cli.add_argument('--data',type=Path,default=Path('data'))
    cli.add_argument('--output',type=Path,default=Path('results'))
    args=cli.parse_args()
    trial(args.dataset,args.seed,args.data,args.output)
