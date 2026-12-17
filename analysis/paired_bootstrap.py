"""Stratified paired bootstrap of risk(BALD) - risk(MC confidence) at 80%.

Condition on the fitted models, score draws and empirical class counts. Use
the same sampled test cases for every model and score; rerank at each draw.
The percentile interval describes test-case variability only.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def compare(rankings, seed=20261214, B=1000):
    with np.load(rankings) as dat:
        error, y = dat['error'],dat['truth']
        orders=[dat['order_bald'],dat['order_mc']]
    n=len(y); k=4*n//5
    groups=[np.flatnonzero(y==cl) for cl in np.unique(y)]
    ordered_errors=[np.take_along_axis(error,order,axis=1) for order in orders]
    rng=np.random.default_rng(seed); deltas=[]
    for _ in range(B):
        ids=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups])
        count=np.bincount(ids,minlength=n)
        totals=[]
        for order, ranked_errors in zip(orders,ordered_errors):
            weights=count[order]
            before=np.cumsum(weights,axis=1)-weights
            accepted=np.minimum(weights,np.maximum(0,k-before))
            assert np.all(accepted.sum(axis=1)==k)
            totals.append(np.mean((accepted*ranked_errors).sum(axis=1))/k)
        deltas.append(100*(totals[0]-totals[1]))
    effect=100*(ordered_errors[0][:,:k].mean()-ordered_errors[1][:,:k].mean())
    lo,hi=np.quantile(deltas,[.025,.975])
    return effect,lo,hi


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('results'))
    output=parser.parse_args().output
    data=[]
    for dataset in ['XOR','MNIST','Fashion-MNIST','KMNIST']:
        data.append([dataset,*compare(output/f'{dataset}_rankings.npz')])
    df=pd.DataFrame(data,columns=['dataset','delta_pp','lo','hi'])
    print(df.to_string(index=False));df.to_csv(output/'case_bootstrap.csv',index=False)
