"""Reproduce the finite-batch certification and error-ranking diagnostics.

Run with --dataset XOR, MNIST, Fashion-MNIST or KMNIST. All selection thresholds
use calibration labels only. Oracle and evaluation labels are used for analysis.
"""
import argparse
import gzip
import hashlib
import struct
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr
import torch

from model_helpers import (
    class_one_probability, decompose, digit_fit, fit_classifier,
    mc_probabilities, sample_training_points,
)

GRID = np.arange(5, 101, 5) / 100
KMNIST_SHA256 = {
    'test-imgs':'692d824896bec8f3c357ebf7a0fe904ed67ac632ce953d0b58f7fbef7bb27d87',
    'test-labels':'660f13a4705431ea2a6391c41ecbe384cd0d932c595a101ec4f3b8989e785046',
    'train-imgs':'11d69e17c8fd294905864aef177fd10c2185e5a3655f4da03d72ea5a64c17a72',
    'train-labels':'a325c877035602cb9b9ba54f4194a2a1b5f718026a463db5b5e0cdc124c03720',
}
FIXED_RULES = ("Det", "MC", "BALD")
FASHION = {
    'train-images-idx3-ubyte.gz': '8d4fb7e6c68d591d4c3dfef9ec88bf0d',
    'train-labels-idx1-ubyte.gz': '25c81989df183df01b3e8a0aad5dffbe',
    't10k-images-idx3-ubyte.gz': 'bef4ecab320f06d8554ea6380940ec79',
    't10k-labels-idx1-ubyte.gz': 'bb300cfdad3c16e7a12a480ee83cd310',
}


def fetch(path, url):
    if not path.is_file():
        path.parent.mkdir(exist_ok=True, parents=True)
        temp = path.with_name(path.name + '.part')
        urlretrieve(url, temp)
        temp.replace(path)
    return path


def load_images(name, root):
    if name == 'MNIST':
        path = fetch(root/'mnist.npz', 'https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz')
        if hashlib.sha256(path.read_bytes()).hexdigest() != '731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1':
            raise ValueError('Unexpected MNIST checksum')
        with np.load(path) as data:
            return tuple(data[key] for key in ('x_train','y_train','x_test','y_test'))
    arrays = []
    if name == 'KMNIST':
        for key in ('train-imgs','train-labels','test-imgs','test-labels'):
            file = f'kmnist-{key}.npz'
            path = fetch(root/'kmnist'/file, 'https://codh.rois.ac.jp/kmnist/dataset/kmnist/'+file)
            if hashlib.sha256(path.read_bytes()).hexdigest() != KMNIST_SHA256[key]:
                raise ValueError('Unexpected KMNIST checksum')
            with np.load(path) as data:
                arrays.append(data['arr_0'])
    elif name == 'Fashion-MNIST':
        for file, digest in FASHION.items():
            path = fetch(root/'fashion_mnist'/file,
                         'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/'+file)
            if hashlib.md5(path.read_bytes()).hexdigest() != digest:
                raise ValueError('Unexpected Fashion-MNIST checksum')
            with gzip.open(path, 'rb') as stream:
                magic, n = struct.unpack('>II', stream.read(8))
                shape = (n, *struct.unpack('>II', stream.read(8))) if magic == 2051 else (n,)
                arrays.append(np.frombuffer(stream.read(), np.uint8).reshape(shape))
    else:
        raise ValueError(name)
    return tuple(arrays)


def upper_remaining(population, sampled, errors, alpha):
    """Exact one-sided bound on the error fraction in the unlabelled remainder."""
    if population == sampled:
        return np.nan
    lo, hi = errors, errors + population - sampled
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if hypergeom.cdf(errors, population, mid, sampled) > alpha:
            lo = mid
        else:
            hi = mid - 1
    return (lo - errors) / (population - sampled)


def xor_fit(seed):
    x = np.vstack([sample_training_points(50, 1, seed), sample_training_points(1536, 1, seed+1000)])
    y = (np.random.default_rng(seed+2000).random(len(x)) < class_one_probability(x,.005)).astype('int64')
    rng = np.random.default_rng(seed+700)
    ids, pool = np.arange(50), np.arange(50, len(x))
    for _ in range(5):
        chosen = rng.choice(pool, 30, replace=False)
        ids = np.r_[ids, chosen]
        pool = pool[~np.isin(pool, chosen)]
    return fit_classifier(x[ids], y[ids], 32, seed=seed+5100, epochs=300)


def get_scores(model, x, seed):
    with torch.inference_mode():
        det = model(torch.from_numpy(x)).softmax(dim=-1).numpy()
    mc, u = decompose(mc_probabilities(model, x, seed=seed))
    scores = {'Det':1-det.max(1), 'MC':u['Confidence'], 'BALD':u['BALD'],
              'Predictive entropy':u['Entropy'], 'Conditional entropy':u['Conditional']}
    return det, mc, scores


def diagnostics(dataset, root, output):
    is_xor = dataset == 'XOR'
    seeds = range(42, 46 if is_xor else 52)
    if is_xor:
        x = sample_training_points(8000, 1, 170533)
        oracle = class_one_probability(x, .005)
        truth = (np.random.default_rng(170534).random(len(x)) < oracle).astype(int)
    else:
        train, labels, test, targets = load_images(dataset, root)
        assert (len(train),len(test),train.shape[1:])==(60000,10000,(28,28))
        hold = np.random.default_rng(830).choice(len(test),2000,replace=False)
        batch = np.setdiff1d(np.arange(len(test)),hold)
        x = test[batch].reshape(len(batch),-1).astype('float32')/255
        truth = targets[batch]
    cal, ev = np.split(np.random.default_rng(541301).permutation(len(x)),[2000])
    ties = np.random.default_rng(541302).random(len(ev))
    alpha = .05 / (len(GRID)*len(FIXED_RULES)*len(seeds))
    thresholds, summaries, swaps, risks, class_swaps = [], [], [], [], []
    cached_mc, cached_bald, cached_error = [], [], []
    for seed in seeds:
        if is_xor:
            model = xor_fit(seed)
            inference_seed = seed+305
        else:
            rng = np.random.default_rng(seed)
            ids = np.concatenate([rng.choice(np.flatnonzero(labels==j),50,replace=False) for j in range(10)])
            ids = rng.permutation(ids)
            model = digit_fit(train[ids].reshape(500,784).astype('float32')/255,
                              labels[ids].astype('int64'),seed+4100)
            inference_seed = seed+304
        det, mc, scores = get_scores(model, x, inference_seed)
        det_y, mc_y = det.argmax(1), mc.argmax(1)
        mc_error = mc_y != truth
        cached_mc.append(np.lexsort((ties, scores['MC'][ev])))
        cached_bald.append(np.lexsort((ties, scores['BALD'][ev])))
        cached_error.append(mc_error[ev])
        accepted_sets = {}
        for name, score in scores.items():
            pred = det_y if name=='Det' else mc_y
            error = pred != truth
            order = np.lexsort((ties, score[ev]))
            k = len(ev)*4//5
            accepted_sets[name] = ev[order[:k]]
            risk = np.cumsum(error[ev][order])/np.arange(1,len(order)+1)
            for percentile in range(5,101,5):
                risks.append([dataset, seed, name, percentile, risk[len(order)*percentile//100-1]])
            grid_rows = []
            if name in FIXED_RULES:
                for level in GRID:
                    cutoff = np.quantile(score,level,method='inverted_cdf')
                    keep = score <= cutoff
                    n, m = int(keep.sum()), int(keep[cal].sum())
                    e = int(error[cal][keep[cal]].sum())
                    upper = upper_remaining(n,m,e,alpha)
                    true_risk = error[ev][keep[ev]].mean()
                    oracle_risk = np.mean(np.where(pred[ev]==1,1-oracle[ev],oracle[ev])[keep[ev]]) if is_xor else np.nan
                    row = dict(dataset=dataset,seed=seed,rule=name,level=level,cal_n=m,cal_e=e,
                               eval_n=n-m,upper=upper,risk=true_risk,oracle=oracle_risk)
                    grid_rows.append(row)
                thresholds.extend(grid_rows)
            passed = [r for r in grid_rows if r['upper']<=.05]
            certified = max((r['eval_n'] for r in passed),default=0) if grid_rows else np.nan
            safe_fifth = np.argsort(score,kind='stable')[:len(score)//5]
            summaries.append(dict(dataset=dataset,seed=seed,rule=name,risk80=risk[k-1],
                 risk80_det_labels=(det_y[ev][order[:k]]!=truth[ev][order[:k]]).mean(),
                 aurc=risk.mean(), full_error=error[ev].mean(), certified_per_1000=certified*1000/len(ev),
                 best_bound=min((r['upper'] for r in grid_rows),default=np.nan),
                 argmax_change=(det_y[ev]!=mc_y[ev]).mean(),rho_to_mc=spearmanr(score[ev],scores['MC'][ev]).statistic,
                 near_axis20=(np.abs(x[safe_fifth]).min(1)<.25).mean() if is_xor else np.nan,
                 bayes20=np.minimum(oracle[safe_fifth],1-oracle[safe_fifth]).mean() if is_xor else np.nan,
                 oracle20=np.where(pred[safe_fifth]==1,1-oracle[safe_fifth],oracle[safe_fifth]).mean() if is_xor else np.nan))
        a,b = accepted_sets['BALD'],accepted_sets['MC']
        only_a,only_b = np.setdiff1d(a,b),np.setdiff1d(b,a)
        assert len(only_a)==len(only_b)
        ea,eb = mc_error[only_a].sum(),mc_error[only_b].sum()
        assert ea-eb==mc_error[a].sum()-mc_error[b].sum()
        swaps.append(dict(dataset=dataset,seed=seed,n_swap=len(only_a),err_bald_only=ea,
                          err_mc_only=eb,denominator=len(a),n_same=np.intersect1d(a,b).size))
        for cl in np.unique(truth):
            class_swaps.append([dataset,seed,int(cl),int(np.sum(mc_error[only_a]&(truth[only_a]==cl))),
                                int(np.sum(mc_error[only_b]&(truth[only_b]==cl)))])
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/f'{dataset}_rankings.npz', truth=truth[ev],
                        order_mc=np.asarray(cached_mc,dtype='int32'),order_bald=np.asarray(cached_bald,dtype='int32'),
                        error=np.array(cached_error))
    for tag,table in [('scores',pd.DataFrame(summaries)),('swaps',pd.DataFrame(swaps)),
                      ('thresholds',pd.DataFrame(thresholds)),
                      ('curves',pd.DataFrame(risks,columns=['dataset','seed','rule','coverage_percent','risk'])),
                      ('class_swaps',pd.DataFrame(class_swaps,columns=['dataset','seed','class_id','err_bald_only','err_mc_only']))]:
        table.to_csv(output/f'{dataset}_{tag}.csv',index=False)
    print(pd.DataFrame(summaries).groupby('rule')[['risk80','certified_per_1000','best_bound','oracle20','near_axis20']].mean().round(5))
    print(pd.DataFrame(swaps).mean(numeric_only=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',required=True,choices=['XOR','MNIST','Fashion-MNIST','KMNIST'])
    parser.add_argument('--data',type=Path,default=Path('data'))
    parser.add_argument('--output',type=Path,default=Path('results'))
    args=parser.parse_args()
    diagnostics(args.dataset,args.data,args.output)
