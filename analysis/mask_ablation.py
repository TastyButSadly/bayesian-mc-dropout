"""Effect of disabling input dropout at scoring time on four fixed XOR fits.

Both inference conditions consume the same random input and hidden masks.
All rankings are evaluated against the same full-dropout class predictions.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F
from diagnostics import xor_fit
from model_helpers import sample_training_points, class_one_probability, decompose, mc_probabilities


@torch.inference_mode()
def paired_scores(model,x,seed):
    x=torch.from_numpy(x)
    input_drop, linear, activation, hidden_drop, head=model.children()
    full,hidden_only=[],[]
    torch.manual_seed(seed)
    for _ in range(128):
        mask_x=F.dropout(torch.ones_like(x[:1]),p=input_drop.p,training=True)
        h_full=activation(linear(x*mask_x))
        h_plain=activation(linear(x))
        mask_h=F.dropout(torch.ones_like(h_full[:1]),p=hidden_drop.p,training=True)
        full.append(head(h_full*mask_h).softmax(-1))
        hidden_only.append(head(h_plain*mask_h).softmax(-1))
    return torch.stack(full),torch.stack(hidden_only)


def run(output):
    x=sample_training_points(8000,1,170533)
    oracle=class_one_probability(x,.005)
    y=np.random.default_rng(170534).random(len(x))<oracle
    ev=np.random.default_rng(541301).permutation(len(x))[2000:]
    ties=np.random.default_rng(541302).random(len(ev))
    near_axis=np.abs(x).min(1)<.25
    rows=[]
    for seed in range(42,46):
        net=xor_fit(seed);full,partial=paired_scores(net,x,seed+305)
        torch.testing.assert_close(full,mc_probabilities(net,x,seed=seed+305),atol=0,rtol=0)
        pred=full.double().mean(0).argmax(1).numpy()
        error=pred!=y
        rstar=np.where(pred==1,1-oracle,oracle)
        for name,draws in [('input + hidden',full),('hidden only',partial)]:
            _,scores=decompose(draws)
            score=scores['BALD']
            kept=np.argsort(score,kind='stable')[:1600]
            top80=ev[np.lexsort((ties,score[ev]))[:4800]]
            rows.append(dict(seed=seed,masks=name,oracle20=rstar[kept].mean(),
                 near_axis20=near_axis[kept].mean(),risk80=error[top80].mean(),
                 error_AUROC=roc_auc_score(error[ev],score[ev])))
    out=pd.DataFrame(rows)
    output.mkdir(exist_ok=True,parents=True)
    out.to_csv(output/'xor_mask_control.csv',index=False)
    print(out.groupby('masks').mean().round(5))

if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,default=Path('results'))
    run(cli.parse_args().output)
