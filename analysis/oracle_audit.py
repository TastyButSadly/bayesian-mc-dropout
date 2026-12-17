"""Finite-design Brier decomposition on a 41 by 41 XOR grid."""
import numpy as np
import pandas as pd
import torch
from model_helpers import class_one_probability, sample_training_points, fit_classifier, mc_probabilities, decompose, entropy
EXPERIMENT_SEEDS = range(42, 46)
# Crossed training sets and fitting seeds. Common evaluation grid and matched inputs.
audit_grid = np.linspace(-2, 2, 41, dtype=np.float32)
audit_x = np.stack(np.meshgrid(audit_grid, audit_grid), axis=-1).reshape(-1,2)
audit_cases = [("MLP",32,.005), ("Linear",0,.005), ("Ambiguous MLP",32,.10)]
data_ids = range(len(EXPERIMENT_SEEDS))
fit_ids = range(len(EXPERIMENT_SEEDS))

def audit_case(width, eta):
    target = class_one_probability(audit_x,eta).astype(float)
    ref = torch.from_numpy(np.column_stack([1-target,target]))
    true_h = entropy(ref).numpy()
    means, within, cond, info = [], [], [], []
    for d in data_ids:
        x = sample_training_points(200, 1., 8000+d)
        u = np.random.default_rng(9000+d).random(len(x))
        y = (u < class_one_probability(x,eta)).astype(np.int64)
        for j in fit_ids:
            model = fit_classifier(x,y,width,seed=10000+j,epochs=300)
            draws = mc_probabilities(model,audit_x,seed=11000+10*d+j)
            p,score = decompose(draws)
            means.append(p[:,1])
            within.append(draws[:,:,1].double().var(0,unbiased=False).numpy())
            cond.append(score["Conditional"])
            info.append(score["BALD"])
    def cube(a):
        return np.array(a).reshape(len(data_ids),len(fit_ids),-1)
    q = cube(means)
    bias2 = (q.mean((0,1))-target)**2
    data_var = q.mean(1).var(0)
    fit_var = q.var(1).mean(0)
    mse = ((q-target)**2).mean((0,1))
    np.testing.assert_allclose(mse,bias2+data_var+fit_var,atol=1e-12)
    # Direct empirical error for each Bernoulli outcome, integrated over the oracle.
    brier = (target*(1-q)**2+(1-target)*q**2).mean((0,1))
    np.testing.assert_allclose(brier,target*(1-target)+mse,atol=1e-12)
    return {"Oracle entropy":true_h,"Conditional":np.mean(cond,0),
            "BALD":np.mean(info,0),"Squared bias":bias2,
            "Dataset variance":data_var,"Fit variance":fit_var,
            "Mask variance":np.mean(within,0),"Excess Brier":mse}

if __name__ == '__main__':
    from pathlib import Path
    output = Path('results')
    output.mkdir(exist_ok=True)
    audit = {name: audit_case(width, eta) for name,width,eta in audit_cases}
    summary = pd.DataFrame({name:{key:values.mean() for key,values in case.items()} for name,case in audit.items()}).T
    summary.to_csv(output/'oracle.csv',index_label='model')
    print(summary.round(6))
