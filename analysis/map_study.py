"""Fit the four examples used to compare ambiguity, sampling density and capacity."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from model_helpers import fit_classifier, sample_training_points, class_one_probability, mc_probabilities, decompose

def run(output):
    output.mkdir(exist_ok=True,parents=True)
    axis=np.linspace(-2,2,101,dtype='float32')
    grid=np.stack(np.meshgrid(axis,axis),axis=-1).reshape(-1,2)
    uniforms=np.random.default_rng(43).random(800)
    values={}; rows=[]
    cases=[('Baseline',32,.005,1.),('Ambiguous',32,.10,1.),('Sparse',32,.005,.27),('Linear',0,.005,1.)]
    for name,width,eta,w in cases:
        x=sample_training_points(800,w,42)
        y=(uniforms<class_one_probability(x,eta)).astype('int64')
        model=fit_classifier(x,y,width)
        pred,s=decompose(mc_probabilities(model,grid))
        p=class_one_probability(grid,eta)
        for field,v in [('x',x),('y',y),('true',p),('pred',pred[:,1]),('conditional',s['Conditional']),('bald',s['BALD'])]:
            values[name+'_'+field]=v
        for region,mask in [('interior',np.abs(grid).min(1)>.5),('upper-right',(grid>0).all(1))]:
            h=-p*np.log(p)-(1-p)*np.log(1-p)
            rows.append([name,region,h[mask].mean(),s['Conditional'][mask].mean(),s['BALD'][mask].mean(),(x>0).all(1).sum()])
    np.savez_compressed(output/'maps.npz',**values)
    pd.DataFrame(rows,columns=['case','region','true_entropy','conditional','BALD','upper_right_train_n']).to_csv(output/'map_summary.csv',index=False)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--output',type=Path,default=Path('results'))
    run(cli.parse_args().output)
