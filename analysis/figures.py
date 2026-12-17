"""Regenerate report figures using the supplementary result files."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

COL={'Random':'#666b72','Entropy':'#006f91','Conditional':'#804493',
     'Predictive entropy':'#006f91','Conditional entropy':'#804493','BALD':'#be581f',
     'Det':'#333b48','MC':'#007765','oracle':'#4262a3'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':10.2,
'axes.labelsize':9,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,
'pdf.fonttype':42,'axes.titleweight':'semibold','axes.titlelocation':'left','legend.frameon':False,
'savefig.facecolor':'white','figure.facecolor':'white','text.color':'#202c36','axes.labelcolor':'#202c36'})

def save(fig,path):
    fig.savefig(path,bbox_inches='tight',pad_inches=.05,dpi=210)
    plt.close(fig)


def maps(results,figs):
    d=np.load(results/'maps.npz')
    names=['Baseline','Ambiguous','Sparse','Linear']
    fig,axs=plt.subplots(4,5,figsize=(7.05,5.4))
    fig.subplots_adjust(left=.10,right=.99,top=.94,bottom=.105,wspace=.10,hspace=.13)
    bmax=max(d[f'{name}_bald'].max() for name in names)
    for r,name in enumerate(names):
        for col,field in enumerate(['x','true','pred','conditional','bald']):
            ax=axs[r,col]
            if col==0:
                x,y=d[name+'_x'],d[name+'_y']
                ax.scatter(x[:,0],x[:,1],s=1.2,c=np.where(y,'#bb3f32','#286395'),linewidths=0,alpha=.65,rasterized=True)
                if name=='Sparse':ax.add_patch(Rectangle((0,0),2,2,fill=False,edgecolor='#162c44',ls='--',lw=1))
                ax.set_ylabel(name)
            else:
                im=ax.imshow(d[name+'_'+field].reshape(101,101),extent=(-2,2,-2,2),origin='lower',
                   vmin=0,vmax=[1,1,np.log(2),bmax][col-1],cmap=['RdBu_r','RdBu_r','viridis','magma'][col-1])
                if r==3 and col in [2,3,4]:
                    box=axs[r,col].get_position()
                    cax=fig.add_axes([box.x0,.056,box.width,.014])
                    cb=fig.colorbar(im,cax=cax,orientation='horizontal')
                    cb.set_ticks([0,im.get_clim()[1]],labels=['0',['1','ln 2',f'{bmax:.2f}'][col-2]])
                    cb.ax.tick_params(labelsize=7,length=2,pad=1)
            ax.set(xlim=(-2,2),ylim=(-2,2),aspect='equal')
            ax.tick_params(length=0,labelsize=7,pad=2)
            ax.set_xticks([-2,0,2] if r==3 else [])
            ax.set_yticks([-2,0,2] if col==0 else [])
            if r==0:ax.set_title(['Training data','True P(1)','Fitted P(1)','Within-pass H','BALD'][col],loc='center',fontsize=9)
    save(fig,figs/'maps.pdf')


def acquisition(results,figs,dataset):
    df=pd.concat([pd.read_csv(f) for f in sorted(results.glob(f'acquisition_{dataset}_*.csv'))])
    fig,axes=plt.subplots(2,2,figsize=(7.0,4.22),sharex='col',layout='constrained')
    k=12 if dataset=='XOR' else 50
    for col,size in enumerate([k,1]):
        sub=df[(df.batch==size)|((df.rule=='Random')&(df.batch==k))]
        for rule,v in sub.groupby('rule'):
            for ax,metric,sc in [(axes[0,col],'acc',100),(axes[1,col],'nll',1)]:
                g=v.groupby('labels')[metric].agg(['mean','std'])
                c=COL[rule]
                ax.plot(g.index,g['mean']*sc,color=c,lw=1.7,ls='--' if rule=='Random' else '-',label=rule)
                if rule!='Random':ax.fill_between(g.index,(g['mean']-g['std'])*sc,(g['mean']+g['std'])*sc,alpha=.08,color=c,linewidth=0)
                ax.grid(axis='y',alpha=.18)
        axes[0,col].set_title(f'{size} label'+('s' if size>1 else '')+' per update')
        axes[1,col].set_xlabel('Total labeled training examples')
    for r,label in enumerate(['Test accuracy (%)','Test NLL (nats)']):
        axes[r,0].set_ylabel(label)
        lims=[ax.get_ylim() for ax in axes[r]]
        for ax in axes[r]:ax.set_ylim(min(x[0] for x in lims),max(x[1] for x in lims))
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,[{'Entropy':'Predictive entropy','Conditional':'Conditional entropy'}.get(x,x) for x in labels],
               loc='outside lower center',ncol=4,fontsize=8.2)
    save(fig,figs/f'acq_{dataset}.pdf')


def cert(results,figs):
    t=pd.read_csv(results/'XOR_thresholds.csv')
    fig,axes=plt.subplots(1,3,figsize=(7.05,2.35),sharey=True,layout='constrained')
    for ax,rule,title in zip(axes,['Det','MC','BALD'],['One-pass confidence','MC confidence','BALD']):
        g=t[t.rule==rule].groupby('level')[['risk','upper']].mean()
        ax.plot(100*g.index,100*g.risk,color='#006f91',lw=2,label='Observed error')
        ax.plot(100*g.index,100*g.upper,color='#bb541f',lw=2,label='Upper bound')
        ax.axhline(5,ls='--',color='#383e43',lw=1,label='5% limit')
        ax.set_title(title);ax.set_xlabel('Score percentile (%)')
        ax.set_xticks([5,50,100]);ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Remaining-set error (%)')
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='outside lower center',ncol=3,fontsize=8)
    save(fig,figs/'xor_bounds.pdf')


def coverage(results,figs):
    fig,axes=plt.subplots(1,3,figsize=(7.05,2.5),layout='constrained')
    for ax,name in zip(axes,['MNIST','Fashion-MNIST','KMNIST']):
        df=pd.read_csv(results/f'{name}_curves.csv')
        for rule in ['MC','Predictive entropy','Conditional entropy','BALD']:
            g=df[df.rule==rule].groupby('coverage_percent').risk.mean()
            ax.plot(g.index,100*g,color=COL[rule],lw=1.6,ls={'MC':'-','Predictive entropy':'--','Conditional entropy':':','BALD':'-.'}[rule],label=rule)
        ax.set(title=name,xlabel='Coverage (%)');ax.grid(axis='y',alpha=.2);ax.set_xticks([5,50,100]);ax.yaxis.set_major_locator(MaxNLocator(4))
    axes[0].set_ylabel('Error among accepted (%)')
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,['MC confidence' if x=='MC' else x for x in l],loc='outside lower center',ncol=4,fontsize=8)
    save(fig,figs/'matched_risk.pdf')


def swaps(results,figs):
    fig,axes=plt.subplots(1,2,figsize=(7.05,2.3),layout='constrained')
    for i,ds in enumerate(['MNIST','Fashion-MNIST','KMNIST']):
        s=pd.read_csv(results/f'{ds}_swaps.csv')
        y=100*(s.err_bald_only-s.err_mc_only)/s.denominator
        axes[0].scatter(i+np.linspace(-.15,.15,len(s)),y,s=15,c='#276477')
        axes[0].plot([i-.19,i+.19],[y.mean()]*2,c='#212c3a',lw=2)
    axes[0].set_xticks(range(3),['Digits','Fashion','Kuzushiji']);axes[0].axhline(0,color='#444',lw=.7)
    axes[0].set_title('Paired gaps across training seeds');axes[0].set_ylabel('BALD minus MC risk (pp)')
    d=pd.read_csv(results/'Fashion-MNIST_class_swaps.csv').groupby('class_id')[['err_bald_only','err_mc_only']].mean()
    labels=['T-shirt/top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot']
    d.index=labels;net=(d.err_bald_only-d.err_mc_only).sort_values()
    axes[1].barh(net.index,net,color=['#3e6780' if v<0 else '#ba6328' for v in net],height=.68)
    axes[1].set_title('Fashion-MNIST error difference');axes[1].set_xlabel('Additional errors among 4,800')
    axes[1].tick_params(axis='y',labelsize=7.6);axes[1].axvline(0,c='#38424a',lw=.6)
    save(fig,figs/'exchanges.pdf')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=Path('results'));p.add_argument('--figures',type=Path,default=Path('figs'))
    a=p.parse_args();a.figures.mkdir(exist_ok=True,parents=True)
    maps(a.results,a.figures)
    for dataset in ['XOR','MNIST']:acquisition(a.results,a.figures,dataset)
    cert(a.results,a.figures);coverage(a.results,a.figures);swaps(a.results,a.figures)
