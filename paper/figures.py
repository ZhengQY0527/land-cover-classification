"""Regenerate the paper's figures from the locked splits, weights and paired predictions."""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Rectangle
from architecture_figure import architecture
from fonts import chinese_family
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from audit_project import paired_views
from consensus_trial import split_pools
from data import Images
from models import Classifier
from aid_prepare import sha256file

RES=ROOT/'results';REPORTS=ROOT/'reports';FINAL=REPORTS/'final_42';OUT=Path(__file__).resolve().parent/'build/figures'
OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':chinese_family(),'font.size':8.4,'axes.unicode_minus':False,
                     'svg.fonttype':'path','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.labelcolor':'#243340','xtick.color':'#364556','ytick.color':'#364556',
                     'axes.edgecolor':'#8d9ba6','text.color':'#172b3a','axes.titleweight':'bold'})
ink='#193344';teal='#007d72';coral='#b9492a';blue='#245b99';gray='#657685'
def save(fig,stem):
    for ext in ['png','svg']:
        fig.savefig(OUT/f'{stem}.{ext}',dpi=400,facecolor='white',bbox_inches='tight',pad_inches=.055)
    plt.close(fig)

def get_ds(ds):
    folder=RES if ds=='EuroSAT' else RES/'aid_42'
    info=json.loads((folder/'manifest.json').read_bytes())
    return folder,info,Images(ROOT/'data',info,'test')


def intervention():
    fig,axes=plt.subplots(2,6,figsize=(7.5,2.66),gridspec_kw={'wspace':.09,'hspace':.18})
    for n,(name,cat) in enumerate([('EuroSAT','Industrial'),('AID','DenseResidential')]):
        _,info,ds=get_ds(name);i=next(i for i,p in enumerate(ds.paths) if Path(p).parent.name==cat)
        x,_,p=ds[i];allviews={}; boxes={}
        for f,k,v,g in paired_views([p],x[None],ds,split_pools(ds)):
            if g:
                boxes={b[1]:b for b in g};donor=ds.paths.index(g[0][-1])
            if f=='texture':allviews[k]=v[0]
        def rgb(t):
            a=t.permute(1,2,0).numpy()
            return np.clip(a*np.array(info['std'])+np.array(info['mean']),0,1)
        images=[rgb(x),rgb(x)[24:40,24:40],rgb(ds[donor][0])]+[rgb(allviews[k]) for k in [4,8,16]]
        for j,(ax,im) in enumerate(zip(axes[n],images)):
            ax.imshow(im,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
            for sp in ax.spines.values():sp.set_visible(False)
            if j>=3:
                _,_,r,c,h,w,_=boxes[[4,8,16][j-3]]
                ax.add_patch(Rectangle((c-.5,r-.5),w,h,fill=False,color='#f5c34f',lw=.75))
            if n==0:ax.set_title(['原图','中心纹理','异类供体','6.25%','12.5%','25%'][j],fontsize=8.5)
        axes[n,0].set_ylabel(name+'\n'+['工业区','高密度住宅'][n],fontsize=7.5)
    fig.subplots_adjust(left=.09,right=1,top=.9,bottom=.01);save(fig,'Fig2_intervention')


def curves():
    m=pd.read_csv(FINAL/'model_results.csv').set_index(['dataset','arm','view'])
    fig,axes=plt.subplots(1,3,figsize=(7.5,2.87),sharey=True)
    styles={'A':('基础 ViT','#98958e','d',':'),'B':('独立 LSEVGG','#854d9e','s','--'),
            'C':('固定网格 ViT',blue,'^','-.'),'R':('鲁棒固定网格',gray,'v','--'),
            'standard':('标准 CLS 读出',teal,'o','-'),'consensus':('一致性读出',coral,'P','-'),
            'fixed58':('标准 CLS 读出（固定第 58 轮）','#1f7368','X','-')}
    lines={}
    for ax,(ds,title,arms) in zip(axes,[('EuroSAT','(a) EuroSAT 分层',['A','B','C','R','standard','consensus']),
            ('AID','(b) AID 分层',['A','B','C','R','standard','consensus']),('EuroSAT-geo','(c) EuroSAT 地理留出',['R','fixed58'])]):
        for arm in arms:
            label,color,marker,ls=styles[arm]
            y=[100*m.loc[(ds,arm,v),'accuracy'] for v in ['clean','texture4','texture8','texture16']]
            lines[arm],=ax.plot([0,6.25,12.5,25],y,ls,marker=marker,color=color,label=label,lw=1.3,ms=3.6)
        ax.set(xticks=[0,6.25,12.5,25],xticklabels=['0','6.25','12.5','25'],ylim=(20,101),title=title)
        ax.grid(axis='y',lw=.5,alpha=.27);ax.tick_params(labelsize=7)
    axes[0].set_ylabel('测试准确率 (%)');fig.supxlabel('异类纹理覆盖面积 (%)',x=.54,y=.17,fontsize=8)
    fig.legend(handles=list(lines.values()),loc='lower center',bbox_to_anchor=(.5,-.025),ncol=4,
               frameon=False,fontsize=7.5,columnspacing=1.5,handletextpad=.45)
    fig.subplots_adjust(left=.078,right=.985,top=.92,bottom=.34,wspace=.16)
    save(fig,'Fig3_accuracy')


def forest():
    p=pd.read_csv(FINAL/'control_paired.csv').set_index(['dataset','left','right','view'])
    euro=pd.read_csv(REPORTS/'consensus_42/paired.csv').set_index(['left','right','view'])
    geo=pd.read_csv(REPORTS/'geographic_42/paired_fixed58.csv').set_index('view')
    layout=[
        ('EuroSAT 分层','标准 CLS 读出','鲁棒固定网格',euro,'standard','R'),
        ('EuroSAT 分层','一致性读出开启','同权重关闭修正','EuroSAT','consensus','selected_off'),
        ('EuroSAT 地理','标准 CLS 读出\n（固定第 58 轮）','鲁棒固定网格',None,None,None),
        ('AID 分层','鲁棒 LSEVGG','独立 LSEVGG','AID','matched_B','B'),
        ('AID 分层','鲁棒固定网格','固定网格 ViT','AID','matched_C','C'),
        ('AID 分层','鲁棒固定网格','鲁棒 LSEVGG','AID','matched_C','matched_B'),
        ('AID 分层','一致性读出开启','同权重关闭修正','AID','consensus','selected_off')]
    fig=plt.figure(figsize=(7.5,3.13))
    grid=fig.add_gridspec(1,3,width_ratios=(3.50,1.58,1.68),left=.015,right=.985,top=.84,bottom=.17,wspace=.15)
    labels=fig.add_subplot(grid[0]);clean=fig.add_subplot(grid[1],sharey=labels)
    texture=fig.add_subplot(grid[2],sharey=labels);labels.set(xlim=(0,1),ylim=(6.58,-.58))
    labels.axis('off')
    column_x=(.001,.31,.682)
    for x,heading in zip(column_x,('数据划分','比较方法','参照方法')):
        labels.text(x,1.055,heading,transform=labels.transAxes,fontsize=8.2,weight='bold',color=ink,ha='left',va='center')
    for i,row in enumerate(layout):
        for x,label in zip(column_x,row[:3]):
            labels.text(x,i,label,ha='left',va='center',fontsize=7.4,linespacing=1.04)
    for ax in (labels,clean,texture):
        for boundary in (1.5,2.5):
            ax.axhline(boundary,color='#d7dfe3',lw=.55,zorder=-2)
    for ax,v,title in zip((clean,texture),['clean','texture16'],['(a) 干净图','(b) 25% 异类纹理']):
        for i,(_,_,_,ds,l,r) in enumerate(layout):
            if ds is None:
                row=geo.loc[v];low,hi=row.block_lo95,row.block_hi95
            else:
                row=euro.loc[(l,r,v)] if isinstance(ds,pd.DataFrame) else p.loc[(ds,l,r,v)]
                low,hi=row.lo95_pp,row.hi95_pp
            d=row.delta_pp;color=blue if v=='clean' else teal
            ax.errorbar(d,i,xerr=[[d-low],[hi-d]],fmt='o',ms=4.2,color=color,capsize=2,lw=1.3)
        ax.axvline(0,ls='--',color=gray,lw=.7);ax.set_title(title,fontsize=9);ax.grid(axis='x',lw=.4,alpha=.25)
        ax.set_xlabel('准确率差（百分点）');ax.tick_params(axis='x',labelsize=7.3)
        ax.tick_params(axis='y',left=False,labelleft=False);ax.spines['left'].set_visible(False)
    clean.set(xlim=(-3.0,2.1),xticks=[-3,-2,-1,0,1,2]);texture.set(xlim=(-11,13.0),xticks=[-10,-5,0,5,10])
    save(fig,'Fig4_paired_effects')


def confusion():
    c=pd.read_csv(REPORTS/'aid_42/confusion.csv.gz')
    fig,ax=plt.subplots(figsize=(9.4,8.65))
    m=c[(c.arm=='consensus')&(c['view']=='clean')].pivot(index='truth',columns='prediction',values='count')
    frac=m.div(m.sum(axis=1),axis=0);im=ax.imshow(frac,cmap='Blues',vmin=0,vmax=1)
    for i,j in zip(*np.nonzero(m.values)):
        ax.text(j,i,str(m.iat[i,j]),ha='center',va='center',size=6,color='white' if frac.iat[i,j]>.57 else ink)
    ax.set(xticks=range(30),yticks=range(30),xticklabels=m.columns,yticklabels=m.index,xlabel='预测类别',ylabel='真实类别')
    ax.tick_params(axis='x',rotation=90,labelsize=7.3);ax.tick_params(axis='y',labelsize=7.3)
    fig.colorbar(im,ax=ax,fraction=.036,pad=.025,label='按真实类别归一化的占比');fig.tight_layout()
    save(fig,'FigS1_AID_confusion')
    c=pd.read_csv(REPORTS/'consensus_42/confusion.csv');fig,axes=plt.subplots(1,2,figsize=(7.45,3.33),sharey=True)
    tags=['年作','森林','草本','公路','工业','牧场','多年','住宅','河流','海湖']
    for ax,v,title in zip(axes,['clean','texture16'],['(a) 干净图','(b) 25% 异类纹理覆盖']):
        m=c[(c.arm=='standard')&(c['view']==v)].pivot(index='truth',columns='prediction',values='count')
        frac=m.div(m.sum(axis=1),axis=0);ax.imshow(frac,cmap='Blues',vmin=0,vmax=1)
        for i,j in zip(*np.nonzero(m.values)):
            ax.text(j,i,str(m.iat[i,j]),ha='center',va='center',size=6.1,color='white' if frac.iat[i,j]>.56 else ink)
        ax.set(xticks=range(10),yticks=range(10),xticklabels=tags,yticklabels=tags,title=title,xlabel='预测类别')
        ax.tick_params(axis='x',rotation=45,labelsize=7.4);ax.tick_params(axis='y',labelsize=7.2)
    axes[0].set_ylabel('真实类别');fig.tight_layout(pad=.35);save(fig,'Fig5_EuroSAT_confusion')


@torch.inference_mode()
def examples():
    device='cuda' if torch.cuda.is_available() else 'cpu';torch.set_num_threads(2)
    zh={'HerbaceousVegetation':'草本植被','PermanentCrop':'多年生作物','Commercial':'商业区','DenseResidential':'高密度住宅',
        'Port':'港口','Bridge':'桥梁','Viaduct':'高架桥','Residential':'住宅区','Industrial':'工业区','RailwayStation':'火车站'}
    cases=[('EuroSAT','EuroSAT_RGB/HerbaceousVegetation/HerbaceousVegetation_1262.jpg'),('AID','AID/Commercial/commercial_119.jpg'),('AID','AID/Port/port_162.jpg')]
    fig,axes=plt.subplots(3,4,figsize=(6.5,3.93));notes=[]
    for i,(dataset,path) in enumerate(cases):
        folder,info,ds=get_ds(dataset);classes=info['classes'];arm='standard' if dataset=='EuroSAT' else 'consensus'
        weight=folder/f'consensus_42/{arm}_validated.pt'
        assert sha256file(weight)==json.loads((FINAL/'verification.json').read_bytes())[dataset]['checkpoint_hashes'][arm]
        ck=torch.load(weight,map_location='cpu',weights_only=True);model=Classifier(ck['group'],num_classes=len(classes)).eval().to(device)
        model.load_state_dict(ck['state'])
        x,y,_=ds[ds.paths.index(path)];x=x[None].to(device)
        logits,sal=model(x,explain=True);pred=logits.argmax(1).item();display=[]
        for rank in (sal,-sal):
            ids=rank.topk(8).indices
            mask=torch.zeros_like(sal,dtype=torch.bool).scatter_(1,ids,True).reshape(1,1,8,8).repeat_interleave(8,2).repeat_interleave(8,3)
            masked=x.masked_fill(mask,0);display.append((masked,int(model(masked).argmax(1))))
        def rgb(t):
            return np.clip(t[0].cpu().permute(1,2,0).numpy()*np.array(info['std'])+np.array(info['mean']),0,1)
        rec=[classes[pred],classes[display[0][1]],classes[display[1][1]]]
        arc=REPORTS/('consensus_42' if dataset=='EuroSAT' else 'aid_42')
        saved=pd.read_csv(arc/'test_predictions.csv.gz')
        assert pred==saved[(saved.path==path)&(saved.arm==arm)&(saved['view']=='clean')].prediction.item()
        if i<2:
            saved=pd.read_csv(arc/'attention_images.csv.gz')
            saved=saved[(saved.arm==arm)&(saved.path==path)].set_index('mask')
            assert [display[0][1],display[1][1]]==[saved.loc['high','prediction'],saved.loc['low','prediction']]
        for j,ax in enumerate(axes[i]):
            im=rgb(x) if j<2 else rgb(display[j-2][0])
            ax.imshow(im,interpolation='nearest');ax.set_xticks([]);ax.set_yticks([])
            for sp in ax.spines.values():sp.set_visible(False)
            if j==1:
                a=sal.reshape(8,8).cpu().numpy()
                ax.imshow(a,extent=(-.5,63.5,63.5,-.5),cmap='inferno',interpolation='bilinear',alpha=.60)
            if i==0:ax.set_title(['模型输入','注意力展开','遮高响应','遮低响应'][j],fontsize=8.6,pad=3)
            if j!=1:
                key=rec[{0:0,2:1,3:2}[j]];ax.set_xlabel(zh.get(key,key),fontsize=6.8,labelpad=1)
        axes[i,0].set_ylabel(dataset+'\n'+zh[classes[y]],fontsize=7.7,rotation=0,ha='right',va='center')
        notes.append([path,classes[y],*rec])
    fig.subplots_adjust(left=.15,right=.995,top=.94,bottom=.035,wspace=.06,hspace=.25);save(fig,'Fig6_response')
    (OUT.parent/'cases.json').write_text(json.dumps(notes,ensure_ascii=False,indent=2),encoding='utf8')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['summary','all'],nargs='?',default='summary',
                        help='summary uses archived results; all also needs the prepared images and validated checkpoints')
    mode=parser.parse_args().mode
    architecture();curves();forest();confusion()
    if mode=='all':
        intervention();examples()
