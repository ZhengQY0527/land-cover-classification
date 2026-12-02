"""Draw Figure 1 at its publication aspect ratio, in physical millimetres."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from fonts import chinese_family


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / 'build' / 'figures'
WIDTH, HEIGHT = 190, 116
INK, SECONDARY, RULE = '#142B39', '#425968', '#B8C7CD'
BLUE, TEAL, VIOLET, GOLD = '#315F98', '#08746F', '#674E91', '#B46425'
PALE_BLUE, PALE_TEAL, PALE_VIOLET = '#ECF3FA', '#E5F3EF', '#F1EDF7'


def local_topology():
    """Read the drawing order from the model and measure the three pooled outputs."""
    import sys
    import torch
    from torch import nn

    sys.path.insert(0,str(HERE.parent))
    from local_features import DepthwiseSeparableConv, SEBlock
    from models import Classifier

    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        model=Classifier('consensus').eval()
        rgb=torch.zeros(1,3,64,64)
        features=rgb
        stages=[]
        for stage in model.local.children():
            units=[]
            for layer in stage.children():
                if isinstance(layer,DepthwiseSeparableConv):
                    assert layer.depthwise.kernel_size==(3,3)
                    assert layer.depthwise.groups==layer.depthwise.in_channels
                    assert layer.pointwise.kernel_size==(1,1)
                    units.append(('DW','PW'))
                elif isinstance(layer,nn.Conv2d):
                    assert layer.kernel_size==(3,3) and layer.groups==1
                    units.append(('3×3',))
            assert isinstance(stage[-2],SEBlock) and isinstance(stage[-1],nn.MaxPool2d)
            features=stage(features)
            _,ch,h,w=features.shape
            stages.append((units,f'{h} × {w} × {ch}'))
        assert model.project.kernel_size==(1,1) and model.patch.kernel_size==(8,8)
        assert model.project(features).shape==model.patch(rgb).shape==(1,128,8,8)
        return stages


def architecture():
    stages=local_topology()
    example_file = HERE / 'build' / 'architecture_example.npz'
    if not example_file.exists():
        example_file = HERE / 'assets' / 'architecture_example.npz'
    example = np.load(example_file)
    family = chinese_family()
    regular = font_manager.FontProperties(family=family)
    bold = font_manager.FontProperties(family=family, weight='bold')
    with plt.rc_context({'pdf.fonttype': 42, 'svg.fonttype': 'path',
                         'mathtext.fontset': 'stixsans', 'axes.unicode_minus': False}):
        fig = plt.figure(figsize=(WIDTH/25.4, HEIGHT/25.4), facecolor='white')
        ax = fig.add_axes([0, 0, 1, 1], aspect='equal')
        ax.set_xlim(0, WIDTH)
        ax.set_ylim(HEIGHT, 0)
        ax.axis('off')

        def label(x, y, s, size=7.8, color=INK, align='center', strong=False):
            return ax.text(x,y,s, fontproperties=bold if strong else regular,
                           fontsize=size,color=color,ha=align,va='center',zorder=8)

        def math(x,y,s,size=8.7,align='center',color=INK):
            return ax.text(x,y,'$'+s+'$',fontsize=size,ha=align,va='center',color=color,zorder=8)

        def path(points,color=SECONDARY,lw=.76,arrow=True,z=2):
            xs,ys=zip(*points)
            ax.plot(xs,ys,color=color,lw=lw,solid_capstyle='round',solid_joinstyle='round',zorder=z)
            if arrow:
                a,b=points[-2:]
                ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=6.6,
                             color=color,linewidth=lw,shrinkA=0,shrinkB=0,zorder=z+.1))

        def box(x,y,w,h,fill,edge=RULE,r=.8,lw=.7,z=3):
            return ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',
                                facecolor=fill,edgecolor=edge,lw=lw,zorder=z))

        def plus(x,y,r=1.7,color=INK):
            ax.add_patch(Circle((x,y),r,facecolor='white',edgecolor=color,lw=.8,zorder=5))
            ax.plot([x-r*.50,x+r*.50],[y,y],lw=.75,color=color,zorder=6)
            ax.plot([x,x],[y-r*.50,y+r*.50],lw=.75,color=color,zorder=6)

        def panel(tag,title,y):
            label(1.0,y,tag,12.4,INK,'left',True)
            label(7,y,title,9.6,INK,'left',True)

        def grid(x,y,w,palette,edge):
            # Corresponding cells have the same (row 3, column 5) in both branches.
            ax.add_patch(Rectangle((x,y),w,w,facecolor=palette,edgecolor=edge,lw=.74,zorder=5))
            for i in range(1,8):
                t=w*i/8
                ax.plot([x+t,x+t],[y,y+w],color=edge,alpha=.53,lw=.27,zorder=6)
                ax.plot([x,x+w],[y+t,y+t],color=edge,alpha=.53,lw=.27,zorder=6)
            ax.add_patch(Rectangle((x+5*w/8,y+3*w/8),w/8,w/8,
                                   facecolor='#E79D4C',edgecolor='#A7520E',lw=.44,zorder=7))

        def conv_stage(left,width,number,units,shape):
            center=left+width/2
            count=sum(map(len,units))
            box(left,22.9,width,16.9,'#F5FAF8','#8CB6AC',r=.85,lw=.62,z=.7)
            label(center,25.4,f'阶段 {number} · {count} 个卷积',7.3,TEAL,strong=True)
            unit_widths=[6.9 if len(unit)==1 else 9.5 for unit in units]
            gap=1.45
            x=center-(sum(unit_widths)+gap*(len(units)-1))/2
            cell_index=0
            for unit_index,(unit,unit_width) in enumerate(zip(units,unit_widths)):
                cell_width=unit_width/len(unit)
                if unit_index:
                    path([(x-gap,30.95),(x,30.95)],TEAL,.60,arrow=False)
                for op in unit:
                    cell_index+=1
                    fill={'3×3':'#E4EAF0','DW':'#CDE9E1','PW':'#367C75'}[op]
                    stroke='#667D90' if op=='3×3' else TEAL
                    cell=box(x,28.05,cell_width,5.8,fill,stroke,r=.18,lw=.56)
                    cell.set_gid(f'local-stage-{number}-conv-{cell_index}')
                    label(x+cell_width/2,30.95,op,6.85,'white' if op=='PW' else INK,strong=True)
                    x+=cell_width
                x+=gap
            last_pw_center=x-gap-cell_width/2
            se_center=center-5.25
            path([(last_pw_center,33.9),(last_pw_center,34.65),
                  (se_center,34.65),(se_center,35.8)],TEAL,.50)
            label(center,37.45,'SE → 最大池化',6.95,SECONDARY)
            label(center,42.25,shape,7.4,INK,strong=True)

        panel('a','ViT 图块与 LSEVGG 局部纹理的空间对齐',3.2)
        label(188.8,3.3,'橙色方格标出同一空间位置',7.1,SECONDARY,'right')
        # The input and its selected patch are from the exact image used in panel c.
        ix,iy,iw=2.3,16.0,18.9
        ax.imshow(example['rgb'],extent=(ix,ix+iw,iy+iw,iy),interpolation='nearest',zorder=3)
        ax.add_patch(Rectangle((ix,iy),iw,iw,fc='none',ec=INK,lw=.7,zorder=5))
        for i in range(1,8):
            t=iw*i/8
            ax.plot([ix+t]*2,[iy,iy+iw],color='white',alpha=.48,lw=.25,zorder=4)
            ax.plot([ix,ix+iw],[iy+t]*2,color='white',alpha=.48,lw=.25,zorder=4)
        ax.add_patch(Rectangle((ix+5*iw/8,iy+3*iw/8),iw/8,iw/8,
                               ec='#FFB64D',fc='none',lw=1.1,zorder=6))
        label(11.8,38.2,'64 × 64 RGB',7.9,strong=True)
        mid=25.5
        path([(21.4,mid),(25.1,mid)],arrow=False)
        ax.add_patch(Circle((25.1,mid),.55,fc=INK,ec='none',zorder=5))
        path([(25.1,mid),(25.1,14.0),(32,14.0)],BLUE)
        path([(25.1,mid),(25.1,30.95),(27.0,30.95)],TEAL)
        for number,col in enumerate([5,6,7]):
            x=32.6+number*8.3
            w=6.65
            tile=example['rgb'][24:32,col*8:col*8+8]
            ax.imshow(tile,extent=(x,x+w,14+w/2,14-w/2),interpolation='nearest',zorder=4)
            ax.add_patch(Rectangle((x,14-w/2),w,w,fc='none',ec=GOLD if number==0 else BLUE,
                                   lw=.95 if number==0 else .45,zorder=6))
        label(59.2,14,'···',8.3,BLUE)
        label(45.0,8.0,'64 个非重叠图块',7.15,BLUE)
        path([(62.4,14),(74.6,14)],BLUE)
        box(75,9.6,32.8,8.8,PALE_BLUE,BLUE).set_gid('patch-embedding-conv')
        label(91.4,14,'8 × 8 卷积，步长 8',7.9,BLUE,strong=True)
        path([(108,14),(133.8,14)],BLUE)
        grid(134.2,8.9,10.2,PALE_BLUE,BLUE)
        label(139.3,21.3,'8 × 8 × 128',7.0,BLUE)

        bounds=[(27.2,21.6),(52.3,25.4),(81.3,34.5)]
        assert len(bounds)==len(stages)
        for i,((left,width),(units,shape)) in enumerate(zip(bounds,stages),1):
            conv_stage(left,width,i,units,shape)
        for (left,width),(next_left,_) in zip(bounds,bounds[1:]):
            right=left+width
            bridge=(right+next_left)/2
            path([(right,37.45),(bridge,37.45),(bridge,30.95),(next_left-.10,30.95)],TEAL,.67)
        path([(115.9,37.45),(117.6,37.45),(117.6,35),(119.4,35)],TEAL,.67)
        box(119.8,31.65,10.0,6.7,PALE_TEAL,TEAL).set_gid('local-projection-conv')
        label(124.8,35,'1 × 1',7.4,TEAL,strong=True)
        label(124.8,28.3,'投影',7.2,TEAL)
        path([(129.9,35),(133.8,35)],TEAL)
        grid(134.2,29.9,10.2,PALE_TEAL,TEAL)
        label(139.3,42.7,'8 × 8 × 128',7.0,TEAL)
        path([(144.6,14),(148.1,14),(148.1,23.0),(150.35,23.0)],BLUE)
        path([(144.6,35),(148.1,35),(148.1,26.0),(150.35,26.0)],TEAL)
        plus(152.5,24.5,2.55)
        label(154.1,10.9,'逐位置加和',6.95)
        path([(155.2,24.5),(160.0,24.5)])
        label(174.9,15.3,'加二维位置编码后展开',7.25,strong=True)
        n=8; tx,ty,step=160.45,21.8,3.57
        for i in range(n):
            if i==6:
                label(tx+i*step+1.5,24.0,'···',8.1,SECONDARY)
                continue
            box(tx+i*step,ty,2.9,5.4,'#CFBEDF' if i==0 else '#DCECF0',
                VIOLET if i==0 else '#628999',r=.35,lw=.58)
        label(174.9,30.9,'前置 CLS',7.7,INK,strong=True)
        math(174.9,36.2,r'Z_0\in\mathbb{R}^{65\times128}',9.0)
        label(1.7,46.95,'相连的 DW、PW 双格为一个深度可分离单元。DW 为 3 × 3 逐通道卷积，PW 为 1 × 1 逐点卷积。SE 压缩比 16，最大池化核与步长均为 2。',7.05,SECONDARY,'left')

        ax.plot([1,189],[50.1,50.1],color=RULE,lw=.65)
        panel('b','全局编码与场景分类',53.6)
        label(188.8,53.7,'实线折返表示残差连接',7.1,SECONDARY,'right')
        box(21.7,57.7,91.8,16.5,'#F5F8FA','#A3B6C1',r=1.2,lw=.63,z=.6)
        label(23.5,60.0,'编码块 × 3',7.3,SECONDARY,'left',True)
        cy=68.1
        math(6.5,cy-.3,r'Z_0',10)
        label(7,73,'65 × 128',7.0,SECONDARY)
        path([(13,cy),(26.6,cy)])
        for x,w,textv in [(27.0,9,'LN'),(39.0,18.3,'4 头自注意力'),(70.9,8.8,'LN'),(82.7,16.7,'GELU-FFN')]:
            box(x,cy-2.55,w,5.1,'white','#91A8B7',r=.55,lw=.65)
            label(x+w/2,cy,textv,7.3)
        path([(36.1,cy),(38.7,cy)]);path([(57.5,cy),(62.3,cy)])
        plus(64.1,cy);path([(65.9,cy),(70.5,cy)])
        path([(79.8,cy),(82.4,cy)]);path([(99.6,cy),(104.5,cy)])
        plus(106.3,cy)
        path([(25.1,cy),(25.1,63.8),(64.1,63.8),(64.1,66.2)],'#547287',.61)
        path([(67.7,cy),(67.7,63.8),(106.3,63.8),(106.3,66.2)],'#547287',.61)
        label(47.5,72.5,'每头 32 维',6.8,SECONDARY)
        label(91.3,72.5,'128 → 256 → 128',6.8,SECONDARY)
        path([(108.1,cy),(119.1,cy)])
        box(119.5,61.7,34.4,12.8,PALE_VIOLET,VIOLET)
        label(136.7,65.7,'第 4 层 · CLS 读出',8.0,VIOLET,strong=True)
        label(136.7,70.9,'单查询，见 c',7.2,VIOLET)
        path([(154.2,cy),(159.6,cy)])
        box(160.0,63.5,28.4,9.2,'#F5F6F4','#8B9B95')
        label(174.2,66.1,'LN → Linear',7.8,strong=True)
        label(174.2,70.6,'10 类 / 30 类',7.1)

        ax.plot([1,189],[77.1,77.1],color=RULE,lw=.65)
        panel('c','末层 CLS 读出的两条注意力路径',80.9)
        ax.plot([124.4,124.4],[84.6,115.1],color=RULE,lw=.55)
        label(3,88.2,'CLS 查询与全部键',7.1,BLUE,'left',True)
        math(3,93.5,r'b=q_{\rm CLS}K^{\mathsf{T}}/\sqrt{32}',9.0,'left',BLUE)
        label(3,101.9,'64 个图块的单位键',7.1,TEAL,'left',True)
        math(3,107.0,r's_i=u_i^{\mathsf{T}}\bar{u}-\mu_s',9.0,'left',TEAL)
        path([(30.6,93.5),(40.1,93.5)],BLUE)
        path([(34,93.5),(34,101.1),(40.1,101.1)],BLUE,.66)
        path([(27.0,107.0),(38,107.0),(38,104.5),(40.1,104.5)],TEAL,.66)
        box(40.6,89.9,33.1,7.1,PALE_BLUE,BLUE)
        box(40.6,99.1,33.1,7.7,PALE_TEAL,TEAL)
        math(57.2,93.4,r'p=\mathrm{softmax}(b)',8.8,color=BLUE)
        math(57.2,103.0,r"p'=\mathrm{softmax}(b+4s)",8.8,color=TEAL)
        path([(73.9,93.5),(77.1,93.5),(77.1,96.0),(81.0,96.0)],BLUE)
        path([(73.9,103.0),(77.1,103.0),(77.1,100.3),(81.0,100.3)],TEAL)
        box(81.4,91.1,40.7,14.0,PALE_VIOLET,VIOLET)
        label(101.8,94.6,'逐头混合并对 V 加权',7.4,VIOLET,strong=True)
        math(101.8,100.7,r"[(1-\alpha_h)p+\alpha_h p']V",9.15,color=VIOLET)
        path([(101.8,105.2),(101.8,108.6)],VIOLET)
        label(2.5,112.7,'CLS 的支持度设为 0',7.1,SECONDARY,'left')
        label(122.1,111.5,'拼接四头 → 输出投影 → CLS 残差 → 前馈残差',7.3,INK,'right')

        label(126.6,86.4,'AID 商业区样本 · 第 4 层第 1 头',7.5,INK,'left',True)
        matrices=[example[k] for k in ('support','ordinary','corrected')]
        max_abs=float(np.abs(matrices[0]).max())
        max_p=float(max(a.max() for a in matrices[1:]))
        signed=colors.LinearSegmentedColormap.from_list('key',['#9A513D','#F7F5EF','#107873'])
        prob=colors.LinearSegmentedColormap.from_list('prob',['#F2F3FA','#A59FCA','#494477','#29244F'])
        for i,(x,m) in enumerate(zip([128.0,150.0,172.0],matrices)):
            w=13.5
            cm, norm = (signed, colors.Normalize(-max_abs,max_abs)) if i==0 else (prob,colors.Normalize(0,max_p))
            # These 8×8 arrays are observed spatial values. Keep every cell vector-native.
            for iy,ix in np.ndindex(8,8):
                ax.add_patch(Rectangle((x+ix*w/8,89.8+iy*w/8),w/8+.004,w/8+.004,
                                       facecolor=cm(norm(m[iy,ix])),edgecolor='none',zorder=4))
            ax.add_patch(Rectangle((x,89.8),w,w,fc='none',ec=SECONDARY,lw=.45,zorder=5))
            label(x+w/2,106.2,['支持度 s','原注意力 p','修正注意力 p′'][i],7.1)
        def scale(x,w,cm,low,high):
            for i in range(40):
                ax.add_patch(Rectangle((x+w*i/40,109.8),w/40+.006,1.15,
                                       ec='none',fc=cm(i/39),zorder=4))
            label(x,113.0,low,6.35,SECONDARY,'left')
            label(x+w,113.0,high,6.35,SECONDARY,'right')
        scale(127.0,16.2,signed,f'−{max_abs:.2f}',f'{max_abs:.2f}')
        label(135.1,113.0,'0',6.35,SECONDARY)
        scale(150.0,35.4,prob,'0',f'{max_p:.3f}')
        OUTPUT.mkdir(parents=True,exist_ok=True)
        for fmt in ('png','svg','pdf'):
            fig.savefig(OUTPUT/f'Fig1_architecture.{fmt}',dpi=600,facecolor='white',format=fmt)
        plt.close(fig)


if __name__ == '__main__':
    architecture()
