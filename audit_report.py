"""Render the Chinese audit supplement after running the three audit scripts."""
import json
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT=Path(__file__).resolve().parent
RES=ROOT/'results'
OUT=RES/'project_audit_42'
FONT=Path('C:/Windows/Fonts')
pdfmetrics.registerFont(TTFont('CN',str(FONT/'msyh.ttc')))
pdfmetrics.registerFont(TTFont('CNB',str(FONT/'msyhbd.ttc')))
W,H=A4
M=43
SPAN=W-2*M
INK='#18293A'; GREEN='#126C65'; MUTED='#506473'
NAMES={'A':'基础 ViT','B':'独立 LSEVGG','C':'固定网格 C','R':'鲁棒固定网格 R','Dist':'距离偏置'}
ZH={'AnnualCrop':'一年生作物','Forest':'森林','HerbaceousVegetation':'草本植被','Highway':'公路',
    'Industrial':'工业区','Pasture':'牧场','PermanentCrop':'多年生作物','Residential':'住宅区','River':'河流','SeaLake':'海洋／湖泊'}


class Paper:
    def __init__(self,output=OUT/'EuroSAT_项目复核与配对消融.pdf',title='EuroSAT 地物分类：固定网格 ViT 的鲁棒性与空间证据',pages=7,
                 header='EUROSAT   /   遥感地物空间关系建模',footer='种子 42   ·   EuroSAT RGB   ·   项目实验复核'):
        self.c=Canvas(str(output),pagesize=A4)
        self.c.setTitle(title)
        self.folder=output.parent
        self.pages=pages
        self.header,self.footer=header,footer
        self.number=0

    def text(self,x,y,value,size=10,color=INK,font='CN'):
        self.c.setFillColor(HexColor(color)); self.c.setFont(font,size)
        self.c.drawString(x,y,str(value))

    def page(self,title,subtitle):
        if self.number:
            if self.y<43: raise ValueError(f'Page {self.number} exceeds body frame: {self.y}')
            self.c.showPage()
        self.number+=1
        self.text(M,H-39,self.header,9,GREEN,'CNB')
        self.text(W-125,H-39,'2026 年 12 月 1 日',8,MUTED)
        self.text(M,H-84,title,21,INK,'CNB')
        self.text(M,H-109,subtitle,10,MUTED)
        self.c.setStrokeColor(HexColor('#BEDAD5')); self.c.line(M,H-124,W-M,H-124)
        self.text(M,24,self.footer,8,MUTED)
        self.text(W-72,24,f'{self.number} / {self.pages}',8,MUTED)
        self.y=H-141

    def sub(self,title):
        self.y-=14; self.text(M,self.y,title,12,GREEN,'CNB'); self.y-=10

    def para(self,txt):
        style=ParagraphStyle('body',fontName='CN',fontSize=10.2,leading=16.5,alignment=TA_LEFT,
                             wordWrap='CJK',textColor=HexColor(INK))
        p=Paragraph(escape(txt),style); _,h=p.wrap(SPAN,800)
        self.y-=h; p.drawOn(self.c,M,self.y); self.y-=9

    def table(self,headers,rows,widths,size=9.2):
        widths=[x*SPAN/sum(widths) for x in widths]
        for i,row in enumerate([headers,*rows]):
            rh=23 if i==0 else 22
            self.c.setFillColor(HexColor('#DCECE8' if i==0 else ('#F2F6F5' if i%2==0 else '#FFFFFF')))
            self.c.rect(M,self.y-rh,SPAN,rh,stroke=0,fill=1)
            x=M
            for value,width in zip(row,widths):
                s=str(value); f='CNB' if i==0 else 'CN'
                if pdfmetrics.stringWidth(s,f,size)>width-8: raise ValueError(f'Table text exceeds width: {s}')
                self.text(x+4,self.y-rh+6,s,size,INK,f); x+=width
            self.y-=rh
        self.y-=10

    def figure(self,name,max_height):
        p=self.folder/name
        with Image.open(p) as im: w,h=im.size
        scale=min(SPAN/w,max_height/h); w*=scale; h*=scale
        self.y-=h
        self.c.drawImage(str(p),(W-w)/2,self.y,w,h); self.y-=8

    def samples(self,info):
        for n,cls in enumerate(['Industrial','Residential','HerbaceousVegetation','PermanentCrop']):
            path=next(p for p in info['splits']['train'] if Path(p).parent.name==cls)
            x=M+10+n*SPAN/4
            self.c.drawImage(str(ROOT/'data'/path),x,self.y-79,79,79)
            self.text(x,self.y-93,ZH[cls],8.6)
            self.text(x,self.y-106,Path(path).stem.split('_')[-1],7.6,MUTED)
        self.y-=118


def main():
    metrics=pd.read_csv(OUT/'metrics.csv').set_index(['model','fill','patches'])
    cm=pd.read_csv(OUT/'confusion.csv').set_index(['model','fill','patches','truth','prediction'])
    measured=pd.read_csv(OUT/'deployment.csv').set_index(['variant','batch'])
    donor=pd.read_csv(OUT/'donor_errors.csv').set_index(['model','patches'])
    att=pd.read_csv(OUT/'attribution.csv').set_index(['model','method'])
    info=json.loads((RES/'manifest.json').read_bytes())
    p=Paper()
    def pct(v): return f'{v*100:.2f}'
    def acc(model,fill,k): return pct(metrics.loc[(model,fill,k),'accuracy'])
    p.page('固定网格 ViT 的鲁棒性与空间证据','五份既有权重的配对复核、区域干预与部署消融')
    p.sub('摘要')
    p.para('以种子 42 的 4,050 张测试图为单位，比较十类地物识别，并单独检验工业区、住宅区及两类植被。基础 ViT 加入对齐的卷积特征后，干净图像由 95.16% 提至 97.78%。追加鲁棒微调后的同结构模型为 97.73%，在遮住 12.5% 面积的异类纹理实验中由 72.94% 提至 92.89%。')
    p.sub('正文模型与正式对照')
    pars={'A':564490,'B':254246,'C':817190,'R':817190,'Dist':817286}
    p.table(['模型','训练条件','训练参数','干净准确率 %','宏 F1 %'],
            [[NAMES[m],'100 轮后续微调' if m=='R' else '从头 100 轮',f'{pars[m]:,}',acc(m,'clean',0),
              pct(metrics.loc[(m,'clean',0),'macro_f1'])] for m in NAMES],[1.3,1.38,.94,1.22,.85])
    p.sub('网络如何从局部纹理得到分类')
    p.para('A 将 64×64 RGB 图像切成 64 个 8×8 图块，以步幅 8 的卷积映射到 128 维。加入二维可学习位置参数与一个 CLS 标记，经过四层四头自注意力。每层先归一化，再做注意力和残差；随后用 128→256→128 的 GELU 前馈网络和第二次残差。CLS 经 LayerNorm 与线性层输出十类分数。')
    p.para('B 的三个卷积阶段输出通道为 64、128、256，采用深度可分离卷积、SE 通道重标定及 2×2 池化，将空间边长从 64 降至 8。B 将 8×8 特征投影到 128 维，全局平均后分类。C 将同一局部特征逐位置加到原始图块嵌入，再进入与 A 相同的 Transformer。R 沿用 C 并承接多阶段鲁棒训练权重。')
    p.para('距离偏置模型在前三层的每个注意力头上为八档网格距离各学习一个偏置，共增加 96 个参数。其干净准确率比 C 低 0.20 个百分点，配对 95% 区间为 −0.59 至 +0.22。本文将其作为结构消融。')
    p.page('同图、同位置、同面积的遮挡','矩形可落在图块内部，填充值与遮挡位置独立')
    p.para('对每张测试图固定位置随机数及横竖方向，产生互相包含的 16×16、16×32 或 32×16、32×32 矩形，分别占面积的 6.25%、12.5%、25%。同图同面积共用坐标，分别填训练集 RGB 均值、归一化空间中标准差为 0.6 的高斯噪声、另一测试类别图像同位置的纹理。纹理来源跨面积保持一致。')
    p.figure('occlusion_curves.png',168)
    p.para('图 1　横轴为遮挡面积，纵轴为全部十类的 Top-1 准确率。每个点含同一批 4,050 张图。距离偏置曲线与普通 C 多处接近。')
    p.table(['模型','12.5% 均值','12.5% 噪声','12.5% 纹理','25% 纹理'],
            [[NAMES[m],acc(m,'mean',8),acc(m,'noise',8),acc(m,'texture',8),acc(m,'texture',16)] for m in NAMES],
            [1.45,1,1,1,1])
    p.para('在 12.5% 纹理下，R 相对 C 纠正 843 张、新增 35 张错误，净增 19.95 个百分点，95% 区间为 +18.79 至 +21.11。扩大到 25% 后，净增 23.51 个百分点，区间为 +22.15 至 +24.81；R 自身仍有 1,047 张错判。')
    p.para('每个区间按真实类别分层，对成对的图像结果自助重采样 5,000 次。区间反映这批测试图的抽样不确定性。旧版评估在填噪声时也消耗位置发生器，无法保证跨填充同位置；历次报告的数值仍按各自协议解读。')
    p.page('相似类别具体错在哪里','同时看误判方向、每类样本量与遮挡后的召回率')
    p.samples(info)
    p.para('图 2　各取清单中该类首张训练图，编号列于图下。工业与住宅可从建筑尺度、道路间距与重复排列提出判据；作物与草本植被可考察规整田块边界、行列方向及纹理连续性。缩小到 64×64 后，小屋顶和细行列常难以辨认。')
    p.table(['干净图像的误判方向','真实类张数','基础 ViT','普通 C','鲁棒 R'],
            [[ZH[a]+' → '+ZH[b],len([v for v in info['splits']['test'] if Path(v).parent.name==a]),
              *[int(cm.loc[(m,'clean',0,a,b),'count']) for m in ['A','C','R']]]
             for a,b in [('Industrial','Residential'),('Residential','Industrial'),('PermanentCrop','HerbaceousVegetation'),('HerbaceousVegetation','PermanentCrop')]],
            [2,1.05,.9,.9,.9])
    p.para('工业与住宅的双向互判合计从 A 的 6 张降至 C 的 1 张，R 为 5 张。两类植被相互误判合计则由 A 的 14 张增至 C 的 21 张、R 的 22 张。总体准确率升高，仍可能伴随特定类别对退步。')
    items=list(ZH)
    def recall(c):
        return [ZH[c],pct(cm.loc[('R','clean',0,c,c),'rate']),pct(cm.loc[('R','texture',16,c,c),'rate'])]
    p.table(['地物','干净 %','25% 纹理 %','地物','干净 %','25% 纹理 %'],
            [recall(a)+recall(b) for a,b in zip(items[:5],items[5:])],[1.25,.84,1.15,1.25,.84,1.15],9)
    p.para('逐类准确率取该真实类别的召回率。全量混淆明细保存了 5 个模型、10 个输入条件的全部计数与行归一化比例。')
    p.page('从混淆矩阵回到典型错误','25% 异类纹理遮挡下，普通 C 与鲁棒 R 的逐类对照')
    p.figure('texture_confusion.png',222)
    p.para('图 3　行是真实类，列是预测类。单元格数字为占真实类的百分比，四舍五入，低于 1% 的非对角项省略。完整计数见 confusion.csv。')
    p.figure('paired_examples.png',243)
    p.para('图 4　左起为原图、R 原图响应、纹理替换后的图、R 替换后响应。青框为替换区域，同一行两张热图共用色阶。按路径在预定错误类型中各取首张。第一行工业区由 C 错分为草本、R 纠正；第二行草本由 C 正确、R 错分为一年生作物；第三行草本被 C 和 R 分别错分为河流和多年生作物。')
    de=donor.loc[('R',16)]
    p.para(f'R 在此条件下将 60 张住宅错分为工业区，59 张草本错分为多年生作物。全部 {int(de["size"]):,} 个错误中，有 {int(de["sum"]):,} 个预测类别与供体一致（{pct(de["mean"])}%）。这些样本同时改变了场景内容和原有证据。')
    p.page('哪些位置对预测确实有影响','四个重点类别共 1,650 张图，先计算排序，再改变输入')
    p.sub('各模型自己的注意力图')
    p.para('取干净图上的注意力跨层传播（Attention Rollout），分别遮住最高、最低或随机八个图块，用训练均值填充。全体基础 ViT 的高／低遮挡准确率分别为 71.45% 和 80.12%，差 −8.67 个百分点。普通 C 为 88.42% 和 88.55%；鲁棒 R 为 96.30% 和 96.36%，高减低的区间为 −0.97 至 +0.85 个百分点。')
    p.sub('用第二种填充检验区域排序')
    p.para('将图像划为 16 个互不重叠的 16×16 方块。每次均值遮住一块，以模型原预测类的分数降幅排序，不使用真实标签。随后用固定异类纹理替换最高、最低或一个随机方块。另将 Rollout 降采样至相同的 4×4 网格，以同面积、同纹理比较两种排序。')
    p.table(['介入位置（6.25% 面积）','基础 ViT 准确率 %','鲁棒 R 准确率 %'],
        [[s,*[pct(att.loc[(m,key),'accuracy']) for m in ('A','R')]]
         for key,s in [('rollout_high','Rollout 最高'),('rollout_low','Rollout 最低'),('probe_high','均值探测最敏感'),('probe_low','均值探测最不敏感'),('random','随机位置')]],
        [1.65,1.22,1.22])
    p.para('R 的探测最高和最低区域在改用纹理后相差 −2.91 个百分点，95% 区间 −4.12 至 −1.76；同几何条件下 Rollout 的差为 −0.48，区间 −1.45 至 +0.48。实验支持部分位置对分类作用更大，但目前单靠 R 的注意力颜色难以可靠识别这些位置。')
    p.sub('适用范围')
    p.para('均值探测每张图多需 16 次前向，用于离线错例解释。测试只换了一种纹理供体和一个随机位置。结果描述模型对人为替换的响应，未使用任何像素级地物标注。')
    p.page('结构消融与推理优化','用相同权重拆开末层 CLS 查询和卷积折叠的贡献')
    p.sub('训练阶段的对照')
    p.para('100 轮常规训练中，去除位置编码得到 97.53%，将局部图全局平均再广播得到 97.51%，原 C 为 97.78%。两项对照支持继续保留位置与局部对齐，但幅度只有约四分之一个百分点。距离偏置为 97.58%，其已训练偏置在推理时归零为 97.56%。')
    p.para('此前同预算的分层微调中，固定网格、合并空间标记、仅合并键值三者的干净准确率分别为 97.53%、97.46%、97.43%。保留这些候选作消融，正文按基础 ViT、独立 LSEVGG、固定网格联合模型展开。鲁棒训练承接既有权重，C 与 R 的差异衡量整套训练流程，无法单独分配给蒸馏或某种增强。')
    p.sub('同一 R 权重的 2×2 部署消融')
    p.para('末层仅计算 CLS 查询及其前馈，仍读取全部 65 个键值。将可直接相邻的 13 对卷积和批归一化折叠；越过 ReLU 的另外 6 层保留。以下为 RTX 4060 Laptop、关闭 TF32、输入已在 GPU 的整批同步前向。每种配置预热 15 次，随机交错测量 50 次。')
    p.table(['配置','参数量','BN 层','单图中位 ms','单图 P95','32 张中位 ms'],
            [[s,f"{int(measured.loc[(k,1),'parameters']):,}",int(measured.loc[(k,1),'bn_layers']),
              *[f"{measured.loc[(k,b),v]:.2f}" for b,v in [(1,'median_ms'),(1,'p95_ms'),(32,'median_ms')]]]
             for k,s in [('full','完整'),('cls','仅末层精简'),('fold','仅折叠'),('both','两者同时')]],
            [1.2,.94,.65,1.22,1,1.32],8.8)
    both=measured.loc[('both',1)]
    native=pd.read_csv(OUT/'deployment_native.csv').set_index(['variant','batch']).loc[('both',1)]
    p.para(f'干净测试集上，三种改写相对完整模型的类别变化均为 0/4,050。两者同时启用时，关闭 TF32 的最大 logit 差为 {both.max_logits:.3g}，最大 Rollout 差为 {both.max_rollout:.3g}。默认 cuDNN 配置下，类别改变 {int(native.changed)} 张，最大 logit 差为 {native.max_logits:.3g}。')
    p.para(f'本机关闭 TF32 后，完整模型单图中位延迟为 {measured.loc[("full",1),"median_ms"]:.2f} ms，两项同时启用为 {both.median_ms:.2f} ms，仅折叠为 {measured.loc[("fold",1),"median_ms"]:.2f} ms。折叠的收益更稳定，单独精简末层没有测得中位数收益。机载端的实际延迟和功耗仍待实测。')
    p.page('复现与证据索引','项目七项要求、已执行检查与结论边界')
    p.para('数据含 27,000 张 64×64 RGB 图，训练／验证／测试为 18,900／4,050／4,050。清单路径与磁盘 JPEG 集合一致，解码 RGB 像素 SHA-256 无完全重复。统计归一化参数只使用训练集。图像级随机分层无法验证拍摄地独立性。')
    p.table(['课题要求','本轮或既有证据'],[
        ['相似地物的纹理和布局','第 3–4 页的训练样本、双向误判与真实错例'],
        ['ViT 图块表示与基线','第 1 页的结构与种子 42 正式 100 轮基线'],
        ['局部与全局空间联合建模','第 1 页固定网格融合、第 6 页位置／对齐消融'],
        ['基础与改进模型的相似类对照','第 3 页两个方向分别计数，同批图逐类复核'],
        ['响应区域与遮挡作用','第 2、4、5 页的剂量曲线、热图及跨填充验证'],
        ['逐类准确率、混淆矩阵与错误','第 3–4 页；confusion.csv 含完整十类矩阵'],
        ['关键组成部分消融','第 6 页的训练结构消融和等权重 2×2 推理对照']],
        [1.45,2.65],8.8)
    p.sub('复现顺序')
    p.para('从 EuroSAT_ViT 目录运行 audit_project.py、audit_analysis.py、audit_attribution.py，最后运行 audit_report.py。前三步使用 PyTorch 实验环境；报告渲染使用 ReportLab、Pillow、pandas 和 Windows 微软雅黑。原始检查点的相对路径与哈希见 protocol.json。')
    p.para('predictions.csv.gz 和 geometry.csv.gz 可按路径回查预测、遮挡坐标及供体。paired.csv 给出净改善、纠正数、新增错误数及配对区间。attribution_images.csv.gz 记录区域选择与每次预测。deployment.csv 与 deployment_native.csv 分别记录关闭 TF32 和默认精度的计时。')
    p.sub('后续验证的优先级')
    p.para('先独立检验 25% 异类纹理下住宅→工业、草本→多年生作物等高频错误，开发时只用训练与验证划分选择增强幅度。现有测试集已经历多轮比较，模型定型后的泛化结论需新测试集或地理独立划分。当前所有区间基于单训练种子。')
    if p.y<43: raise ValueError('Last page overflow')
    p.c.save()


if __name__=='__main__':
    main()
