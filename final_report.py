"""Build the final paper from audited tables and bookmarked original evidence pages."""
import io
import json
import tempfile
from pathlib import Path

import pandas as pd
from pypdf import PdfReader,PdfWriter
from reportlab.lib.colors import Color,HexColor
from reportlab.pdfgen.canvas import Canvas

from audit_report import Paper,M,W,H,GREEN,MUTED,INK

ROOT=Path(__file__).resolve().parent
RES=ROOT/'results' if (ROOT/'results/final_42/verification.json').exists() else ROOT/'reports'
OUT=RES/'final_42'
TARGET=OUT/'遥感地物空间关系建模_项目结题报告.pdf'
NAMES={'A':'基础 ViT','B':'独立 LSEVGG','C':'固定网格 ViT','R':'鲁棒固定网格 R',
       'standard':'标准 CLS 读出','consensus':'区域一致性读出','matched_B':'LSEVGG 同配方','matched_C':'固定网格同配方'}
FOCUS={'EuroSAT':{'Industrial':'工业区','Residential':'住宅区','HerbaceousVegetation':'草本植被','PermanentCrop':'多年生作物'},
       'AID':{'Industrial':'工业区','Commercial':'商业区','DenseResidential':'高密度住宅','MediumResidential':'中密度住宅','SparseResidential':'低密度住宅'}}
TITLES=['研究问题与主要结论','模型如何表示纹理与布局','三个划分上的分类表现','哪些相似地物得到改善','空间建模的结构消融','训练配方能解释多少收益','一致性项究竟贡献多少','从误判与响应区域检验模型','项目验收与复现']


def summary(p):
    s=pd.read_csv(OUT/'model_results.csv').set_index(['dataset','arm','view']).sort_index()
    c=pd.read_csv(OUT/'class_results.csv').set_index(['dataset','arm','view','class']).sort_index()
    e=pd.read_csv(OUT/'control_paired.csv').set_index(['dataset','left','right','view']).sort_index()
    a=pd.read_csv(OUT/'attention_paired.csv').set_index(['dataset','arm','reference_mask']).sort_index()
    spatial=pd.read_csv(OUT/'spatial_paired.csv').set_index('right')
    verify=json.loads((OUT/'verification.json').read_bytes())
    def val(ds,arm,view='clean',col='accuracy'):return s.loc[(ds,arm,view),col]
    def pct(x):return f'{x*100:.2f}'
    def acc(ds,m,k='clean'):return pct(val(ds,m,k))
    def ci(r):return f'{r.lo95_pp:+.2f} 至 {r.hi95_pp:+.2f}'
    def delta(r):return f'{r.delta_pp:+.2f}'
    def page(i,subtitle):p.page(TITLES[i-1],subtitle)

    page(1,'基于视觉 Transformer 的遥感地物空间关系建模研究   /   项目结题论文')
    p.sub('摘要')
    p.para('相同颜色的农田与草地、都包含建筑的工业区与住宅区，需要依靠纹理和空间布局共同区分。本文把卷积特征与对应的图像块逐位置相加，通过固定网格 ViT 建模全局关系，并用区域替换、响应遮挡和同权重干预检验分类依据。主实验使用 EuroSAT RGB，AID 提供第二个独立训练与测试任务。')
    p.para(f'EuroSAT 随机划分上，固定网格模型的干净准确率比基础 ViT 高 {spatial.loc["A"].delta_pp:.2f} 个百分点；工业与住宅互判减少，但草本植被与多年生作物之间的互判增加。25% 异类纹理覆盖时，标准读出达到 {acc("EuroSAT","standard","texture16")}%。AID 上，独立 LSEVGG 的干净图得分最高（{acc("AID","B")}%），一致性模型在同一重遮挡条件下达到 {acc("AID","consensus","texture16")}% 。')
    p.sub('每个实验使用哪批图，验证集选了什么')
    p.table(['数据划分','训练','验证','测试','验证选中的鲁棒方案'],[
        ['EuroSAT 图像分层','18,900','4,050','4,050','标准读出，第 58 轮'],
        ['EuroSAT 地理留出','19,175','3,506','3,674','R，标准读出第 0 轮'],
        ['AID 图像分层','6,997','1,498','1,502','一致性读出，第 85 轮']],[1.60,.75,.75,.75,1.95],9.0)
    p.para('EuroSAT 两行共享原始图像库，分别训练与选模。地理留出以 100 km 区块为单位，训练与测试中心最近相距 5.002 km，645 张图位于保护带。AID 原图 600 × 600；逐张解码、排除 3 张重复或近重复图后按类划分，再重采样至 64 × 64。所有归一化统计均来自相应训练集。')
    p.sub('阅读顺序')
    p.para('第 2–4 页给出方法、主结果与相似类分析。第 5–8 页分别检验结构、训练、末层一致性与响应区域。第 9 页列出七项课题要求与证据位置。第 10–28 页收入原报告中的结构图、样本干预、地理留出和 AID 分析，PDF 书签可直接定位。')

    page(2,'从 64 × 64 RGB 到类别得分   /   相同位置的特征在进入注意力前汇合')
    p.table(['模块','输入与操作','输出'],[
        ['图像块分支','8 × 8 卷积，步长 8，映射至 128 维','8 × 8 × 128'],
        ['LSEVGG 分支','三阶段卷积、SE 通道重标定、2 倍池化','8 × 8 × 256'],
        ['空间对齐','1 × 1 投影至 128 通道，与同坐标图块相加','8 × 8 × 128'],
        ['位置与序列','加可学习二维位置参数，展开并拼接 CLS','65 × 128'],
        ['全局编码','四层预归一化 Transformer，四头注意力','65 × 128'],
        ['分类','CLS 经 LayerNorm 和线性层','10 或 30 类']],[1.05,3.35,1.12],8.6)
    p.para('A 从图像块分支直接进入 ViT。B 在卷积分支投影后做全局平均池化。C 在 8 × 8 网格上把两个分支相加，让每个 token 同时包含原图块与邻域纹理。LSEVGG 三阶段宽度为 64、128、256；深度卷积提取通道内纹理，逐点卷积融合通道，SE 根据全图通道统计调节响应。各层运算及张量尺寸见第 10–11 页。')
    p.para('每个注意力头宽 32。每层包含注意力残差和 128 → 256 → 128 的 GELU 前馈残差。R 保留 C 的推理结构，使用干净图、遮挡图和干净教师软标签微调。标准读出固定卷积分支、前三层及末层 Q/K/V，只适配末层输出投影、前馈、相关归一化和分类头；推理只需最后一个 CLS 查询。')
    p.sub('区域一致性如何进入最后一层')
    p.para('用每个头的单位化图块键计算全图平均键，再取各图块与平均键的内积。将该支持度按图居中、乘以 4，加到 CLS 对图块的原注意力分数上；CLS 自身的支持度为零。对原分数和修正分数分别做 softmax，按头用一个介于 0 与 1 的系数混合两组读出。全模型因此增加 4 个标量。第 7 页在原权重上检验这项修正。')
    p.sub('训练和模型选择')
    p.para('主要从头训练骨干均使用随机种子 42、100 轮、batch 64、AdamW、5 轮预热与余弦退火，按验证宏 F1 选轮次。两种读出从同一 R 起点配对适配 100 轮，共享样本顺序、受扰视图、蒸馏与供体误判惩罚。用验证集的干净命中、特定类互判、均值和噪声遮挡约束筛选，再比较加权遮挡准确率。各数据集独立锁定检查点。')

    page(3,'同图、同区域、同纹理供体   /   准确率与宏 F1 均以 % 计')
    for ds,title in [('EuroSAT','EuroSAT 图像分层 · 4,050 张'),('AID','AID 图像分层 · 1,502 张')]:
        p.sub(title)
        p.table(['模型','参数量','干净','宏 F1','12.5% 纹理','25% 纹理'],[
            [NAMES[m],f'{int(val(ds,m,col="parameters")):,}',acc(ds,m),pct(val(ds,m,col='macro_f1')),
             acc(ds,m,'texture8'),acc(ds,m,'texture16')] for m in NAMES if not m.startswith('matched')],[1.65,1,.8,.8,1.05,1.05],8.8)
    p.sub('地理留出 · 64 个测试区块')
    p.table(['模型','干净','宏 F1','12.5% 纹理','25% 纹理'],[
        [label,acc('EuroSAT-geo',m),pct(val('EuroSAT-geo',m,col='macro_f1')),acc('EuroSAT-geo',m,'texture8'),acc('EuroSAT-geo',m,'texture16')]
        for m,label in [('R','R，验证入选'),('fixed58','固定第 58 轮')]], [1.8,1,1,1.3,1.2],8.8)
    p.para('固定第 58 轮来自此前的随机划分。在地理测试上，重遮挡净增 333 张，按区块配对重抽样的 95% 区间为 +7.23 至 +10.82 个百分点；该权重超出新验证集的干净图与植被互判容差。地理留出只复现实验前确定的标准读出路线。')

    page(4,'以真实类别测试样本为分母   /   对比干净图和 25% 异类纹理下的召回率')
    for ds,selected in [('EuroSAT','standard'),('AID','consensus')]:
        p.sub(ds+' · '+NAMES[selected])
        rows=[]
        for cl,zh in FOCUS[ds].items():
            def r(m,v):return pct(c.loc[(ds,m,v,cl),'recall'])
            rows.append([zh,int(c.loc[(ds,'A','clean',cl),'n']),r('A','clean'),r('C','clean'),r(selected,'clean'),r('C','texture16'),r(selected,'texture16')])
        p.table(['类别','样本','A 干净','C 干净','入选干净','C 重遮挡','入选重遮挡'],rows,[1.25,.65,.85,.85,1,.95,1.12],8.3)
    p.para('工业与住宅都可能出现屋顶和道路。训练图中厂房常表现为较大的连续屋顶，住宅更常呈现细密、重复的街区；植被类别的颜色更相近，需要结合地块边界、行列和邻接关系。样本纹理与总体布局对照见第 15 页。')
    p.para('EuroSAT 上，A 到 C 的工业／住宅双向互判由 6 张降到 1 张；草本植被／多年生作物却由 14 张增至 21 张。两个植被类的总体召回都提高，意味着它们错到其他类别的次数下降。AID 上，低密度住宅的干净召回由 A 的 95.56% 降到 C 的 91.11%。空间建模的收益取决于类别和观察条件。')

    page(5,'保持同一测试图像   /   对主要空间设计逐项剥离，记录纠正和新增错误')
    p.table(['C 相对的模型','差值／百分点','纠正','新增错误','配对 95% 区间'],[
        [name,delta(spatial.loc[k]),int(spatial.loc[k].corrected),int(spatial.loc[k].regressed),ci(spatial.loc[k])]
        for k,name in [('A','A 仅图像块'),('B','B 仅卷积'),('D','D 去位置编码'),('E','E 空间平均后广播'),('F','F 两层 ViT'),('Dist','距离偏置，从头训练')]], [2.04,1.28,.73,.88,1.55],8.5)
    p.para('C 相对 A 的净增为 106 张。C 与 B 接近；去除显式位置编码、把局部网格平均后广播、或减至两层，各改变约四分之一个百分点。三个区间均跨零。单次训练支持卷积纹理改善基础 ViT；尚不足以给每个空间部件单独断言稳定收益。')
    p.sub('其他结构放在什么位置')
    p.table(['版本','核对的设计或训练差别','结题用途'],[
        ['G / H / I','窄卷积、窄双分支、串行卷积制块','轻量化对照；H 中止'],
        ['J / K / L','前馈层局部卷积、局部头、置信度门控','结构探索'],
        ['M / N / O / P','图块读出、输入缺块检测与修复','读出与输入干预'],
        ['Q 与插值版本','干净教师蒸馏、遮挡微调、权重插值','R 的训练前序'],
        ['分层 / 区域 / 距离','图块池化、区域记忆、注意力距离偏置','与固定网格的对照'],
        ['B + C + J','三个网络等权或门控集成','三次前向的准确率参照']],[1.43,2.65,1.65],8.5)
    p.para('等权三模型集成在 EuroSAT 干净测试达到 98.32%，需要三个骨干。历史 J 在中断恢复时重建过优化器；H 只完成试跑。每个版本的可用干净指标、参数和原始来源列在 eurosat_model_inventory.csv。主结果保留共享数据协议与明确目的的单模型。')

    page(6,'AID 配对补实验   /   相同数据、鲁棒训练预算和验证选模规则')
    p.para('分别从 B、C 的最佳 100 轮检查点出发，用各自的干净模型作教师。两臂采用相同的 1 + 3 + 3 轮流程、学习率、batch、视图和损失。在模型构造后重置随机数状态，使网络初始化消耗的随机数不影响数据顺序和遮挡。第一阶段用完整一步，其后每阶段按验证干净与遮挡命中数之和选权重。')
    p.table(['AID 模型','参数量','干净','12.5% 纹理','25% 纹理','12.5% 噪声'],[
        [NAMES[m],f'{int(val("AID",m,col="parameters")):,}',acc('AID',m),acc('AID',m,'texture8'),acc('AID',m,'texture16'),acc('AID',m,'noise8')]
        for m in ['B','matched_B','C','matched_C','consensus']], [1.65,1.05,.75,1.12,1.02,1.12],8.4)
    p.sub('25% 异类纹理的逐图差值')
    p.table(['比较方向','净差／百分点','纠正','新增错误','95% 区间'],[
        [name,delta(row),int(row.corrected),int(row.regressed),ci(row)]
        for left,right,name in [('matched_B','B','鲁棒 B 相对 B'),('matched_C','C','鲁棒 C 相对 C'),('matched_C','matched_B','鲁棒 C 相对鲁棒 B'),('consensus','matched_B','一致性相对鲁棒 B')]
        for row in [e.loc[('AID',left,right,'texture16')]]],[1.92,1.33,.75,.88,1.50],8.5)
    p.para('同样的鲁棒配方让两个骨干都获益。纹理覆盖四分之一时，同配方 CNN 比同配方固定网格 ViT 多判对 102 张。最终一致性读出再比同配方 CNN 多判对 90 张，但它额外接受了 100 轮末层适配。这一比较描述最终系统效果，末层结构本身的贡献由下一页的同权重对照估计。')
    p.para('第 3 页 R 来自原实验。此处配对 C 是为与 CNN 共享数据随机序列而重跑的对照。两个检查点的验证和测试记录分开保存。')

    page(7,'两套已锁定的一致性权重   /   固定骨干与分类头，只改变最后一层的支持度读出')
    p.para('EuroSAT 使用其一致性候选（第 100 轮、75% 插值），AID 使用正式入选的第 85 轮。对每张测试图比较正常读出、关闭四个混合系数、使用四头均值、以及打乱支持度与图块的对应关系。置乱只移动支持度，保留键、值、原注意力和支持度数值集合；每图四次固定排列，共享相同遮挡和供体。')
    rows=[]
    for ds in ['EuroSAT','AID']:
        for m in ['consensus','selected_off','shared_mix']:
            label={'consensus':'原系数','selected_off':'全关','shared_mix':'各头改用均值'}[m]
            rows.append([ds,label,acc(ds,m),acc(ds,m,'texture8'),acc(ds,m,'texture16')])
        def span(v):
            arr=[val(ds,'shuffle'+str(i),v) for i in range(4)]
            return f'{pct(min(arr))}–{pct(max(arr))}'
        rows.append([ds,'四次图块置乱',span('clean'),span('texture8'),span('texture16')])
    p.table(['测试集','干预','干净 %','12.5% 纹理 %','25% 纹理 %'],rows,[1.03,1.65,1.38,1.46,1.46],8.7)
    for ds in ['EuroSAT','AID']:
        row=e.loc[(ds,'consensus','selected_off','texture16')]
        p.para(f'{ds} 上，重遮挡启用一致性项比关闭时提高 {delta(row)} 个百分点（95% 区间 {ci(row)}），纠正 {int(row.corrected)} 张、新增错误 {int(row.regressed)} 张。')
    p.para('两数据集在 11 个输入条件下，将四头混合系数改为该权重的共同均值，逐图预测均未改变。EuroSAT 四个系数本来均为 0.75；AID 系数约为 0.999–1。观察到的是内容与图块对应关系在重遮挡下有贡献，尚无证据表明四个头必须分别设置系数。这里的共享值来自已训练权重。')

    page(8,'模型响应、区域干预和具体误判   /   EuroSAT 与 AID 采用各自的验证入选模型')
    p.sub('同样遮住八个图块，位置重要吗')
    rows=[]
    for ds,m in [('EuroSAT','standard'),('AID','consensus'),('AID','B')]:
        lo=a.loc[(ds,m,'low')];rand=a.loc[(ds,m,'random')]
        rows.append([ds,NAMES[m],int(lo.n),pct(lo.high_accuracy),pct(lo.reference_accuracy),pct(rand.reference_accuracy),ci(rand)])
    p.table(['数据集','模型','样本','高 %','低 %','随机 %','高减随机 95% 区间'],rows,[1,1.55,.65,.68,.68,.78,1.85],7.9)
    p.para('每张图按响应排序，选择最高、最低或固定随机的 8/64 个位置，以训练集均值填充。ViT 用 Attention Rollout，CNN 用预测类别 Grad-CAM。在 AID 五类上，一致性模型高响应对随机的差为 −4.60 个百分点，高对低为 −3.45 个百分点且区间跨零。EuroSAT 标准读出的高对随机区间也跨零。热图可以定位候选区域，干预结果决定结论能写到哪一步。')
    p.sub('EuroSAT 入选标准读出 · 干净测试混淆矩阵')
    confusion=pd.read_csv(RES/'consensus_42/confusion.csv')
    sub=confusion[(confusion.arm=='standard')&(confusion['view']=='clean')]
    cm=sub.pivot(index='truth',columns='prediction',values='count')
    tags=['年作','森林','草本','公路','工业','牧场','多年','住宅','河流','海湖']
    cell=16;left=M+48;top=p.y-12
    for j,tag in enumerate(tags):p.text(left+j*cell,top+2,tag,6.2,MUTED)
    for i,tag in enumerate(tags):
        y=top-(i+1)*cell;p.text(M+16,y+4,tag,7.0)
        for j,v in enumerate(cm.iloc[i]):
            frac=v/cm.iloc[i].sum()
            p.c.setFillColor(Color(1-.85*frac,1-.62*frac,1-.49*frac));p.c.rect(left+j*cell,y,cell-.5,cell-.5,stroke=0,fill=1)
            if v:p.text(left+j*cell+1,y+4,str(int(v)),6.4,'#FFFFFF' if frac>.7 else INK)
    box=left+10*cell+18
    for i,line in enumerate(['纵轴是真实类别，横轴是预测类别。','格内为张数，颜色按真实类归一化。','多年生作物 → 草本植被 12 张，','草本植被 → 多年生作物 7 张，','工业区 → 住宅区 6 张。']):p.text(box,top-18*i-14,line,8.3,MUTED)
    p.y=top-cell*10-15
    p.para('第 16–18 页保留工业区纠正、植被纠正与融合新增错误的原图及热图；第 19–20 页给出同图遮挡和区域干预。AID 误判较多的方向包括港口判为桥梁和度假区判为学校。原图、实际 64 像素输入、注意力叠图与 30 类矩阵见第 27–28 页。')

    page(9,'七项任务的结论与证据位置   /   实验适用范围和复核入口')
    p.table(['项目要求','可直接复核的证据','总页'],[
        ['1  相似类别与布局','工业／住宅、植被纹理与局部放大图','4、15'],
        ['2  ViT 基线','制块、编码、参数与两数据集基线','2–3、10–11'],
        ['3  联合建模','对齐卷积网格、全局编码及末层读出','2、6–7'],
        ['4  相似类对比','逐类召回与双向误判；改善和退化','4、26'],
        ['5  响应与遮挡干预','同面积高／低／随机遮挡及原图叠图','7–8、16–20'],
        ['6  逐类、混淆与错图','两数据集矩阵、具体错误与逐类表','4、8、19、27–28'],
        ['7  关键组成消融','位置编码、对齐、深度、训练与同权重开关','5–7']],[1.7,2.75,1.4],8.6)
    p.sub('结论边界')
    p.para('单种子 42 的实验支持两项结论：局部纹理帮助基础 ViT 区分部分相似地物；针对异类纹理训练的读出提高重遮挡准确率。对普通干净图，卷积基线很强；轻量场景可保留独立 LSEVGG。多次研究迭代使用了相同测试基准，新增控制属于回顾性补验。配对区间描述样本波动，未包含不同训练种子的变化。')
    p.para('AID 使用单次按图像分层和 64 像素输入，降采样会丢失小建筑、道路边缘。EuroSAT 的地理留出提供额外空间验证。合成遮挡用于比较不同证据区域；已有速度测量来自 RTX 4060 Laptop GPU，机载延迟、能耗及航拍实况需在目标设备上测量。')
    p.sub('复现与数据来源')
    p.para(f'按路径和真实标签重算三种划分的 {sum(v["prediction_rows_verified"] for v in verify.values()):,} 条归档预测，核对命中数、宏 F1、清单和权重摘要。新增同权重干预逐图复现原预测。训练与验证见 final_controls.py；配对推理、归档审计和成稿入口依次为 final_evaluate.py、final_audit.py、final_report.py。')
    for label,url in [('Dosovitskiy 等 · An Image is Worth 16x16 Words（ViT）','https://arxiv.org/abs/2010.11929'),
                      ('Helber 等 · EuroSAT 作者数据仓库','https://github.com/phelber/EuroSAT'),
                      ('Xia 等 · AID 航拍场景数据与原始评测协议','https://captain-whu.github.io/AID/')]:
        p.y-=14;p.text(M,p.y,label,8.1,GREEN);p.c.linkURL(url,(M,p.y-2,M+260,p.y+9),relative=0)
    if p.y<43:raise ValueError(f'Page 9 overflow: {p.y}')
    p.c.save()


def main():
    previous=RES/'integrated-report-zh.pdf'
    if not previous.exists():previous=RES/'EuroSAT_空间关系建模与遮挡鲁棒性_综合实验报告.pdf'
    attachments=[('附录一　早期结构与原图案例',previous,[12,13,3,4,5,32,34,35,36]),
                 ('附录二　EuroSAT 区域干预与推理实测',RES/'project_audit_42/EuroSAT_项目复核与配对消融.pdf',[4,5,6]),
                 ('附录三　EuroSAT 地理留出',RES/'geographic_42/EuroSAT_地理留出验证.pdf',[1,2]),
                 ('附录四　AID 完整实验',RES/'aid_42/AID_模型对照实验.pdf',[1,2,3,4,5])]
    total=len(TITLES)+sum(len(ids) for _,_,ids in attachments)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'paper.pdf'
        summary(Paper(path,'基于视觉 Transformer 的遥感地物空间关系建模',total,
                      header='遥感地物空间关系建模   /   项目结题',footer='EuroSAT RGB  ·  AID  ·  种子 42'))
        writer=PdfWriter();writer.append(str(path),import_outline=False)
        for i,title in enumerate(TITLES):writer.add_outline_item(title,i)
        for title,source,ids in attachments:
            reader=PdfReader(source);start=len(writer.pages)
            for idx in ids:
                page=writer.add_page(reader.pages[idx-1]);seq=len(writer.pages)
                w,h=float(page.mediabox.width),float(page.mediabox.height)
                raw=io.BytesIO();canvas=Canvas(raw,pagesize=(w,h))
                canvas.setFillColorRGB(1,1,1);canvas.rect(w-110,8,100,27,stroke=0,fill=1)
                canvas.setFillColor(HexColor(MUTED));canvas.setFont('CN',8)
                canvas.drawRightString(w-42,24,f'总页 {seq} / {total}');canvas.save()
                page.merge_page(PdfReader(raw).pages[0])
            writer.add_outline_item(title,start)
        writer.add_metadata({'/Title':'基于视觉 Transformer 的遥感地物空间关系建模研究','/Subject':'EuroSAT、AID 与配对消融结题报告'})
        dst=TARGET.with_suffix('.tmp')
        with dst.open('wb') as stream:writer.write(stream)
        if len(PdfReader(dst).pages)!=total:raise ValueError('Incomplete final paper')
        dst.replace(TARGET)
    print(TARGET,total)


if __name__=='__main__':main()
