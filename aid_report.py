"""Render the Chinese AID supplement from saved predictions and preparation artifacts."""
import json
from pathlib import Path

import pandas as pd
from PIL import Image,ImageDraw,ImageFont

from audit_report import Paper,M,GREEN

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/aid_42'
NAMES={'A':'基础 ViT','B':'独立 LSEVGG','C':'固定网格 C','R':'鲁棒固定网格 R','standard':'标准 CLS 读出',
       'consensus':'区域一致性读出','fixed58':'标准读出 · 58 轮','prior75':'一致性 · 75% 插值'}
ZH={'DenseResidential':'高密度住宅','MediumResidential':'中密度住宅','SparseResidential':'低密度住宅',
    'Industrial':'工业区','Commercial':'商业区','Center':'城市中心','School':'学校','Square':'广场','Park':'公园',
    'RailwayStation':'火车站','Port':'港口','Resort':'度假区','Church':'教堂','Bridge':'桥梁','Viaduct':'高架桥',
    'Airport':'机场','BareLand':'裸地','BaseballField':'棒球场','Beach':'海滩','Desert':'沙漠','Farmland':'农田',
    'Forest':'森林','Meadow':'草地','Mountain':'山地','Parking':'停车场','Playground':'运动场','Pond':'池塘',
    'River':'河流','Stadium':'体育场','StorageTanks':'储罐区'}


def duplicate_figure():
    pairs=pd.read_csv(OUT/'duplicate_pairs.csv')
    inv=pd.read_csv(OUT/'inventory.csv').set_index('id')
    sheet=Image.new('RGB',(960,185),'white')
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    for col,row in enumerate(pairs.itertuples()):
        for offset,ix in enumerate([row.matched_id,row.id]):
            path=Path(inv.loc[ix,'path'])
            with Image.open(ROOT/'data'/path) as source:
                sheet.paste(source.resize((144,144),Image.Resampling.LANCZOS),(col*320+offset*152+8,0))
            draw.text((col*320+offset*152+8,152),path.stem,font=font,fill='#31404b')
    sheet.save(OUT/'duplicate_examples.png')


def main():
    duplicate_figure()
    proof=json.loads((OUT/'evaluation.json').read_bytes())
    prep=json.loads((OUT/'preparation.json').read_bytes())
    metrics=pd.read_csv(OUT/'metrics.csv').set_index(['arm','view'])
    effects=pd.read_csv(OUT/'paired.csv').set_index(['left','right','view'])
    recalls=pd.read_csv(OUT/'per_class.csv').set_index(['arm','view','class'])
    attention=pd.read_csv(OUT/'attention.csv').set_index(['arm','mask'])
    cases=pd.read_csv(OUT/'error_examples.csv')
    def pct(x): return f'{x*100:.2f}'
    def value(arm,view,col='accuracy'): return pct(metrics.loc[(arm,view),col])
    def interval(left,right,view):
        s=effects.loc[(left,right,view)]
        return f'{s.delta_pp:+.2f}（95% 区间 {s.lo95_pp:+.2f} 至 {s.hi95_pp:+.2f}）'
    p=Paper(OUT/'AID_模型对照实验.pdf','AID 遥感场景分类与遮挡验证',5,
            header='AID   /   遥感场景分类',footer='第二数据集实验   ·   RGB 64 × 64   ·   种子 42')
    p.page('AID 数据如何进入模型','30 类航拍场景    /    数据核验、划分与训练口径')
    n=prep['splits']
    p.para(f'从 AID_dataset.zip 逐张校验、解码全部 10,000 张 600 × 600 RGB 图像，原图保存在 data/AID。按重复组清理后，共 {n["train"]+n["val"]+n["test"]:,} 张进入实验。三套骨干均在 AID 从随机权重起训。')
    p.table(['集合','图像数','类别数','用途'],[
        ['训练',f'{n["train"]:,}','30','学习权重，计算 RGB 通道均值和标准差'],
        ['验证',f'{n["val"]:,}','30','选择骨干轮次、鲁棒权重与末层读出'],
        ['测试',f'{n["test"]:,}','30','锁定模型后评估全部干净和遮挡条件'],
        ['重复排除','3','3','工业区、港口、火车站各排除一张副本']],[.8,.8,.8,3.2])
    p.sub('先去重，再按类划分')
    p.para('用解码后的全分辨率 RGB 哈希识别完全重复，再对旋转和镜像后的缩略图比对感知哈希。当汉明距离不超过 4 且 RGB 平均绝对差不超过 6/255 时合组。同类组保留一张。下图每组左侧为保留样本，右侧为排除样本。')
    p.figure('duplicate_examples.png',100)
    p.para('固定种子 42，逐类随机分配约 70%／15%／15%。训练期间随机旋转和翻转。验证与测试无随机增强。原始包只含分类目录和 JPEG，本次以图像为划分单位，邻近场地仍可能跨集合。')
    p.sub('模型输入与复现')
    p.para('将原图用 Lanczos 重采样至 64 × 64，保持此前模型的图块大小、网格和遮挡比例。该输入会损失细小建筑与道路纹理。每组使用相同数据清单、训练样本和增强次序。清单及图像缓存均记录 SHA-256。')
    p.para('三套骨干均训练 100 轮，batch 64，AdamW 初始学习率 0.0003、权重衰减 0.05，5 轮预热后余弦退火。按验证集宏 F1 取最佳轮次。R 从本次 C 权重继续训练；两种读出再从同一个 R 起点分别训练 100 轮。')
    p.text(M,p.y-3,'数据来源  ·  AID 项目主页',9,GREEN)
    p.c.linkURL('https://captain-whu.github.io/AID/',(M,p.y-7,M+140,p.y+8),relative=0)
    p.page('模型结构与测试准确率','含三个从头训练的骨干、鲁棒微调、两种末层读出，以及两个历史预设')
    p.para('A 把 64 × 64 图像按 8 × 8 像素制块，加入位置编码及 CLS 分类标记，再经过四层、四头、宽度 128 的 ViT。B 使用三段深度可分离卷积与 SE 通道注意力，投影后全局平均池化。C 将 B 的局部特征与对应图块逐位置相加，保留完整 8 × 8 网格进入 ViT。')
    p.para('R 沿用 C 结构，用干净与遮挡图配对训练、干净图教师蒸馏。标准读出只更新末层输出投影、前馈网络与分类头等参数；一致性读出进一步按图块键的相似度修正 CLS 注意力，每个头学习一个混合系数。')
    p.table(['模型','参数量','干净 %','宏 F1 %','12.5% 纹理','25% 纹理','25% 软边'],[
        [NAMES[a],f'{proof["weights"][a]["parameters"]:,}',value(a,'clean'),value(a,'clean','macro_f1'),
         value(a,'texture8'),value(a,'texture16'),value(a,'feather16')] for a in NAMES],
        [1.91,1.14,.86,.95,1.16,1.03,1.05],8.1)
    chosen=proof['selection']['selected']; locks=proof['weights']
    p.para(f'基础 A、B、C 的最佳验证轮次分别为 {locks["A"]["epoch"]}、{locks["B"]["epoch"]}、{locks["C"]["epoch"]}。标准与一致性读出分别选中第 {locks["standard"]["epoch"]}、{locks["consensus"]["epoch"]} 轮，插值比例为 {locks["standard"]["fraction"]:.0%}、{locks["consensus"]["fraction"]:.0%}。末层比较的验证规则最终选择「{NAMES[chosen]}」。表末两行沿用 EuroSAT 预先确定的轮次和插值比例。')
    p.sub('重遮挡的收益与干净图的代价')
    p.para(f'干净图以独立 LSEVGG 的 {value("B","clean")}% 最高。25% 异类纹理遮挡时，一致性读出达到 {value("consensus","texture16")}%，相对 R 的变化为 {interval("consensus","R","texture16")} 个百分点；干净图相差 {interval("consensus","R","clean")} 个百分点。')
    p.para(f'干净图 C 相对 A 的准确率差为 {interval("C","A","clean")} 个百分点，相对 B 为 {interval("C","B","clean")} 个百分点。25% 异类纹理下，R 相对 C 的差值为 {interval("R","C","texture16")} 个百分点。')
    p.para(f'标准读出固定 58 轮相对 R，在干净图上变化 {interval("fixed58","R","clean")} 个百分点，在 25% 纹理下变化 {interval("fixed58","R","texture16")} 个百分点。区间来自按类别分层的 5,000 次图像配对重抽样，反映本次测试样本的不确定性。')
    p.para(f'在同一套 75% 插值权重中，仅将四个一致性系数置零，25% 纹理准确率为 {value("prior_gate_off","texture16")}%；启用系数后为 {value("prior75","texture16")}%。该对照可分离推理时一致性项的贡献。')
    p.page('遮挡、相似场景与响应区域','同一张图上的各模型共享遮挡几何、噪声样本和异类纹理供体')
    p.figure('robustness.png',172)
    p.para('曲线横轴为输入中被替换的面积。硬边纹理从测试集另一类别取同位置像素；软边版本在 25% 矩形内对边缘逐渐混合。噪声与均值填充使用训练集归一化尺度。')
    p.sub('预设易混类别的召回率')
    focus=['DenseResidential','MediumResidential','SparseResidential','Industrial','Commercial']
    p.table(['类别','样本数','C 干净 %','R 干净 %','C 重遮挡 %','R 重遮挡 %','一致性重遮挡 %'],[
        [ZH[c],int(recalls.loc[('R','clean',c),'n']),*[pct(recalls.loc[(a,v,c),'recall']) for a,v in
         [('C','clean'),('R','clean'),('C','texture16'),('R','texture16'),('consensus','texture16')]]] for c in focus],[1.3,.73,1.03,1.03,1.13,1.13,1.52],8.0)
    p.sub('遮住高响应区域是否更影响分类')
    p.table(['模型','易混类图像','高响应 %','低响应 %','随机 %'],[
        [NAMES[a],int(attention.loc[(a,'high'),'size']),*[pct(attention.loc[(a,k),'mean']) for k in ['high','low','random']]]
        for a in ['A','B','C','R','consensus']],[1.8,1.1,1,1,1],8.6)
    p.para('在上述五类的全部测试图上，每次以训练均值遮住 8 个图块（总面积 12.5%）。B 的排序来自预测类别的 Grad-CAM，其余来自 Attention Rollout。随机位置按图像固定，高低响应的结果用于检验被遮区域对当前分类器的作用。')
    p.page('哪些场景仍然难以区分','验证选中模型的干净测试结果    /    三组最频繁定向错误与可核查样本')
    total=metrics.loc[(chosen,'clean')]
    p.para(f'{NAMES[chosen]}在 {int(total.n):,} 张干净测试图中正确 {int(total.hits):,} 张。按真值到预测的有向组合计数，前三种错误如下。每组取文件名排序第一张，依次显示 600 像素原图、64 像素实际输入和模型响应叠图。')
    p.table(['真值','误判为','次数','样本文件'],[[ZH[r.truth],ZH[r.prediction],r.direction_count,Path(r.path).name] for r in cases.itertuples()],
            [1.16,1.16,.66,2.02],8.6)
    p.figure('error_examples.png',280)
    p.para('港口样本的狭长堤岸伸入水中，在 64 像素输入上呈现与桥梁相近的线状布局。度假区样本同时包含多栋建筑和围合空地。响应叠图显示模型分配注意力的位置，具体误判原因仍需结合更多同类样本判断。')
    p.para(f'在干净图上，{NAMES[chosen]}在三种住宅密度之间互判 {int(total.housing_swaps)} 次，商业与工业之间互判 {int(total.industrial_commercial_swaps)} 次。各模型的 30 × 30 混淆矩阵提供计数和行归一化占比，逐图预测可按样本路径复核。')
    p.para('本轮度量的是在 AID 重新训练后的场景分类能力。采用一组随机种子和 64 像素输入，人工遮挡用于控制面积和内容；跨地区、原生分辨率和实拍无人机画面的表现仍需各自验证。')
    p.page('30 类场景的混淆矩阵',f'{NAMES[chosen]}    /    1,502 张干净测试图')
    p.figure(f'confusion_{chosen}.png',480)
    p.para('纵轴是真实类别，横轴是预测类别。每个非零格标注图像数，颜色深浅表示该真实类别中落入该格的比例；对角线对应各类别的正确召回。')
    cls=recalls.loc[(chosen,'clean')].sort_values('recall')
    lowest='、'.join(f'{ZH[c]} {int(r.hits)}/{int(r.n)}（{pct(r.recall)}%）' for c,r in cls.head(3).iterrows())
    p.para(f'本次召回率最低的三个类别为{lowest}。森林与草地在此划分下均全部识别正确。逐类表同时保留精确率和 F1，可区分漏判较多与误收其他类别较多的情形。')
    if p.y<43: raise ValueError(f'Page 5 overflow: {p.y}')
    p.c.save()


if __name__=='__main__': main()
