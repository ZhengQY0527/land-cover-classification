"""Render a two-page Chinese supplement from the completed geographic experiment."""
import json
from pathlib import Path

import pandas as pd
from audit_report import Paper,ZH,M,GREEN

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results/geographic_42'


def main():
    split=json.loads((OUT/'split.json').read_bytes())
    proof=json.loads((OUT/'evaluation.json').read_bytes())
    ck=proof['weights']['standard']
    metrics=pd.read_csv(OUT/'metrics.csv').set_index(['arm','view'])
    effects=pd.read_csv(OUT/'paired_fixed58.csv').set_index('view')
    conf=pd.read_csv(OUT/'confusion.csv')
    historical=ROOT/'results/consensus_42/metrics.csv'
    if not historical.is_file(): historical=ROOT/'reports/consensus_42/metrics.csv'
    previous=pd.read_csv(historical).set_index(['arm','view'])
    att=pd.read_csv(OUT/'attention.csv').set_index(['arm','mask'])
    coord=pd.read_csv(OUT/'coordinate_check.csv')
    def acc(arm,k,source=metrics):
        return 100*source.loc[(arm,k),'accuracy']
    def pct(x): return f'{x:.2f}'
    def interval(k):
        row=effects.loc[k]; return f'{row.block_lo95:+.2f} 至 {row.block_hi95:+.2f}'
    paper=Paper(OUT/'EuroSAT_地理留出验证.pdf','EuroSAT 地理留出验证',2)
    paper.page('未见地区的地物分类与遮挡鲁棒性','EuroSAT RGB 地理留出补充实验   ·   固定网格 LSEVGG–ViT   ·   种子 42')
    p=paper
    heavy=effects.loc['texture16']; clean=effects.loc['clean']
    p.para(f'检验上轮在随机划分中选出的标准读出方案，预先固定其微调轮次为 58。于新地理划分从头重训后，在 {split["counts"]["test"]:,} 张留出图上，R 与第 58 轮标准版的干净准确率分别为 {acc("R","clean"):.2f}% 和 {acc("fixed58","clean"):.2f}%。25% 异类纹理覆盖下，两者分别为 {acc("R","texture16"):.2f}% 和 {acc("fixed58","texture16"):.2f}%。')
    p.figure('geography_and_accuracy.png',192)
    p.para('左图显示图像中心与集合归属，粉色为边界保护带。右图的两条曲线使用同一批图像、相同遮挡位置及同一组异类纹理供体。')
    keys=[('clean','干净图'),('texture4','6.25% 纹理'),('texture8','12.5% 纹理'),('texture16','25% 纹理'),('feather16','25% 软边纹理'),('mean8','12.5% 均值'),('noise8','12.5% 噪声')]
    p.table(['条件','R 准确率 %','第 58 轮 %','差值／百分点','区块 95% 区间'],
            [[label,pct(acc('R',k)),pct(acc('fixed58',k)),f'{effects.loc[k,"delta_pp"]:+.2f}',interval(k)] for k,label in keys],
            [1.25,1,.95,1.2,1.55],8.8)
    p.para(f'25% 纹理条件下，标准版纠正基线的 {int(heavy.corrected)} 张错误，新增 {int(heavy.regressed)} 张错误。全部 {split["blocks"]["test"]} 个测试区块有 {int(heavy.blocks_up)} 个净改善、{int(heavy.blocks_down)} 个净退步。每次删去一个测试区块后，总差值落在 {heavy.leave_one_min_pp:+.2f} 至 {heavy.leave_one_max_pp:+.2f} 个百分点之间。')
    p.para(f'原随机图像划分中，相同两种方法的 25% 纹理准确率为 {acc("R","texture16",previous):.2f}% 和 {acc("standard","texture16",previous):.2f}%。两套划分的样本、类比例和基础训练数值精度有差异，跨划分绝对差值仅作描述。')
    p.para(f'另按预设保护条件在新验证集选模，选中 {proof["selection"]["selected"]}。该规则对应的测试准确率为干净图 {acc("standard","clean"):.2f}%、25% 纹理 {acc("standard","texture16"):.2f}%。上表保留固定第 58 轮的结果，以量化原方案换地区后的实际取舍。')
    p.page('误判方向、空间划分与模型选择','复现训练过程，并限定能够外推的范围')
    p.sub('类别与响应')
    def recall(arm,cls):
        c=conf[(conf.arm==arm)&(conf['view']=='texture16')&(conf.truth==cls)]
        return pct(100*c.loc[c.prediction==cls,'n'].sum()/c.n.sum())
    def row(cls): return [ZH[cls],recall('R',cls),recall('fixed58',cls)]
    cats=list(ZH)
    p.table(['25% 纹理','R 召回 %','第 58 轮 %','25% 纹理','R 召回 %','第 58 轮 %'],
            [row(a)+row(b) for a,b in zip(cats[:5],cats[5:])],[1.17,.88,.95,1.17,.88,.95],8.6)
    base=metrics.loc[('R','texture16')]; tuned=metrics.loc[('fixed58','texture16')]
    p.para(f'在 25% 硬边纹理下，被判成供体类别的图像由 {int(base.donor_hits)} 张变为 {int(tuned.donor_hits)} 张。四个易混类中，遮住第 58 轮标准版最高／最低响应的八个图块，准确率为 {100*att.loc[("fixed58","high"),"mean"]:.2f}%／{100*att.loc[("fixed58","low"),"mean"]:.2f}%；两者使用相同面积和均值填充。')
    p.sub('坐标与留出规则')
    counts=split['counts'];blocks=split['blocks']
    p.para(f'将公开 GeoTIFF 中心坐标索引与 {split["matched"]:,} 张本地 RGB 图逐一按类别、文件名匹配；覆盖十类的原始 TIFF 抽查含 {len(coord)} 张。使用欧洲中心的球面等面积投影生成 100 km 网格，按整块分组，仅依据类别计数选择接近目标比例的划分。随后保留测试集，依次移除距测试集过近的验证样本，以及距任一保留集过近的训练样本。')
    p.para(f'训练、验证、测试分别保留 {counts["train"]:,}、{counts["val"]:,}、{counts["test"]:,} 张图，覆盖 {blocks["train"]}、{blocks["val"]}、{blocks["test"]} 个独占区块；另排除 {counts["buffer"]} 张。训练与测试中心最近相距 {split["minimum_center_km"]["train_test"]:.3f} km。归一化统计量仅来自训练图，位置只参与划分。')
    p.sub('训练与解释边界')
    p.para(f'基础 C 从随机权重训练 100 轮，batch 64，AdamW、5 轮预热和余弦退火，按验证宏 F1 选取。保持原 R 的鲁棒微调流程，再固定骨干，训练标准读出 100 轮。验证选中第 {ck["epoch"]} 轮；第 0 轮对应微调前 R。干净图最多允许少对 7 张，植被互判最多增加 3 张，均值和噪声遮挡各最多少对 26 张。两组均为 817,190 个参数。')
    p.para('每次抽取完整测试区块、带放回重复 10,000 次，区间保留同区块样本的相关性。结论适用于本次地理留出和人工区域替换；训练种子、数据来源与传感器仍各只有一种。权重、每图预测及各区块统计可在对应实验目录复核。')
    p.y-=9
    for x,label,url in [(M,'EuroSAT v2 原始数据','https://zenodo.org/records/7711810'),
                        (M+137,'逐图中心坐标索引','https://github.com/pappoja/eurosat/blob/main/data/csv_data/dataset_index.csv')]:
        p.text(x,p.y,label,8.5,GREEN)
        p.c.linkURL(url,(x,p.y-2,x+110,p.y+10),relative=0)
    if p.y<43: raise ValueError(f'Page 2 overflow: {p.y}')
    p.c.save()


if __name__=='__main__': main()
