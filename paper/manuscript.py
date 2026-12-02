"""Typeset the Chinese manuscript with native Word columns, equations and statistical tables."""
import argparse
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.opc.packuri import PackURI
from docx.opc.part import Part
from lxml import etree
from docx.shared import Inches,Pt,RGBColor

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--figures',type=Path,default=HERE/'figures',help='Directory containing the seven manuscript figures')
FIG=parser.parse_args().figures
AUD=ROOT/'reports'/'final_42'
OUT=HERE/'build';OUT.mkdir(exist_ok=True)
STEM='遥感场景分类中的局部纹理与全局布局'
doc=Document()
scores=pd.read_csv(AUD/'model_results.csv').set_index(['dataset','arm','view']).sort_index()
recalls=pd.read_csv(AUD/'class_results.csv').set_index(['dataset','arm','view','class']).sort_index()
def pct(v):return f'{100*v:.2f}'
def acc(ds,a,k='clean',col='accuracy'):return pct(scores.loc[(ds,a,k),col])
def el(tag,**attr):
    e=OxmlElement(tag)
    for k,v in attr.items():e.set(qn(k),str(v))
    return e
def typeface(style,cn='宋体',en='Times New Roman',size=10.5,bold=False):
    style.font.name=en;style.font.size=Pt(size);style.font.bold=bold;style.font.color.rgb=RGBColor.from_string('17242B')
    fonts=style.element.get_or_add_rPr().rFonts
    fonts.set(qn('w:eastAsia'),cn)
    for k in ('asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme'):
        if qn('w:'+k) in fonts.attrib:del fonts.attrib[qn('w:'+k)]
def configure(style,sz,leading,before,after,bold=False,cn='宋体',align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    typeface(style,cn=cn,size=sz,bold=bold)
    f=style.paragraph_format;f.line_spacing=Pt(leading);f.space_before=Pt(before);f.space_after=Pt(after);f.alignment=align
    f.widow_control=True;style.element.get_or_add_pPr().append(el('w:snapToGrid',**{'w:val':'0'}))
def style(name,*args,**kw):
    s=doc.styles[name] if name in doc.styles else doc.styles.add_style(name,WD_STYLE_TYPE.PARAGRAPH)
    configure(s,*args,**kw);return s
style('Normal',10.3,14.7,0,3)
doc.styles['Normal'].paragraph_format.first_line_indent=Pt(20.6)
for name,sz,lead,bef,aft,cn,align in [
    ('Title',20,27,0,5,'黑体',WD_ALIGN_PARAGRAPH.CENTER),
    ('EnglishTitle',13,17,0,9,'宋体',WD_ALIGN_PARAGRAPH.CENTER),
    ('Heading 1',12.5,17,5,4,'黑体',WD_ALIGN_PARAGRAPH.LEFT),
    ('Heading 2',10.8,15.5,4,2,'黑体',WD_ALIGN_PARAGRAPH.LEFT),
    ('PaperAbstract',9.9,14.5,0,4,'宋体',WD_ALIGN_PARAGRAPH.JUSTIFY),
    ('EnglishAbstract',10.0,12.9,0,4,'宋体',WD_ALIGN_PARAGRAPH.JUSTIFY),
    ('IndexTerms',9.6,13,0,5,'宋体',WD_ALIGN_PARAGRAPH.LEFT),
    ('FigCaption',8.9,12.5,3,6,'宋体',WD_ALIGN_PARAGRAPH.LEFT),
    ('TableCaption',9.2,12.8,4,3,'黑体',WD_ALIGN_PARAGRAPH.CENTER),
    ('TableNote',8.5,11.7,2,5,'宋体',WD_ALIGN_PARAGRAPH.LEFT),
    ('PaperRef',9.2,11.7,0,4,'宋体',WD_ALIGN_PARAGRAPH.LEFT),
    ('Formula',10.6,20,1,2,'宋体',WD_ALIGN_PARAGRAPH.CENTER)]:
    s=style(name,sz,lead,bef,aft,bold=name in ('Heading 1','Heading 2'),cn=cn,align=align)
    s.paragraph_format.first_line_indent=Pt(0)
    if name.startswith('Heading') or name=='TableCaption':s.paragraph_format.keep_with_next=True
    if name=='FigCaption':s.paragraph_format.keep_together=True
    for border in s.element.xpath('./w:pPr/w:pBdr/*'):border.set(qn('w:val'),'nil')
for s in ['Title','EnglishTitle','TableCaption']:doc.styles[s].paragraph_format.keep_with_next=True
def columns(sec,n):
    cols=sec._sectPr.find(qn('w:cols'))
    if cols is None:cols=el('w:cols');sec._sectPr.append(cols)
    cols.set(qn('w:num'),str(n));cols.set(qn('w:space'),'325');cols.set(qn('w:equalWidth'),'1')
    grid=sec._sectPr.find(qn('w:docGrid'))
    if grid is not None:sec._sectPr.remove(grid)
    sec.page_width=Inches(8.5);sec.page_height=Inches(11)
    sec.left_margin=sec.right_margin=Inches(.73);sec.top_margin=Inches(.68);sec.bottom_margin=Inches(.66)
    sec.header_distance=Inches(.29);sec.footer_distance=Inches(.29)
def section(n,new=False):
    s=doc.add_section(WD_SECTION.NEW_PAGE if new else WD_SECTION.CONTINUOUS)
    marker=doc.paragraphs[-1];f=marker.paragraph_format
    f.line_spacing=Pt(1);f.space_before=f.space_after=Pt(0);f.first_line_indent=Pt(0)
    f.keep_with_next=False;f.keep_together=False
    columns(s,n)
def P(t,sty='Normal'):return doc.add_paragraph(t,sty)
def next_column():
    p=P('')
    f=p.paragraph_format
    f.first_line_indent=Pt(0)
    f.line_spacing=Pt(1)
    f.space_after=f.space_before=Pt(0)
    p.add_run().add_break(WD_BREAK.COLUMN)
def head(t):return P(t,'Heading 1')
def sub(t):return P(t,'Heading 2')
def lead(label,t,sty):
    p=P('',sty);p.add_run(label).bold=True;p.add_run(t);return p
def fig(fname,cap,width=6.83):
    p=P('');p.paragraph_format.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent=Pt(0);p.paragraph_format.space_after=Pt(1)
    p.paragraph_format.line_spacing=1.;p.paragraph_format.keep_with_next=True
    shape=p.add_run().add_picture(str(FIG/f'{fname}.png'),width=Inches(width))
    if fname=='Fig1_architecture':
        svg=Part(PackURI('/word/media/model_architecture.svg'),'image/svg+xml',
                 (FIG/f'{fname}.svg').read_bytes(),p.part.package)
        blip=shape._inline.xpath('.//a:blip')[0]
        extlist=el('a:extLst')
        ext=etree.SubElement(extlist,qn('a:ext'),uri='{96DAC541-7B7A-43D3-8B79-37D633B846F1}')
        asvg='http://schemas.microsoft.com/office/drawing/2016/SVG/main'
        svgref=etree.SubElement(ext,'{'+asvg+'}svgBlip',nsmap={'asvg':asvg})
        svgref.set(qn('r:embed'),p.part.relate_to(svg,RT.IMAGE))
        blip.append(extlist)
    shape._inline.docPr.set('descr',cap);P(cap,'FigCaption')
def best_in_columns(values,columns,indices=None):
    """Return zero-based body cell coordinates, retaining every tie within the comparison."""
    indices=list(range(len(values))) if indices is None else list(indices)
    selected=set()
    for col in columns:
        maximum=max(float(values[i][col]) for i in indices)
        selected.update((i,col) for i in indices if float(values[i][col])==maximum)
    return selected

def best_in_rows(values,columns):
    selected=set()
    for i,row in enumerate(values):
        maximum=max(float(row[j]) for j in columns)
        selected.update((i,j) for j in columns if float(row[j])==maximum)
    return selected

def table(title,headers,rows,widths,notes=None,small=False,best_cells=(),compact=False):
    P(title,'TableCaption')
    t=doc.add_table(rows=1+len(rows),cols=len(headers));t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
    for col,w in zip(t.columns,widths):col.width=Inches(w)
    edges=el('w:tblBorders')
    for side in ['top','left','bottom','right','insideH','insideV']:
        edges.append(el('w:'+side,**{'w:val':'single' if side in ['top','bottom'] else 'nil','w:sz':'8','w:color':'52636B'}))
    t._tbl.tblPr.append(edges)
    margins=el('w:tblCellMar')
    vertical_margin=8 if compact else 24
    for side,sz in [('top',vertical_margin),('bottom',vertical_margin),('left',35),('right',35)]:
        margins.append(el('w:'+side,**{'w:w':sz,'w:type':'dxa'}))
    t._tbl.tblPr.append(margins)
    for i,vals in enumerate([headers]+rows):
        row=t.rows[i];row._tr.get_or_add_trPr().append(el('w:cantSplit'))
        if i==0:row._tr.get_or_add_trPr().append(el('w:tblHeader'))
        for j,(value,w) in enumerate(zip(vals,widths)):
            cell=row.cells[j];cell.width=Inches(w);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p=cell.paragraphs[0];f=p.paragraph_format;f.first_line_indent=Pt(0);f.space_after=f.space_before=Pt(0)
            f.keep_with_next=i==0
            f.line_spacing=Pt(11 if compact else 12.5 if small else 13.5);f.alignment=WD_ALIGN_PARAGRAPH.LEFT if j==0 else WD_ALIGN_PARAGRAPH.CENTER
            r=p.add_run(str(value))
            typeface(r,cn='黑体' if i==0 else '宋体',size=8.6 if small else 9.2,
                     bold=i==0 or (i-1,j) in best_cells)
            if i==0:
                b=el('w:tcBorders');b.append(el('w:bottom',**{'w:val':'single','w:sz':'5','w:color':'8B949B'}));cell._tc.get_or_add_tcPr().append(b)
    if notes:P(notes,'TableNote')
    return t
def mr(txt):
    r=el('m:r');r.append(el('m:rPr'));t=el('m:t');t.text=txt;r.append(t);return r
def arg(tag,children):
    a=el(tag)
    for v in children:a.append(mr(v) if isinstance(v,str) else v)
    return a
def sb(base,idx):return arg('m:sSub',[arg('m:e',[base]),arg('m:sub',[idx])])
def sup(base,idx):return arg('m:sSup',[arg('m:e',[base]),arg('m:sup',[idx])])
def eq(items,num):
    p=P('','Formula');p._p.append(arg('m:oMath',items));p.add_run('    ('+str(num)+')')
def ref(idx,txt,url):
    p=P('','PaperRef');f=p.paragraph_format;f.left_indent=Pt(16);f.first_line_indent=Pt(-16)
    p.add_run(f'[{idx}]  ')
    link=el('w:hyperlink');link.set(qn('r:id'),p.part.relate_to(url,RT.HYPERLINK,is_external=True))
    r=el('w:r');txtel=el('w:t');txtel.text=txt;r.append(txtel);link.append(r);p._p.append(link)

columns(doc.sections[0],1)
normal_header=doc.sections[0].header.paragraphs[0]
normal_header.paragraph_format.first_line_indent=Pt(0);normal_header.paragraph_format.space_after=Pt(0)
hr=normal_header.add_run('遥感场景分类中的局部纹理与全局布局');typeface(hr,size=8)
footer=doc.sections[0].footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
footer.paragraph_format.first_line_indent=Pt(0);footer._p.append(el('w:fldSimple',**{'w:instr':'PAGE'}))
doc.core_properties.title='遥感场景分类中的局部纹理与全局布局：固定网格视觉 Transformer 的区域干预研究'
doc.core_properties.subject='EuroSAT 与 AID 的配对遮挡、同预算微调与同权重消融'
doc.core_properties.author='';doc.core_properties.last_modified_by=''
doc.settings.element.append(el('w:doNotAutoCompressPictures'))
P('遥感场景分类中的局部纹理与全局布局\n固定网格视觉 Transformer 的区域干预研究','Title')
P('Local Texture and Global Layout in Remote Sensing Scene Classification:\nA Region-Intervention Study of Fixed-Grid Vision Transformers','EnglishTitle')
lead('摘　要　','遥感图像中的工业区与住宅区常有相似屋顶，草本植被与多年生作物也可能呈现相近纹理。为检验局部特征和全图上下文对分类的作用，本文在 EuroSAT 和 AID 上比较基础视觉 Transformer（ViT）、独立卷积网络 LSEVGG 和固定网格 ViT。固定网格模型在对应位置叠加卷积纹理与图块嵌入，并可在末层根据图块键与全图的方向一致程度调整分类标记的注意力权重。EuroSAT 分层测试中，固定网格 ViT 的原图准确率为 97.78%，基础 ViT 为 95.16%。工业区与住宅区的双向误判从 6 次减至 1 次，两个植被类之间的误判从 14 次增至 21 次。以异类纹理覆盖 25% 面积时，EuroSAT 上经末层适配的标准读出将准确率从 74.15% 提至 85.09%。AID 上，鲁棒微调后的固定网格模型为 41.41%，继续训练的一致性读出模型为 54.73%。固定后者权重，仅关闭一致性修正，准确率降至 52.80%，相差 1.93 个百分点（95% 配对区间为 0.87 至 2.93）。末层内容一致性在重遮挡下提供了可测的额外收益，基线结构的变化对相似类别的影响则随类别而异。','PaperAbstract')
lead('关键词　','遥感场景分类，视觉 Transformer，空间对齐，区域干预，遮挡鲁棒性','IndexTerms')
lead('Abstract—','Similar roof textures can occur in industrial and residential scenes, just as similar vegetation textures can occur in different land-cover classes. We compare a patch-only Vision Transformer (ViT), a convolutional LSEVGG network, and a fixed-grid ViT on EuroSAT and AID. The fixed-grid model adds convolutional features to spatially corresponding patch embeddings. Its final layer can adjust class-token attention according to the alignment between each patch key and the mean direction of all normalized patch keys. On the stratified EuroSAT test set, clean accuracy was 97.78% for the fixed-grid ViT and 95.16% for the patch-only ViT. Mutual errors fell from six to one for industrial and residential scenes but rose from 14 to 21 for herbaceous vegetation and permanent crops. When other-class texture covered 25% of each image, adapting the standard readout raised EuroSAT accuracy from 74.15% to 85.09%. On AID, accuracy rose from 41.41% after robust fine-tuning to 54.73% after further training with the consistency readout. Disabling the correction at fixed weights reduced accuracy to 52.80%, a difference of 1.93 percentage points (paired 95% interval, 0.87–2.93).','EnglishAbstract')
lead('Index Terms—','Attention, occlusion robustness, remote sensing scene classification, spatial alignment, vision transformers.','IndexTerms')
section(2)
head('1　引言')
P('单个浅色屋顶很难区分工业区与住宅区，建筑物的尺度、间距和道路走向却可能提供线索。对草本植被和多年生作物，纹理近似时还需辨认田块边界及作物行列。EuroSAT 的卫星地物图像 [1] 和 AID 的航空场景图像 [2] 涵盖不同成像尺度，适于检验同一种空间建模方法对不同类别的作用。')
next_column()
P('视觉 Transformer（ViT）以图块序列为输入，通过自注意力交换不同位置的信息 [3]。卷积则能在编码前汇集邻域纹理 [4]。加入卷积分支会同时改变特征、参数量与训练过程。判断哪些因素改善分类，需要在同一批测试图像上比较结构消融、匹配训练预算并单独开关待检验的计算。')
P('本文检验三个问题。引入局部纹理后，哪些相似类之间的误判减少，哪些增加？以异类纹理覆盖部分图像时，末层继续训练后的总体收益有多大，其中有多少依赖推理时启用一致性修正？遮住注意力响应最高的图块，是否比遮住等面积的低响应或随机图块更容易改变判断？')

section(1,True)
head('2　相关工作与模型设计')
fig('Fig1_architecture','图 1　固定网格 ViT 与末层一致性读出。（a）灰格为标准卷积，每对 DW、PW 构成一个深度可分离单元。三级分别含 3、4、6 个卷积，尺寸为池化后输出。橙框标示两路对应位置。（b）前三层更新全部标记，末层读出仅用分类标记（CLS）查询。（c）同一 AID 商业区样本（commercial_119）第 1 头的原始与修正分布共用色标。在全部 65 个键上归一化，图中显示 64 个图块。',6.99)
section(2)
method_text_start=len(doc.paragraphs)
sub('2.1　卷积纹理与图块嵌入的空间对齐')
P('CvT 以卷积构造图块及注意力投影 [4]。Xu 等也在遥感分类中结合局部多尺度特征与全局注意力 [5]。基础 ViT 将非重叠图块编码为标记。独立 LSEVGG 是带通道注意力的轻量 VGG 式网络，经末端投影和全局平均池化分类。固定网格 ViT 保留图块路径，并在输入编码器前按位置加上卷积特征。')
P('输入为 64 × 64 RGB。图块分支用核与步长均为 8 的卷积得到 8 × 8 × 128 个特征值。卷积分支先做 3 × 3 常规卷积，再分三级堆叠 1、2、3 个深度可分离单元。每个单元用 3 × 3 逐通道卷积提取邻域纹理，再用 1 × 1 卷积混合通道。每级 SE 模块 [6] 先做全局平均池化，再经两层通道映射（压缩比 16）和 Sigmoid 逐通道缩放特征。经 2 倍最大池化，输出依次为 32² × 64、16² × 128 和 8² × 256。')
P('末端 1 × 1 投影将卷积特征降至 128 通道。在对应网格位置相加两路向量及二维位置编码后，展平网格并前置分类标记（CLS），形成 65 × 128 序列。四层编码器均采用预归一化、四头注意力（每头 32 维）和 128→256→128 前馈网络，两子层均有残差连接。CLS 经层归一化与线性分类头映射到 10 或 30 类。')
next_column()
sub('2.2　末层分类注意力的一致性修正')
P('异类纹理可能得到较高的分类注意力，其特征方向却与图像其余区域差异较大。本文在第 4 层保留全部键和值，用 CLS 查询，并为每个头估计各图块的内容支持度。令 uᵢ 为第 i 个图块键的单位向量，ū 为 64 个单位键的均值，μₛ 为各内积 uᵢᵀū 的均值。中心化后')
eq([sb('s','i'),' = ',sup(sb('u','i'),'T'),'ū − ',sb('μ','s'),',   ',sb('s','CLS'),' = 0'],1)
P('设 b 为 CLS 查询与全部 65 个键的点积除以 √32，V 为该头的值矩阵。标准分布 p、修正分布 p′ 及该头的输出 o 为')
eq(['p = softmax(b),   p′ = softmax(b + 4s)'],2)
eq(['o = (1 − α)pV + αp′V'],3)
P('四个头各学习一个系数 α ∈ [0,1]。拼接各头输出后，经投影、CLS 残差、前馈残差和分类头得到类别分数。标准与一致性读出从同一鲁棒微调起点分别训练。固定一致性模型的最终权重并令 α=0，可估计该次推理中内容修正带来的增量。支持度仅使用特征方向，空间位置由前述网格和位置编码提供。')

section(1,True)
for paragraph in doc.paragraphs[method_text_start:-1]:
    if paragraph.style.name=='Normal' and paragraph.text.strip():
        paragraph.paragraph_format.line_spacing=Pt(13.0)
        paragraph.paragraph_format.space_after=Pt(1.8)
head('3　数据集与实验设计')
table('表 1　三种实验划分的类别数和图像数',['划分','类别数','训练集','验证集','测试集','分组单位'],[
    ['EuroSAT 分层','10','18,900','4,050','4,050','各类别内的单幅图像'],['EuroSAT 地理','10','19,175','3,506','3,674','100 km 地理区块'],
    ['AID 分层','30','6,997','1,498','1,502','去重后各类别内的单幅图像']],[1.28,.58,.83,.76,.76,2.62])
fig('Fig2_intervention','图 2　异类纹理遮挡的构造。由左至右分别为输入图像、局部纹理（中心 16 × 16 像素）、异类供体图像和三种覆盖面积的测试图像。黄框标出被替换区域。对每幅图像，所有模型使用相同的供体与遮挡位置。',6.25)
section(2)
sub('3.1　数据来源与划分')
P('EuroSAT 包含 27,000 幅 Sentinel-2 RGB 图像，覆盖 10 类地物 [1]。图像分层实验在每一类内按约 70%、15%、15% 分配训练、验证与测试图像。为检验跨地区识别，另按图像中心坐标划分 100 km 地理区块，排除保护带内 645 幅图像，使不同集合间中心距离至少为 5 km。测试集覆盖 64 个区块。两种划分使用同一原始图像库，空间分组用于减轻邻近样本造成的过高估计 [7]。')
P('AID 包含 30 类航空场景，涵盖不同密度的住宅区以及交通、工业等设施 [2]。对 10,000 幅 600 × 600 RGB 图像计算解码像素哈希及旋转、镜像下的感知哈希，再以缩略图像素差复核，排除 1 幅重复图像和 2 幅近重复图像。将保留图像以 Lanczos 插值重采样至 64 × 64，使两套数据的图块尺寸及遮挡比例一致。各划分的归一化参数均由其训练集估计。')
next_column()
sub('3.2　训练与验证集选模')
P('基础 ViT、独立 LSEVGG 和固定网格 ViT 均从随机权重训练 100 轮。种子为 42，批量为 64，使用 AdamW 优化器，初始学习率为 3 × 10⁻⁴，权重衰减为 0.05。学习率预热 5 轮后按余弦衰减。训练时随机旋转、翻转图像，并按验证集宏平均 F1 选择权重。随后对固定网格 ViT 分三阶段微调 1、3、3 轮，联合原图与遮挡图的分类损失及基于干净图像教师预测的蒸馏损失，得到鲁棒固定网格 ViT。')
P('两种末层读出均从该鲁棒模型继续训练 100 轮。冻结卷积分支、前三个编码层及末层查询、键和值投影，仅更新末层输出投影、第二个层归一化、前馈层和分类头。每批至多 384 幅图像，各配一个原图和受扰视图。损失包含交叉熵、温度为 2 的蒸馏项（权重 0.35）和抑制供体类相对真实类得分的软间隔项（权重 0.2、间隔 1）。普通参数与混合系数的学习率分别为 10⁻⁴ 和 0.003。')
P('验证得分取四项准确率的加权平均。25% 纹理与 12.5% 纹理的权重分别为 0.40、0.30，12.5% 均值与噪声遮挡各为 0.15。以鲁棒模型为参照，分别限制原图正确数减少量、关注类别对互判增加量及均值和噪声遮挡各自的正确数减少量。三项上限在 EuroSAT 分层、地理划分和 AID 分层中依次为（8，3，30）、（7，3，26）和（3，1，11）幅。候选包括各轮权重以及末轮与起始权重的线性插值。采用更复杂的读出还需使得分提高至少 0.20 个百分点。')

section(1,True)
head('4　分类性能与跨地区验证')
rows=[]
names={'A':'基础 ViT','B':'独立 LSEVGG','C':'固定网格 ViT','R':'鲁棒固定网格 ViT','standard':'标准读出固定网格 ViT','consensus':'一致性读出固定网格 ViT'}
for a,n in names.items():
    rows.append([n,f'{int(scores.loc[("EuroSAT",a,"clean"),"parameters"]):,} / {int(scores.loc[("AID",a,"clean"),"parameters"]):,}',
                 *[v for d in ['EuroSAT','AID'] for v in [acc(d,a),acc(d,a,col='macro_f1'),acc(d,a,'texture16')]]])
table('表 2　六种单模型的参数量与分层测试性能（%）',['模型','参数量\nEuroSAT / AID','EuroSAT\n原图','EuroSAT\n宏 F1','EuroSAT\n遮挡','AID\n原图','AID\n宏 F1','AID\n遮挡'],rows,
      [1.58,1.36,.72,.72,.72,.62,.63,.65],'原图与遮挡列为总体准确率，遮挡采用覆盖 25% 面积的硬边界异类纹理。宏 F1 为原图测试中各类别 F1 的等权平均。粗体表示各指标列的最高值。',True,best_cells=best_in_columns(rows,range(2,8)))
fig('Fig3_accuracy','图 3　异类纹理覆盖面积与测试准确率。零覆盖对应原图，三幅图使用相同纵轴范围。EuroSAT 地理留出比较鲁棒固定网格 ViT 与预先固定第 58 轮的标准读出模型。其余两幅图给出两种读出各自经验证集选择后的结果。',6.85)
section(2)
sub('4.1　配对遮挡与评价指标')
P('对每幅测试图像，从同一测试集抽取另一类别的供体，以其相同位置的纹理替换原图矩形，并保留原图标签。CutMix 按区域面积混合训练标签 [8]，本实验则检验受到局部干扰后保留原场景判断的能力。16 × 16、16 × 32（或 32 × 16）、32 × 32 的矩形分别覆盖 6.25%、12.5%、25% 的面积。另外测试训练集均值填充、归一化空间中标准差为 0.6 的高斯噪声，以及边界向内渐变 5 像素的异类纹理。')
P('报告总体准确率和宏平均 F1。两个模型的准确率差以同一测试图像上的成对预测计算。分层划分按真实类别有放回重抽样 5,000 次，地理划分按完整测试区块重抽样 10,000 次，取百分位数构造 95% 区间。百分点差均由未舍入的正确数计算。以固定网格 ViT 对比基础 ViT，EuroSAT 和 AID 的原图准确率分别提高 2.62 和 8.72 个百分点，配对 95% 区间分别为 [1.95, 3.28] 和 [6.52, 10.85]。')
next_column()
sub('4.2　原图与异类纹理遮挡下的识别')
P('表 2 中，独立 LSEVGG 在两个数据集上均取得最高原图准确率（97.80%、84.02%），其与固定网格 ViT 的配对差值区间均包含零。')
P('EuroSAT 选中第 58 轮的标准读出。相对鲁棒固定网格 ViT，25% 纹理覆盖下净多判对 443 幅（+10.94 个百分点），错判为供体类别的图像由 420 幅减至 241 幅，原图少判对 22 幅。AID 选中第 85 轮的一致性读出。重遮挡下净多判对 200 幅（+13.32 个百分点，95% 区间 [11.38, 15.31]），原图少判对 11 幅。遮挡边界渐变时，准确率由 54.73% 升至 64.18%。')
P('在 EuroSAT 地理留出测试中，第 58 轮标准读出使原图准确率由 91.75% 降至 91.26%，重遮挡准确率由 71.91% 升至 80.97%（+9.06 个百分点，区块重抽样 95% 区间 [7.23, 10.82]）。该轮次超出新验证集的原图与易混类容差，地理验证仍选用鲁棒固定网格 ViT。')

section(1,True)
head('5　空间结构、微调与一致性读出的消融')
fig('Fig4_paired_effects','图 4　原图和 25% 纹理覆盖下的配对准确率差及 95% 区间。差值为比较方法减参照方法，竖虚线表示零。地理留出按区块重抽样，其余按类别分层重抽样。两种骨干的鲁棒微调使用相同预算。左右横轴范围不同。',6.72)
section(2)
sub('5.1　固定网格的空间结构')
sp=pd.read_csv(AUD/'spatial_paired.csv').set_index('right')
spatial_accuracy=pd.read_csv(AUD/'eurosat_model_inventory.csv').set_index('arm')['accuracy']
spatial_rows=[['固定网格 ViT',acc('EuroSAT','C'),'参照','—']]
for g,n in [('A','基础 ViT'),('B','独立 LSEVGG'),('D','移除位置编码'),('E','均值广播'),('F','两层编码器'),('Dist','距离偏置（随机初始化）')]:
    spatial_rows.append([n,pct(spatial_accuracy.loc[g]),f'{sp.loc[g].delta_pp:+.2f}',f'[{sp.loc[g].lo95_pp:+.2f}, {sp.loc[g].hi95_pp:+.2f}]'])
table('表 3　EuroSAT 原图准确率与空间结构的配对差值',['模型或变体','准确率\n（%）','差值¹','95% 区间¹'],spatial_rows,
    [1.03,.54,.61,1.11],'¹ 完整固定网格 ViT 减去该行模型，单位为百分点。粗体为最高原图准确率。',True,best_cells=best_in_columns(spatial_rows,[1]))
P('在同一批 4,050 幅原图中，固定网格 ViT 相对基础 ViT 纠正 151 幅，同时新增 45 幅错误。分别删除显式位置编码、将局部纹理平均后广播至整个网格、或将编码器从四层减至两层，准确率降幅为 0.25 至 0.27 个百分点，三项区间均包含零。因此，卷积分支的总体增益尚难归因于某一部件。删除位置编码后，卷积仍保留局部邻域信息。')
sub('5.2　相同微调预算下的骨干比较')
P('在 AID 上，两种骨干按相同数据顺序和选模规则微调 7 轮。独立 LSEVGG 和固定网格 ViT 的重遮挡准确率分别从 43.14% 升至 48.74%、从 33.09% 升至 41.94%。41.94% 来自此次配对复训，表 2 的 41.41% 来自读出适配的起始模型。复训后的独立 LSEVGG 多判对 102 幅（+6.79 个百分点，95% 区间 [4.26, 9.32]）。一致性读出的 54.73% 包含额外 100 轮适配。')
next_column()
sub('5.3　固定权重下的一致性读出')
readout_rows=[[n,acc('EuroSAT',g,'texture16'),acc('AID',g,'texture16')] for g,n in [('consensus','各头使用所学系数'),('selected_off','混合系数置零'),('shared_mix','各头共享系数均值')]]
readout_rows.append(['图块支持度置乱¹','81.60–81.80','52.20–52.80'])
table('表 4　固定模型权重后的重遮挡准确率（%）',['推理时的设置','EuroSAT','AID'],readout_rows,[1.43,.92,.94],'¹ 四种固定排列下的准确率范围。粗体表示各数据集并列最高值。',True,best_cells=best_in_columns(readout_rows,[1,2],range(3)))
P('一致性读出消融固定模型参数。EuroSAT 使用训练终点权重占 75% 的插值候选，AID 使用验证选出的第 85 轮权重。将混合系数置零时，输出投影和分类头仍保留适配后的参数，因而可估计推理时一致性修正的独立贡献。')
P('启用一致性修正后，EuroSAT 纠正 79 幅并新增 25 幅错误，净增 1.33 个百分点（95% 区间 [0.86, 1.85]）。AID 纠正 48 幅并新增 19 幅错误，净增 1.93 个百分点（[0.87, 2.93]）。仅置乱支持度与图块的对应关系，两套数据的准确率均下降。将四头混合系数替换为各头均值后，11 种测试条件的逐图预测全部一致。EuroSAT 四头系数均为 0.75，AID 为 0.999 至 1。当前证据支持保留图块与其支持度的对应关系，各头独立系数的作用尚待验证。')

section(1,True)
head('6　相似类别、混淆方向与响应区域')
fig('Fig5_EuroSAT_confusion','图 5　标准读出固定网格 ViT 在 EuroSAT 原图和 25% 纹理遮挡下的混淆矩阵。横轴为预测类，纵轴为真实类。数字为样本数，底色为该真实类中的占比，空格表示零。两图使用同一批 4,050 幅测试图像及相同色阶。',6.58)
section(2)
sub('6.1　相似类别的召回率与双向误判')
maps={'EuroSAT':{'Industrial':'工业区','Residential':'住宅区','HerbaceousVegetation':'草本植被','PermanentCrop':'多年生作物'},
      'AID':{'Industrial':'工业区','Commercial':'商业区','DenseResidential':'高密度住宅','MediumResidential':'中密度住宅','SparseResidential':'低密度住宅'}}
rr=[]
for d,display in maps.items():
    chosen='standard' if d=='EuroSAT' else 'consensus'
    for key,n in display.items():
        vals=[pct(recalls.loc[(d,m,v,key),'recall']) for m,v in [('A','clean'),('C','clean'),('C','texture16'),(chosen,'texture16')]]
        rr.append([d+' '+n,*vals])
table('表 5　相似地物类别的召回率（%）',['数据集与\n真实类别','基础\nViT¹','固定\n网格¹','固定\n网格²','适配\n读出²'],rr,[1.23,.48,.52,.52,.54],'¹ 原图。² 25% 纹理遮挡。适配读出在 EuroSAT 为标准读出，在 AID 为一致性读出。粗体在每行相同条件的两模型间比较。',True,best_cells=best_in_rows(rr,[1,2])|best_in_rows(rr,[3,4]))
P('从基础 ViT 改为固定网格 ViT 后，EuroSAT 工业区与住宅区的双向误判由 6 幅减至 1 幅，草本植被与多年生作物则由 14 幅增至 21 幅。两种植被的总体召回率仍有提高，说明其误分到其他类别的次数下降。AID 低密度住宅的原图召回率由 95.56% 降至 91.11%。')
next_column()
P('AID 高密度住宅在重遮挡下的召回率从固定网格 ViT 的 6.45% 升至一致性读出模型的 59.68%，同一读出对工业区的召回率为 39.66%。现有实验在统一分辨率下比较模型，尚难区分各尺度建筑与道路纹理对这些类别的贡献。')
sub('6.2　响应排序的区域遮挡检验')
P('对 ViT 使用注意力展开（Attention Rollout），沿含残差的编码层传播分类标记的响应，得到 8 × 8 图块排序 [9]。对独立 LSEVGG 使用预测类的 Grad-CAM [10]。在表 5 所列类别中，以训练集均值分别遮挡响应最高、最低或随机选取的 8 个图块。三种干预都覆盖 12.5% 的面积，选中图块不要求相邻。')
P('EuroSAT 四类共 1,650 幅图像。标准读出模型在高响应、低响应、随机遮挡下的准确率依次为 96.12%、96.36%、96.67%，高响应相对随机遮挡的差值为 −0.55 个百分点（95% 区间 [−1.39, 0.30]）。AID 五类共 261 幅，一致性读出模型相应为 77.78%、81.23%、82.38%。高响应相对随机遮挡降低 4.60 个百分点（差值区间 [−8.81, −0.38]），相对低响应降低 3.45 个百分点（[−8.43, 1.15]）。AID 独立 LSEVGG 的高、低响应遮挡差为 −16.48 个百分点（[−22.61, −10.73]），跨模型解读须考虑响应估计方法的差别。')

section(1,True)
fig('Fig6_response','图 6　区域遮挡改变预测的三个实例。由左至右为输入图像、按单幅图像归一化的注意力展开图，以及遮挡最高、最低响应图块后的预测。两种干预均遮挡 8 个图块。左侧给出真实类别，图像下方给出模型预测。',5.86)
section(2)
sub('6.3　错误样本的空间特征')
P('图 6 中，遮挡高响应图块后，模型将草本植被误判为多年生作物，将商业区误判为高密度住宅。遮挡相同面积的低响应图块时，两幅仍分类正确。港口样本在原图中误判为桥梁，遮挡高响应或低响应区域后均恢复为港口。可见，造成预测变化的区域也可能参与了原先的错误判断。三例按预测变化选取，发生频率由 6.2 节的完整子集统计估计。')
P('AID 一致性读出模型在 1,502 幅原图上正确分类 1,242 幅（附图 S1）。广场、城市中心、学校的正确数分别为 24/50、23/39、27/45，森林与草地分别为 38/38、42/42。方向性错误中，7 幅港口判作桥梁，6 幅度假区判作学校。岸线和桥面都可形成线状结构，度假区与学校也可能同时具备围合空地和楼群。现有场景级标签尚不足以验证模型是否依赖这些具体地物。')
next_column()
head('7　讨论')
sub('7.1　空间线索的作用与适用范围')
P('两套数据表明，遮挡下的改善来自两个环节。用原图与遮挡图微调骨干即可提升识别率。固定末层权重后，按图块分配一致性支持度比关闭修正或打乱支持度更准确。后一项结果说明，图块与全图内容的一致程度为末层注意力提供了额外的判别信息。由遮挡实验得到的解释限于分类决策对给定干预的敏感度。')
P('EuroSAT 地理留出中，第 58 轮标准读出提高重遮挡准确率，同时降低原图准确率，未满足新验证集的选模条件。AID 上独立 LSEVGG 含 256,826 个参数，原图准确率居表 2 六个单模型之首。模型比较须同时说明输入条件、地理划分及参数规模。表 6 进一步比较既有结构变体与集成模型的精度和代价。')
P('主比较采用单一随机种子，区间反映测试图像或地理区块的抽样波动。多轮研究沿用同一测试基准，部分消融属回顾性检验，区间未作多重比较校正。AID 分层仍可能将邻近场景分配至不同集合。两套数据分别训练模型，跨域零样本性能仍待测量。合成纹理遮挡所模拟的局部干扰与真实云层、运动模糊及遮挡物的成像机制也存在差异。')

section(1,True)
sub('7.2　既有模型的结构差异与分类表现')
inventory=pd.read_csv(AUD/'eurosat_model_inventory.csv').set_index('arm')
variants=[
    ('B','独立 LSEVGG','三级卷积后全局平均池化'),
    ('G','窄通道 LSEVGG','第三级输出由 256 通道减至 192 通道'),
    ('I','串行卷积制块 ViT','卷积制块器连接三层 96 维编码器'),
    ('C','固定网格 ViT','局部特征与原图块相加，四层保持 8 × 8 网格'),
    ('J','前馈层卷积 ViT','在前馈层的扩展通道中加入逐通道卷积'),
    ('pyramid','金字塔 ViT','第二层后将 8 × 8 图块池化为 4 × 4'),
    ('regional','区域键值 ViT','后两层保留细粒度查询，聚合区域键和值'),
    ('distance','距离偏置 ViT','从鲁棒权重初始化，按图块间棋盘距离修正注意力'),
    ('K','局部辅助分类头','以卷积分支的分类分数修正全局输出'),
    ('L','置信度门控局部分类头','最大全局类别概率不超过 0.80 时引入局部分数'),
    ('M','图块均值读出','均匀汇聚末层图块，验证选中的辅助权重为零'),
    ('N','图块注意力读出','学习图块汇聚权重，验证选中的辅助权重为零'),
    ('consensus','一致性读出固定网格 ViT','在第四层按图块键的支持度修正分类注意力'),
    ('equal','三模型等权集成','对三个独立模型的类别概率取算术平均'),
    ('gate','三模型门控集成','以置信度和前两类概率差估计三个模型的权重')]
variant_rows=[]
variant_scores=[]
for key,name,definition in variants:
    v=inventory.loc[key]
    variant_rows.append([name,definition,f'{int(v.parameters):,}',pct(v.accuracy),f'{100*v.macro_f1:.3f}'])
    variant_scores.append([None,None,None,v.accuracy,v.macro_f1])
single=[i for i,(key,*_) in enumerate(variants) if key not in ('equal','gate')]
ensemble=[i for i in range(len(variants)) if i not in single]
comparison_table=table('表 6　不同结构在 EuroSAT 分层测试原图上的分类结果',
      ['模型','主要结构差异','参数量','准确率（%）','宏 F1（%）'],
      variant_rows,[1.61,2.91,.87,.83,.80],
      '共 4,050 张图。末两行为集成，成员均为独立 LSEVGG、固定网格 ViT 和前馈层卷积 ViT。按未舍入数值分别加粗单模型和集成组内最高值。宏 F1 保留三位小数以区分接近结果。各结构沿用各自训练方案，前馈层卷积模型曾重启优化器。',True,
      best_cells=best_in_columns(variant_scores,[3,4],single)|best_in_columns(variant_scores,[3,4],ensemble))
for cell in comparison_table.rows[1+ensemble[0]].cells:
    border=el('w:tcBorders')
    border.append(el('w:top',**{'w:val':'single','w:sz':'5','w:color':'8B949B'}))
    cell._tc.get_or_add_tcPr().append(border)
for row in comparison_table.rows[1:]:
    row.cells[1].paragraphs[0].alignment=WD_ALIGN_PARAGRAPH.LEFT
section(2)
sub('卷积介入的位置')
P('窄通道 LSEVGG 将参数量从 254,246 减至 174,690，减少 31.3%，原图准确率由 97.80% 降至 97.60%。串行卷积制块 ViT 的参数量与独立 LSEVGG 接近，原图准确率为 95.48%。该变体同时改变了制块方式、隐藏维度和层数，无法单独估计卷积制块的影响。')
P('金字塔模型在编码中途减少图块，区域键值模型仅压缩注意力的键和值。两者参数量均与固定网格 ViT 相同，原图准确率分别为 97.46% 和 97.43%。压缩发生在不同位置，但两种方案在本次测试中均未超过保留完整网格的模型。')
next_column()
sub('分类分数融合与注意力修正')
P('局部辅助分类头直接叠加卷积证据，准确率为 96.81%。加入置信度门控后升至 97.83%，比独立 LSEVGG 多判对一张原图。如此小的差距不足以确定两者在新样本上的顺序。两种图块辅助读出的权重均被验证集选为零，测试时退化为固定网格 ViT，因而结果与基线相同。')
P('三模型等权集成判对 3,982 张，比独立 LSEVGG 多 21 张，推理时需要运算三个骨干。三模型门控集成在验证阶段入选，其原图测试正确数比等权集成少一张。一致性读出直接修正单个编码器内部的注意力分布，仅增加四个参数。其设计依据来自同权重条件下的重遮挡收益，表 6 的原图排名衡量的是另一项性能。')

section(2,True)
head('8　结论')
P('在 EuroSAT 和 AID 上，将卷积纹理与图块按空间位置融合，均提高了基础 ViT 的原图分类准确率。改善的方向随类别而异。在 EuroSAT 上，工业区与住宅区的相互误判减少，草本植被与多年生作物的相互误判增加。独立 LSEVGG 在两套数据上仍具有竞争力。')
P('在 25% 异类纹理覆盖下，AID 的一致性读出模型比鲁棒固定网格 ViT 高 13.32 个百分点。固定最终权重后，启用支持度修正的增益为 1.93 个百分点。前一差值包含继续训练与读出设计的共同作用，后一差值量化该检查点在推理时启用修正的边际贡献。')
P('验证集对三种划分给出了不同选择。EuroSAT 图像分层划分选中标准读出，地理划分保留鲁棒固定网格 ViT，AID 选中一致性读出。后续可通过多随机种子重复、更高分辨率输入和无人机实拍遮挡，检验这一取舍能否推广。')
head('数据与复现材料')
P('EuroSAT RGB 与 AID 的获取方式见数据集原始文献 [1]、[2]。训练与测试使用固定划分清单。项目中的 final_controls.py 实现同预算微调，final_evaluate.py 评估同权重开关和图块支持度置乱，final_audit.py 从逐图预测计算配对差值与宏 F1。')
next_column()
head('参考文献')
refs=[
('P. Helber, B. Bischke, A. Dengel, and D. Borth, “EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification,” IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens., vol. 12, no. 7, pp. 2217–2226, 2019.','https://doi.org/10.1109/JSTARS.2019.2918242'),
('G.-S. Xia et al., “AID: A benchmark data set for performance evaluation of aerial scene classification,” IEEE Trans. Geosci. Remote Sens., vol. 55, no. 7, pp. 3965–3981, 2017.','https://captain-whu.github.io/AID/'),
('A. Dosovitskiy et al., “An image is worth 16x16 words: Transformers for image recognition at scale,” in Proc. Int. Conf. Learn. Represent., 2021.','https://arxiv.org/abs/2010.11929'),
('H. Wu et al., “CvT: Introducing convolutions to vision transformers,” in Proc. IEEE/CVF Int. Conf. Comput. Vis., 2021, pp. 22–31.','https://openaccess.thecvf.com/content/ICCV2021/html/Wu_CvT_Introducing_Convolutions_to_Vision_Transformers_ICCV_2021_paper.html'),
('C. Xu, J. Shu, Z. Wang, and J. Wang, “A scene classification model based on global-local features and attention in Lie group space,” Remote Sens., vol. 16, no. 13, Art. no. 2323, 2024.','https://doi.org/10.3390/rs16132323'),
('J. Hu, L. Shen, and G. Sun, “Squeeze-and-excitation networks,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit., 2018, pp. 7132–7141.','https://openaccess.thecvf.com/content_cvpr_2018/html/Hu_Squeeze-and-Excitation_Networks_CVPR_2018_paper.html'),
('D. R. Roberts et al., “Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure,” Ecography, vol. 40, no. 8, pp. 913–929, 2017.','https://doi.org/10.1111/ecog.02881'),
('S. Yun et al., “CutMix: Regularization strategy to train strong classifiers with localizable features,” in Proc. IEEE/CVF Int. Conf. Comput. Vis., 2019, pp. 6023–6032.','https://openaccess.thecvf.com/content_ICCV_2019/html/Yun_CutMix_Regularization_Strategy_to_Train_Strong_Classifiers_With_Localizable_Features_ICCV_2019_paper.html'),
('S. Abnar and W. Zuidema, “Quantifying attention flow in transformers,” in Proc. 58th Annu. Meeting Assoc. Comput. Linguist., 2020, pp. 4190–4197.','https://aclanthology.org/2020.acl-main.385/'),
('R. R. Selvaraju et al., “Grad-CAM: Visual explanations from deep networks via gradient-based localization,” in Proc. IEEE Int. Conf. Comput. Vis., 2017, pp. 618–626.','https://arxiv.org/abs/1610.02391')]
for i,(txt,url) in enumerate(refs,1):ref(i,txt,url)
section(1,True)
head('补充材料　AID 逐类混淆矩阵')
fig('FigS1_AID_confusion','图 S1　AID 验证入选的一致性读出，1,502 张干净测试图。横轴为预测类、纵轴为真实类。格内数字为图像数，颜色为各真实类别内的占比。空格表示零。每一类别至少有 33 张测试样本。',7.02)
P('三种住宅密度之间合计发生 1 次跨类误判，商业区与工业区之间合计发生 2 次。广场、城市中心和学校的原图召回率偏低，各行的非对角线计数给出相应的错误去向。','TableNote')
section(1,True)
head('补充材料　两种输入条件下的逐类召回率')
P('每行对应同一组真实类别样本。原图与 25% 异类纹理覆盖分别比较三种模型，粗体为该输入条件下的最高召回率，正确数相同者并列加粗。模型名称中的“固定网格”指未经鲁棒微调的固定网格 ViT。','TableNote')
class_names={
    'AnnualCrop':'一年生作物','Forest':'森林','HerbaceousVegetation':'草本植被','Highway':'公路',
    'Industrial':'工业区','Pasture':'牧场','PermanentCrop':'多年生作物','Residential':'住宅区',
    'River':'河流','SeaLake':'海洋与湖泊','Airport':'机场','BareLand':'裸地','BaseballField':'棒球场',
    'Beach':'海滩','Bridge':'桥梁','Center':'城市中心','Church':'教堂','Commercial':'商业区',
    'DenseResidential':'高密度住宅','Desert':'沙漠','Farmland':'农田','Meadow':'草地',
    'MediumResidential':'中密度住宅','Mountain':'山地','Park':'公园','Parking':'停车场',
    'Playground':'运动场','Pond':'池塘','Port':'港口','RailwayStation':'火车站','Resort':'度假区',
    'School':'学校','SparseResidential':'低密度住宅','Square':'广场','Stadium':'体育场',
    'StorageTanks':'储罐区','Viaduct':'高架桥'}
for no,ds,selected,selected_label in [(1,'EuroSAT','standard','标准读出'),(2,'AID','consensus','一致性读出')]:
    rows=[]
    counts=[]
    for label,item in recalls.xs((ds,selected,'clean')).iterrows():
        stats=[recalls.loc[(ds,arm,view,label)] for view in ('clean','texture16') for arm in ('A','C',selected)]
        assert all(int(x.n)==int(item.n) for x in stats)
        rows.append([class_names[label],f'{int(item.n)}',*[pct(x.recall) for x in stats]])
        counts.append([None,None,*[int(x.hits) for x in stats]])
    headers=['真实类别','样本数']+[f'{view}\n{name}' for view in ('原图','25% 遮挡') for name in ('基础 ViT','固定网格',selected_label)]
    table(f'表 S{no}　{ds} 分层测试集中三种模型的逐类召回率（%）',headers,rows,
          [1.22,.56,.85,.85,1.00,.85,.85,.85],small=True,compact=True,
          best_cells=best_in_rows(counts,[2,3,4])|best_in_rows(counts,[5,6,7]))
doc.save(OUT/f'{STEM}.docx')
print(OUT/f'{STEM}.docx')
