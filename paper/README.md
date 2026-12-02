# 遥感场景分类中的局部纹理与全局布局

论文比较基础 ViT、独立 LSEVGG、固定网格 ViT 及其末层读出变体，考察它们在 EuroSAT 和 AID 上如何利用局部纹理和全局布局。

| 材料 | 内容 |
| --- | --- |
| [论文 PDF](遥感场景分类中的局部纹理与全局布局.pdf) · [可编辑 Word 稿](遥感场景分类中的局部纹理与全局布局.docx) | 11 页，含中英文摘要、模型结构、配对遮挡实验、消融、混淆矩阵与逐类召回率 |
| [科研汇报 PPT](遥感场景分类_科研汇报.pptx) | 18 页，覆盖研究问题、模型设计、数据、实验与结论 |
| [模型结构图 SVG](figures/Fig1_architecture.svg) · [PDF](figures/Fig1_architecture.pdf) · [全部插图](figures/) | 图 1–6 及附图 S1，提供矢量图和高清 PNG |
| [实验汇总](../reports/final_42/) · [AID 结果](../reports/aid_42/) | 模型参数、准确率、宏 F1、逐类结果与配对统计 |

正文表 2 比较六种单模型。表 6 单列 EuroSAT 历史结构及三模型集成，分别标记组内最高值。附表 S1 和 S2 按真实类别分别比较原图和 25% 异类纹理遮挡。

## 用归档结果重建 Word 文稿

从仓库根目录运行以下命令。脚本读取 `reports/final_42/` 的实验表与 `paper/figures/` 中的插图，在 `paper/build/` 生成 Word 稿。

```shell
python -m pip install pandas python-docx
python paper/manuscript.py
```

Windows 安装桌面版 Word 后，可在 PowerShell 中导出 PDF。同目录下将得到与新生成的 Word 稿对应的 PDF。

```powershell
./paper/export_word.ps1 -Document "paper/build/遥感场景分类中的局部纹理与全局布局.docx"
```

## 重绘插图

安装项目根目录的依赖并准备中文字体（如微软雅黑或 Noto Sans CJK SC），然后运行以下命令。

```shell
python -m pip install -r requirements.txt
python paper/figures.py summary
```

此命令从模型实现和已归档的统计量重绘图 1、3、4、5 与附图 S1，输出到 `paper/build/figures/`。图 1 的注意力示例保存在 [architecture_example.npz](assets/architecture_example.npz)，内含样本标识、注意力、图块支持度和检查点 SHA-256。

重绘图 2 和图 6 还需要两数据集的预处理图像、原实验划分和对应的验证入选权重。按照[项目说明](../README.md)准备本地 `data/` 和 `results/`，确认模型摘要值与 [verification.json](../reports/final_42/verification.json) 一致后，运行 `python paper/figures.py all`。全部图生成后，使用 `python paper/manuscript.py --figures paper/build/figures` 可将新图排入文稿。图 6 的[样本记录](assets/cases.json)依次列出样本标识、真实类别、原图预测、高响应遮挡预测和低响应遮挡预测。
