# 遥感场景分类中的局部纹理与全局布局

在 EuroSAT 和 AID 上比较基础 ViT、独立 LSEVGG 与固定网格 ViT，检验相似类别识别、地理留出及局部遮挡下的表现。主要实验使用随机种子 42。

| 资料 | 仓库入口 |
|---|---|
| 双栏论文、汇报与插图 | [11 页论文 PDF](paper/遥感场景分类中的局部纹理与全局布局.pdf) · [可编辑 Word](paper/遥感场景分类中的局部纹理与全局布局.docx) · [18 页汇报 PPT](paper/遥感场景分类_科研汇报.pptx) · [模型架构与论文复现](paper/README.md) |
| 模型与推理 | [网络结构](models.py) · [LSEVGG 卷积模块](local_features.py) · [四个已验证权重及预处理参数](release_models/models.json) · [单图推理](predict_scene.py) |
| 实验记录 | [准确率、宏 F1 与遮挡强度](reports/final_42/model_results.csv) · [逐类召回率](reports/final_42/class_results.csv) · [配对消融](reports/final_42/control_paired.csv) · [模型变体验证记录](reports/final_42/eurosat_model_inventory.csv) |
| 数据与划分 | [EuroSAT 原始数据](https://zenodo.org/records/7711810) · [AID 原始数据](https://captain-whu.github.io/AID/) · [AID 去重与划分](reports/aid_42/preparation.json) · [地理留出结果](reports/geographic_42/metrics.csv) |

## 结题报告与复核入口

[28 页项目结题报告](reports/final_42/遥感地物空间关系建模_项目结题报告.pdf) 汇集了模型对照、遮挡干预、地理划分与 AID 实验的原始结果。[分划分核验清单](reports/final_42/verification.json)记录各实验使用的数据清单和检查点摘要。

逐图划分清单保存了训练、验证与测试的分配及训练集归一化参数，可按对应实验核验。[EuroSAT 分层](reports/manifest.json) · [EuroSAT 地理留出](reports/geographic_42/manifest.json) · [AID 分层](reports/aid_42/manifest.json)

EuroSAT 随机划分由验证集选中标准 CLS 读出，地理留出保留 R，AID 选中第 85 轮一致性读出。AID 同配方复训后，独立 LSEVGG 和固定网格在 25% 异类纹理覆盖下分别为 48.74% 和 41.94%。最终一致性模型达到 54.73%；同一权重关闭一致性项后为 52.80%。三种划分独立汇总，历史未完成的 H 保留试跑状态。

原始各阶段训练与评估完成后，依次运行下列脚本。前两步需要对应原始图像、缓存、已锁定检查点和 CUDA；后两步分别生成审计表和有书签的综合 PDF。仅根据仓库内随附结果重排结题论文，可以直接运行最后一行。PDF 环境另需 `reportlab`、`pypdf` 和 Windows 微软雅黑。

    python final_controls.py
    python final_evaluate.py
    python final_audit.py
    python final_report.py

克隆后安装下文依赖，即可运行 `python predict_scene.py --model aid-consensus --image your-image.jpg`。仓库中的 `release_models/` 包含四份模型权重、类别顺序、归一化统计和 SHA-256；推理入口会校验权重。其余可用模型为 `aid-cnn`、`eurosat-standard` 和 `eurosat-geo-r`。EuroSAT 输入为原生 64 × 64 RGB 图像，AID 输入在推理时经 Lanczos 重采样。

## AID 第二数据集

在 1,502 张测试图上，独立 LSEVGG 的干净准确率最高（84.02%）。固定网格 C 为 83.49%，基础 ViT 为 74.77%。验证集选中的第 85 轮一致性读出在干净图上为 82.69%，25% 区域被异类纹理替换时为 54.73%；同条件下 R 为 41.41%，标准读出为 53.53%。一致性读出相对 R 在重遮挡下净多判对 200 张，按类分层的图像配对 95% 区间为 +11.38 至 +15.31 个百分点。

从 [AID 项目主页](https://captain-whu.github.io/AID/) 下载 30 类图像包。在本目录运行以下命令，第一步将原图写入 `data/AID/`，逐张校验、去重、分层划分并生成 64 × 64 输入缓存。训练入口会先校验缓存和清单，再训练 A、B、C 各 100 轮、重建鲁棒固定网格 R，并从 R 分别训练标准和一致性读出各 100 轮。需要 Python 3.10 以上、PyTorch 2.3 以上和 CUDA；中文 PDF 使用 ReportLab 和 Windows 微软雅黑。

    python aid_prepare.py --zip ../AID_dataset.zip
    python aid_run.py
    python aid_report.py

种子 42，6,997 张训练、1,498 张验证、1,502 张测试，排除 3 张重复样本。骨干按验证集宏 F1 选轮。末层候选按验证保护条件筛选，相对 R 干净图最多减少 3 个正确预测、两组关注类别的互判总数最多增加 1、均值和噪声遮挡各最多减少 11 个正确预测。候选分数按 0.40／0.30／0.15／0.15 加权 25% 纹理、12.5% 纹理、12.5% 均值及 12.5% 噪声准确率。引入下一种读出需较当前方案至少提升 0.20 个百分点。固定 58 轮与固定 75% 插值另列。

[实验报告](reports/aid_42/AID_模型对照实验.pdf) · [全条件指标](reports/aid_42/metrics.csv) · [逐类指标](reports/aid_42/per_class.csv) · [划分与去重](reports/aid_42/preparation.json) · [配对差值与区间](reports/aid_42/paired.csv)

## EuroSAT 地理留出验证

沿用种子 42。取得公开的 GeoTIFF 中心坐标索引后，27,000 张 RGB 按类别和文件名全部匹配。使用 100 km 地理网格划分，并在集合间保留至少 5 km 的样本中心距离。训练／验证／测试图像数为 19,175／3,506／3,674，另有 645 张位于保护带。测试覆盖 64 个独占区块。基础 C 从随机初始化训练 100 轮，随后重建 R 并训练标准读出 100 轮，旧划分的权重只用于历史结果说明。

| 测试条件 | 地理基线 R | 固定第 58 轮标准读出 |
|---|---:|---:|
| 干净图 | 91.75% | 91.26% |
| 12.5% 异类纹理 | 88.19% | 89.47% |
| 25% 异类纹理 | 71.91% | 80.97% |
| 25% 软边异类纹理 | 76.57% | 83.23% |
| 12.5% 噪声 | 92.22% | 90.75% |

第 58 轮由此前的随机划分实验预先确定。25% 硬边纹理净增 333 张，配对区块自助法 95% 区间为 +7.23 至 +10.82 个百分点。沿用原有验证保护条件重新选模时，保留了微调前的 R。固定第 58 轮在新验证集的干净图少答对 117 张，两类植被互判多 58 张，超过相应容许值 7 张和 3 张。

从[公开逐图坐标索引](https://github.com/pappoja/eurosat/blob/main/data/csv_data/dataset_index.csv)下载 CSV 到 `data/EuroSAT_locations.csv`。官方 RGB 文件和用于坐标抽查的多光谱 TIFF 来自 [EuroSAT v2](https://zenodo.org/records/7711810)。下面的命令使用独立输出目录 `results/geographic_42`。抽查需 tifffile，报告渲染需 ReportLab 和 Windows 微软雅黑。

    python geographic_split.py
    python geographic_verify.py --fetch-samples
    python geographic_run.py
    python geographic_report.py

[地理留出实验报告](reports/geographic_42/EuroSAT_地理留出验证.pdf) · [全部条件的准确率与宏 F1](reports/geographic_42/metrics.csv) · [固定轮次的区块配对区间](reports/geographic_42/paired_fixed58.csv)

## 100 轮 ViT 末层微调与区域一致性消融

针对 25% 异类纹理覆盖后模型容易预测为贴入类别的问题，从上一轮的 R 权重开展同预算对照。冻结卷积分支、前三层 ViT 以及末层的 Q/K/V，训练末层输出投影、前馈网络、归一化与分类头，共 84,234 个参数。每个训练样本使用一个固定的旋转／翻转视图，并在预计算的四个受扰视图中逐轮抽样；纹理供体来自训练集其他类别。两组均训练 100 轮，使用相同样本顺序、增强视图、干净图蒸馏和供体类别惩罚。

候选结构在 CLS 的四个注意力头内分别学习一个混合系数。对图块键向量作单位化，计算各图块与全图图块的平均余弦相似度。把居中的相似度加入原注意力分数得到第二组分布，再按头混合两组分布。缓存只保存冻结部分的输出，测试通过完整模型直接读取原图。

| 模型 | 训练后总参数 | 干净准确率 | 12.5% 异类纹理 | 25% 异类纹理 | 25% 软边异类纹理 | 12.5% 噪声 |
|---|---:|---:|---:|---:|---:|---:|
| 上轮鲁棒 R | 817,190 | 97.73% | 92.89% | 74.15% | 79.58% | 96.02% |
| 标准读出微调 | 817,190 | 97.19% | 94.00% | 85.09% | 87.63% | 95.11% |
| 区域一致性读出 | 817,194 | 97.60% | 94.57% | 83.16% | 86.02% | 95.73% |

固定种子 42。用 4,050 张验证图选权重，干净图最多少对 8 张、两类植被双向互判最多增加 3 张、12.5% 均值和噪声各最多少对 30 张。满足约束时按四种遮挡的加权准确率排序。训练后对两组末轮权重与原 R 做了相同的 25%、50%、75%、100% 插值复核，仍只用验证集。正式入选的是标准读出第 58 轮；一致性候选采用第 100 轮的 75% 权重差。两组在 5 个验证条件上的整图推理命中数均与缓存选模一致。

测试使用另外 4,050 张图，并复用上轮的相同供体和坐标。25% 硬边纹理下，标准读出相对 R 多答对 443 张，误判成供体的次数从 420 降到 241，但干净图少对 22 张。关闭一致性候选的四个系数并保留其余权重，25% 纹理准确率从 83.16% 降到 81.83%。软边实验在矩形边缘的 5 像素内逐渐增加纹理权重。图像级划分与训练种子均沿用上一轮，固定第 58 轮标准读出的地理留出结果见上节；一致性候选的跨地区表现与多种子稳定性仍待评估。

从已有的 `results/manifest.json` 和 `results/distance_42/control.pt` 开始，在项目目录运行以下命令。每轮写入恢复点，中断后使用 `python consensus_trial.py --resume`。

    python consensus_trial.py
    python evaluate_consensus.py

可用 `Classifier(ck['group'])` 加载 `results/consensus_42/standard_validated.pt` 或 `consensus_validated.pt` 中的 `ck['state']`。

[完整指标与错误方向](reports/consensus_42/metrics.csv) · [配对区间](reports/consensus_42/paired.csv) · [训练曲线与测试遮挡曲线](reports/consensus_42/validation_and_texture.png)

## 固定网格 ViT 与配对消融

本次检查使用种子 42，覆盖 4,050 张测试图。普通 C 与鲁棒微调的固定网格 ViT 共用网络结构；前者在干净图和 12.5% 异类纹理遮挡下的准确率为 97.78%、72.94%，后者为 97.73%、92.89%。[中文补充报告](reports/project_audit_42/EuroSAT_项目复核与配对消融.pdf) · [全部准确率与宏 F1](reports/project_audit_42/metrics.csv) · [逐类混淆](reports/project_audit_42/confusion.csv) · [模型与遮挡协议](reports/project_audit_42/protocol.json)。

本仓库的 `reports/project_audit_42` 包含可直接复核的逐图预测、矩形坐标、纹理供体、响应区域和部署计时。复现实验时，按协议中的相对路径将五个检查点置于 `results`，并使用对应划分的 `results/manifest.json`。依次运行 `python audit_project.py`、`python audit_analysis.py` 和 `python audit_attribution.py`。在 Windows 微软雅黑环境安装 ReportLab 后，`python audit_report.py` 可生成 PDF。实测环境为 PyTorch 2.3.0+cu121、torchvision 0.18.0+cu121。

从现有种子 42 的基础模型和下文生成的 Q_full_step.pt 复现鲁棒固定网格，先运行 `python hierarchy_trial.py`，再运行 `python hierarchy_trial.py --distance`，取 `results/distance_42/control.pt`。正式训练的距离偏置对照需先将原清单复制到 `results/distance_full_100/manifest.json`，再运行 `python experiment.py train --groups distance --seeds 42 --epochs 100 --resumable --out results/distance_full_100`。部署时将固定网格权重载入 `Classifier('C').eval()` 后调用 `deployment.inference_copy(model)`。

比较局部纹理、全局布局及其融合对相似地物分类的作用。本仓库提供 A–Q 系列模型及其实验代码。下表和基础报告覆盖 A–I，J–Q 的结构与运行方式见后文。[29 页中文报告（含网络结构、混淆矩阵、典型错例、响应图及遮挡验证）](reports/model-report-zh.pdf)

| 组 | 模型设计 | 参数量 | 测试准确率 |
|---|---|---:|---:|
| A | 基础 ViT，4 层、128 维 | 564,490 | 95.16% |
| B | 三阶段 LSEVGG + 全局平均池化 | 254,246 | 97.80% |
| C | LSEVGG 与原图 patch 逐位置相加 + 4 层 ViT | 817,190 | 97.78% |
| D | C 移除显式位置编码 | 808,998 | 97.53% |
| E | C 将局部卷积网格平均后广播 | 817,190 | 97.51% |
| F | C 的两层 ViT 版本 | 552,230 | 97.51% |
| G | B 的第三阶段缩到 192 通道 | 174,690 | 97.60% |
| H | 192 通道卷积 + 两层 96 维 ViT | 见报告 | 试跑中止 |
| I | 卷积制块 + 三层 96 维 ViT | 246,958 | 95.48% |

训练/验证/测试为 18,900 / 4,050 / 4,050 张，按类别分层、图像级划分。各组按验证宏 F1 选取权重。地理留出结果见上节，机载设备延迟仍待实测。

## 环境与数据

实验环境为 Windows、Python 3.11、PyTorch 2.3.0+cu121 和 RTX 4060 Laptop GPU。训练和分类评估支持 CPU，完整流程的 GPU 延迟对照需要 CUDA。建议在单独的虚拟环境运行：

    python -m pip install torch==2.3.0 torchvision==0.18.0 --index-url https://download.pytorch.org/whl/cu121
    python -m pip install -r requirements.txt

从 [EuroSAT 作者发布页](https://zenodo.org/records/7711810) 下载 EuroSAT_RGB.zip，解压至 data/EuroSAT_RGB/，其下是 AnnualCrop、Forest 等十个类别目录。原压缩包 MD5 为 f46e308c4d50d4bf32fedad2d3d62f3b。代码运行时现场生成权重；仓库随附可审阅的实验结果。

## 运行实验

在仓库根目录运行。完整流程耗时较长，包括 8 次各 100 轮的训练；输出写入 results/。预先整理的报告和指标在 reports/，可直接查看。

    python reproduce.py

仅运行 A/C 对照：

    python experiment.py prepare
    python experiment.py train --groups A C --seeds 42
    python experiment.py analyze --groups A C --seeds 42

如需独立复现 I，在 prepare 后把 results/manifest.json 复制到 results/serial/manifest.json，再运行：

    python experiment.py train --groups I --seeds 42 --out results/serial

相同组、种子和输出目录再次训练会更新该组结果。完整流程使用 results/ 下的 compact、lightweight、serial 子目录保存 F、G、I，各目录使用同一划分。训练默认批量 64、AdamW、学习率 0.0003、预热 5 轮、余弦退火。

## J–Q 训练与评估

J 在 Transformer 前馈层内加入深度卷积；K 和 L 分别使用局部分类头与置信度门控；M 和 N 比较均值与注意力池化；O 和 P 修复可检测的平坦缺块；Q 沿用 C 的结构进行遮挡蒸馏微调。以下命令在仓库根目录运行，后续实验脚本使用 CUDA。先完成上面的基础流程，或用下列命令生成 B、C 权重和四个易混类别的遮挡样本清单。已有对应输出可直接复用。

    python experiment.py prepare
    python experiment.py train --groups A B C --seeds 42
    python experiment.py analyze --groups A B C --seeds 42

J 使用与 C 相同的数据划分。在 PowerShell 中运行以下命令从头训练 J，然后比较单视图、八视图与区域遮挡。历史实验中的 J 在第 58 轮后重建过优化器，连续训练轨迹会有差异。resume_spatial.py 仅用于手头已有该历史中断备份的情形。

    New-Item -ItemType Directory -Force results/spatial_resumed
    Copy-Item results/manifest.json results/spatial_resumed/manifest.json
    python experiment.py train --groups J --seeds 42 --out results/spatial_resumed
    python evaluate_spatial.py --work results/spatial_resumed
    python fusion_trial.py

K、L、M、N 从 C 权重开始，O、P 对 L 的输入进行缺块修复。按以下顺序生成各版本与结果。

    python train_readout.py
    python evaluate_spatial.py --groups K --work results/readout_42
    python calibrate_readout.py
    python evaluate_spatial.py --groups L --work results/calibrated_readout_42
    python evaluate_block.py
    python patch_readout_trial.py
    python repair_trial.py

Q 可以从 C 独立微调。先生成五轮候选，再运行一轮微调与权重插值，最后评估。Q_full_step.pt 是完整一轮的鲁棒版，Q_blend.pt 是验证集选择的插值版；两者均用 Classifier("C") 加载 checkpoint 的 state 字段。O、P 用 repair_trial.Repair("O") 或 Repair("P")，将 L 的权重载入 backbone。分类输入为按 manifest 均值和标准差归一化的 64×64 RGB 图像。

    python finetune_robust.py
    python finetune_robust.py --interpolate
    python evaluate_q.py

## 代码索引

| 文件或目录 | 内容 |
|---|---|
| models.py | 卷积与 ViT 结构、固定网格和层次结构、CLS 与一致性读出 |
| local_features.py | LSEVGG 的三阶段卷积、深度可分离卷积和 SE |
| data.py | 数据校验、固定分层划分、训练集归一化和增强 |
| experiment.py | prepare、train、analyze、all 入口；逐图预测、逐类指标、混淆矩阵 |
| analysis.py | 易混类别筛选、Attention Rollout、输入遮挡和错误案例图 |
| cnn_occlusion.py | 纯卷积 B/G 的 Grad-CAM 遮挡对照 |
| evaluate_compact.py | F/I 压缩实验、随机遮挡和 GPU 单张延迟；--serial 同时比较 F/I |
| summarize_results.py | 根据基础实验的逐组输出生成中文结果摘要 |
| reproduce.py | 顺序执行已完成组的训练及分析 |
| reports/seed42/ | 八组逐轮训练记录、参数、逐类指标、混淆矩阵（原始计数和行归一化） |
| reports/ | 详细 PDF、易混类别和遮挡统计、不同批次的延迟对照 |

区域遮挡使用工业区、住宅区及由 A 验证集选出的植被类别对。每次遮住 8/64 个图像块，随机对照重复 20 次。A/C/F/I 用 Attention Rollout，B/G 用 Grad-CAM。所有模型的随机遮挡沿用相同种子与样本顺序。比较延迟时优先使用同一轮测量的记录。
