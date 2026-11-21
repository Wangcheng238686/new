# WHU-1024 对比算法数据增强对齐：预注册协议（AUGALIGN-WHU-20261118 家族）

> 临时编号：AUGALIGN-WHU-20261118（治理规范：EXP-ID 留待全量发射时发放）
> 立项日期：2026-11-18　立项人：ZCode（machine2）
> 用户指令原文："将这个对比算法对齐我们的数据增强，按照我们的治理规范实施，各算法对齐后独立子代理审核通过，然后再smoke"

## 1. 背景与目的

现行对比表口径为"各方法按其原论文配方增强"（WHU1024_EXPERIMENT_TRACKING.md 总览），增强强度横跨 4 个档位
（轻档 1x 翻转 → 重档 LSJ/mosaic），存在增强强度混杂。本家族将全部对比算法的训练增强统一对齐到
Ours 的 A 系五元组（fast150 实跑版本，git 20505d8 验证链 + 用户与当时负责 agent 确认的实录截图），
以隔离"架构差异"与"增强配方差异"。**唯一变量 = 训练增强；其余协议逐键不变。**

## 2. 治理路由判定

本家族不动 Ours 模型，属**外部基线协议对齐族**（既非模块叠加型亦非基座动力学型）。
路由映射：探针级 → 实现复核门 G1（独立子代理）；筛查级 → smoke 门 G2；全量级 → 预算门 G3（用户批准 + EXP-ID）。
本次指令范围 = G1 + G2；全量发射不在本指令内，逐臂另行申请预算。

## 3. 增强契约（对齐目标，逐字规格）

输入为 WHU-1024 原生方形图（1024×1024）。

| 条款 | 规格 |
|---|---|
| C1 画布 | 画布 = **各方法原 run 的输入分辨率**（多数 1024²；Mask R-CNN/MS R-CNN/HTC 为 800²；RTMDet-Ins-S 为 640²）。理由：分辨率属方法配方，强行统一 1024 会引入第二变量，违反"唯一变量=增强"的单变量纪律。【v1.1 修订，2026-11-18 实施前，先于任何对齐编码生效版】 |
| C2 水平翻转 | p=0.5，独立 |
| C3 垂直翻转 | p=0.5，独立 |
| C4 重采样抖动（**真实语义，v1.2 修正**） | p=0.5 触发；触发后从原生空间的 {896², 960², 1024², 1088², 1152²} 均匀抽一档，keep_ratio 缩放（图像 INTER_LINEAR、掩码 NEAREST、框线性）；随后**无条件** Resize 到方法画布 C×C（1024/800/640）。**坐标净效应=恒等**（缩去又缩回）；真实作用=插值退化（分辨率抖动：降档丢高频、升档柔化、掩码 NEAREST 往返量化边界）。合成样本实证（3000 次）：净尺度比恒 1.0、hflip 0.494/vflip 0.506。Ours 实现代码（whu_instance_dataset.py@20505d8 L327-351：jitter 后按倒数因子回缩）与此逐位一致——**v1.0/v1.1 的"等效尺度因子≠1"表述作废**，wrapper 注释"only object scale varies"与实现不符，以实现为准。 |
| C5 禁用清单 | 光度/HSV/颜色、随机裁剪、mosaic、mixup、copy-paste、erasing、旋转、平移、剪切、透视、BGR、autoaugment/RandAugment |
| C6 顺序 | 抖动 → 回缩画布 → hflip → vflip（翻转与缩放可交换，保持与 Ours 实现同序） |

各方法自有的归一化/Pad/stride 对齐属方法本身，不在对齐范围。

## 4. 覆盖范围（12 入 / 2 出）

| # | 方法 | 框架栈 | 原 config（不动，保持出处） | 对齐 config（新建） |
|---|---|---|---|---|
| 1 | Mask R-CNN | mmdet3 | `mmdetection/configs/whu1024/mask-rcnn_r50_fpn_1x_whu1024.py` | `*_augalign.py` 同目录 |
| 2 | MS R-CNN | mmdet3 | `.../ms-rcnn_r50-caffe_fpn_1x_whu1024.py` | 同上 |
| 3 | HTC (w/o sem) | mmdet3 | `.../htc-without-semantic_r50_fpn_1x_whu1024.py` | 同上 |
| 4 | Mask2Former | mmdet3 | `.../mask2former_r50_whu1024.py` | 同上 |
| 5 | RTMDet-Ins-S | mmdet3 | `.../rtmdet-ins_s_300e_whu1024.py` | 同上 |
| 6 | RS4D-box | mmdet3(RS4D fork) | `RS4D/configs/rs4d/rs4d_bbox-whu-1024.py` | 同目录 `*_augalign.py` |
| 7 | CATNet | mmdet3(插件式, cvt2 site-packages mmdet3.3.0)【v1.4 勘误：初版误标 mmdet2；实为 mmengine 风格 config，纯 config 路线即可，无需自定义模块】 | `CATNet/configs/whu/cat_mask_rcnn_r50_3x_whu1024.py` | 同目录 `*_augalign.py` |
| 8 | RSIISN | mmdet2.23 | `RSIISN/configs/whu1024/rsiisn_cascade_swinT_whu1024.py` | 同上 |
| 9 | CondInst | detectron2 | `AdelaiDet/configs/WHU/condinst_MS_R_50_1x_whu1024.yaml` | `*_augalign.yaml` |
| 10 | SOLOv2 | detectron2 | `AdelaiDet/configs/WHU/solov2_R50_1x_whu1024.yaml` | 同上 |
| 11 | MaskDINO | detectron2 | `MaskDINO/configs/whu/maskdino_R50_whu1024.yaml` | 同上 |
| 12 | YOLO11s-seg | ultralytics | （脚本式，原脚本已删，配方=tracking 实录） | 新建对齐 run 脚本 |

排除：SCNet（三次复现失败史，本环境无法稳定运行）；RSPrompter（无完整基线 run，非对比表成员）。

## 5. 不变项协议（复核重点）

- 数据划分 2943/627/2220、COCO 评测（maxDets=100、IoU 0.50:0.95、无 TTA、test 仅终评）；
- **选模机制与各方法原 run 完全一致**（mmengine save_best=coco/segm_mAP；d2 系原机制；YOLO fitness best.pt）；
- 优化器/调度/训练长度/预训练起点/batch×累积：原 config 逐键不变；
- **原 config 一律不修改**（已发布数字的出处保全），对齐版全部为新增文件。

## 6. 预注册四要素

1. **主指标**：test bbox mAP；**伴随指标**：test segm mAP（双指标齐报，禁单指标报喜）+ val best epoch 轨迹。
2. **选择口径**：与各方法原 run 相同（见 §5），不因对齐而改选模。
3. **显著性方法**：逐方法 paired delta（对齐版 − 原版，双指标）；涉及排序变动结论时要求双指标同向；
   不做 bootstrap 上的选择性报喜；Ours 行数字不变（对照锚）。
4. **判定门**：
   - G1 复核门（每臂）：独立子代理审"增强语义等价 + 其余键集 diff 恰为预期 + 无行为副作用"，VERDICT: PASS 落盘 `docs/reviews/`；
   - G2 smoke 门（每臂）：短训实证——增强实际触发（尺度分布 dump 或增强样本落盘）+ 损失有限 + exit 0；
   - G3 全量门：用户逐臂/逐批复预算批准 → EXP-ID 发号 → 代码 commit + tag → 全臂 harness。

## 7. 实现方案（按框架）

- **mmdet3 ×6（#1-6）**：纯 config，无自定义代码，统一增强块（12 臂同构，jitter 在原生 1024 空间，仅末位画布随方法）：
  `RandomApply(prob=0.5, [RandomChoiceResize(scales=[(896,896)..(1152,1152)], keep_ratio=True)])` →
  `Resize(scale=(C,C), keep_ratio=False)`（C=1024/800/640 按方法） → `RandomFlip(prob=0.5, direction='horizontal')` →
  `RandomFlip(prob=0.5, direction='vertical')`；删除原管线中全部增强项（含各自 Resize/LSJ/mosaic/HSV/crop）。
  C=1024 时与 Ours 实现逐位对应（合成测试已证）。
- **mmdet2 ×2（#7-8）**：各仓新增一个小变换模块（`AugAlignScaleJitter`，内部两段委托 mmdet2 `Resize`
  以继承全部 key 处理），config 引用之；翻转用原生 `RandomFlip(direction=...)`。
- **detectron2 ×3（#9-11）**：`INPUT.AUG`（或各 mapper 等价入口）设
  `RandomApply([ResizeShortestEdge(choice, [896..1152], max=1152)], 0.5)` → `ResizeShortestEdge([1024], 1024)` →
  `RandomFlip(0.5, horizontal)` → `RandomFlip(0.5, vertical)`；方形原生图上 keep_ratio 缩放=精确。
- **ultralytics ×1（#12）**：**v1.3 修订——放弃参数式近似，改为自定义注入实现精确语义**：
  自定义 `AugAlignYOLODataset.build_transforms` 从零拼装（不走 v8_transforms）：
  `AugAlignResampleJitter`（p=0.5，五档 ±12.5% 于 640 工作画布 {560,600,640,680,720}，
  坐标恒等，图像双线性往返退化）→ `LetterBox(640)`（方图恒等）→ `AugAlignFlips`（h/v 独立 0.5）
  → 原版 `Format`；trainer 逐键继承官方 SegmentationTrainer。YOLO 因加载阶段即缩放至
  imgsz=640，抖动在 640 工作空间而非原生 1024 空间——与 mmdet3/d2 系"原生空间抖动后
  缩至画布"的净退化语义等价（均为 ±12.5% 重采样往返，框架结构差异登记）。
  脚本 `scripts/baselines/run_yolo11s_seg_whu1024_augalign.py`；原 run 口径不变
  （100ep/bs16/imgsz640/seed0；原 mosaic/HSV/translate/erasing 等全关）。

## 8. 风险登记

- d2 系各 mapper 是否尊重 `INPUT.AUG` 列表需逐个确认（AdelaiDet/MaskDINO 均有自定义 mapper）；
- ultralytics 两处近似（§7）可能需升级为自定义实现；
- smoke 与共租 GPU 冲突：smoke 用空闲卡（当前 GPU1-3 空），分钟级占用；
- mmdet2 两仓环境隔离（cvt2 vs mm2），变换模块需分别注册；
- 训练长度不变意味着全量成本与原 campaign 同量级——G3 逐批复预算，不打包发射。

## 9. 归档计划

G1 复核记录落盘 `docs/reviews/augalign_whu_<method>_20261118.md`；G2 smoke 日志落
`logs/baselines/augalign_smoke_<method>_*.log`；结论 MD 于全量判读后另立；本预注册先行 commit（先于任何对齐编码）。

## v1.5 勘误补登（2026-11-18，G1 复核建议 S1/S2 采纳）

detectron2 系三臂（CondInst/SOLOv2/MaskDINO）存在两处已证实的框架级偏差，正式登记：

1. **掩码退化缺失**：d2 标注以 polygon 几何变换级联，无 Ours 的掩码 NEAREST 往返量化
   （坐标净恒等已实证，误差上界不超过 Ours 自身的 NEAREST 往返）；
2. **插值核差异**：d2 图像重采样用 PIL BILINEAR，Ours/mmcv 系用 cv2 INTER_LINEAR——
   同为双线性核，边界处理有核级别差异，属框架惯例非语义偏离。

以上两条不构成契约违反（契约 C4 的本质=重采样往返退化+坐标恒等），但论文/复核
引用时应知悉。来源：augalign_whu_condinst_20261118.md §S1/S2。

---

# v2.0 契约修订（2026-11-18，用户决策：关闭对比算法的多尺度增强）

> 用户指令原文："既然我们的多尺度增强实际上没有生效，那我们干脆也关闭这些对比算法的多尺度增强吧"
> 决策依据：v1.2 已证实 Ours 的"多尺度"为坐标恒等+纯插值退化（净尺度比恒 1.0），
> 在坐标意义上等同未启用；保留它只会给对齐实现与复核增加无谓复杂度。

## v2.0 对齐契约（替代 v1.x 的 C4；C1/C2/C3/C5/C6 不变）

| 条款 | v2.0 规格 |
|---|---|
| C2/C3 | hflip p=0.5 独立 + vflip p=0.5 独立（不变） |
| C4' | **多尺度/重采样抖动整项移除**——对齐管线只含 [Resize 到画布] + 双翻转 + 方法自有尾段 |
| C1/C5/C6 | 画布=各方法原 run 分辨率；其余增强全关；顺序不变（画布→hflip→vflip） |

## 残留不对称登记（诚实条款）

Ours 实跑仍含重采样退化抖动（~40% 样本的插值模糊，幅值 ±12.5% 往返）；对齐臂
v2.0 不含此项。该不对称的有界性：仅插值退化、无坐标效应（v1.2 实证），方向上
对 Ours 略有利（多一点点正则）。论文表述口径：所有方法"双向翻转增强"，Ours
额外注明含轻量重采样抖动（或按 v1.2 语义如实描述）。

## v1.x → v2.0 实现差异（逐臂）

- mmdet3 系 6 臂+CATNet：删 RandomApply[RandomChoiceResize] 块，保留 Resize(画布)+双翻转
- RSIISN：第一段 Resize 的十项列表（复制加权）替换为单值 (800,800) keep_ratio=False override=True
- d2 系 3 臂：mapper 增强列表删 RandomApply[ResizeShortestEdge 五档]，保留回缩+双翻转
- YOLO：Compose 删 AugAlignResampleJitter，保留 LetterBox+AugAlignFlips

## 治理流程

v2.0 属审后契约变更：12 臂 config 全部改动 → 按族分 4 个独立复审代理逐臂出
VERDICT（v1.x G1 结论对 C4 部分作废，C1/C2/C3/C5/C6 部分沿用）→ 复审过后
重发 G2 smoke（旧契约 smoke 已终止作废）。

---

# NWPU 扩展附则（v2.1，2026-11-19）

## 范围与协议

同一 v2.0 契约（纯双翻转）扩展到 NWPU VHR-10（520 train / 130 val 兼任 test 终评，
10 类，评测同原 campaign）。12 臂与 WHU 一一对应。

## resize 约定（NWPU 特有决策）

NWPU 图非原生方形。对齐采用**最严格单变量口径——原管线 resize 约定逐字保留，
仅把增强项换成 hflip+vflip 0.5**：

| 臂 | 对齐管线 resize | 依据 |
|---|---|---|
| maskrcnn/msrcnn/htc | Resize(1333,800,keep_ratio) 原样 | 原 run 同款（变长输入，mmdet 批内 pad） |
| catnet | Resize(1024,1024,keep_ratio) 原样 | 原 run 同款 |
| rsiisn | 单值 (1200,800) keep_ratio | 原多尺度五档的主档=test 管线同款（多尺度属 C5 禁项须替换） |
| m2f/rs4d | 固定 (1024,1024) keep_ratio=False | 原 LSJ 名义分辨率 1024（与 WHU 对齐臂同款） |
| rtmdet | 固定 (640,640) keep_ratio=False + Pad | 方法原生 640（与 WHU 对齐臂同款；无 resize 会让 NWPU 大图溢出 Pad） |
| condinst/solov2 | RSE shortest 800 / max 1333 | 原 640-800 choice 主档=上限（无损取向）；mapper 参数化 AUGALIGN_MIN/MAX_SIZE（默认 1024=WHU 回归不变） |
| maskdino | RSE 回缩 1024 | 原 LSJ 名义分辨率（与 WHU 对齐臂同款） |
| yolo11 | LetterBox(640) | 原 run imgsz=640 同款 |

## 实现载体

各仓 `configs/nwpu(or NWPU)/` 下 `*_augalign.*`（+ AdelaiDet mapper 参数化，
默认值保持 WHU 行为逐位不变；YOLO 脚本加 `--dataset nwpu` 开关）。
发射入口沿用 WHU 全量驱动同款（MaskDINO 走 train_nwpu.py --accum 8，
NWPUTrainer 继承 train_net 的 mapper elif 链）。

## 治理流程

同 v2.0：逐族独立复审（含 mapper 参数化的 WHU 回归验证）→ smoke → EXP-ID 发号发射。
残留不对称条款（Ours 含插值退化抖动）同样适用于 NWPU（NWPU Ours=A 系五元组）。

## v2.1.1 备注（2026-11-19，NWPU mmdet3 族审核 S1 采纳）

m2f/rs4d/rtmdet 三臂 NWPU 对齐管线中双翻转位于 Resize 之前（m2f/rs4d 为原 run
LSJ 管线的原位保留；rtmdet 为重排），与 C6 字面顺序（画布→hflip→vflip）相反。
独立交换性实证（augalign_nwpu_* 六臂审核）：非方形图下翻转∘缩放 == 缩放∘翻转
（图像逐位相等、bbox ≤3.8e-05 px、掩码 NEAREST 边界差 ≤1px/≤0.3% 像素），
判定语义等价，予以备注接受（依据预注册自注"翻转与缩放可交换"）。

---

# v2.2 扩展（2026-11-21，用户批准新增基线：YOLO12-seg 与 InternImage-T）

## 范围
同一 v2.0/v2.1 契约（纯双翻转）新增 4 臂：YOLO26s-seg（WHU/NWPU）、
InternImage-T Mask R-CNN（WHU/NWPU）。
【更正 2026-11-21：YOLO12-seg 经官方文档确证无预训练权重（仅检测版有 .pt），
从零训违反基线 COCO 预训练协议 → 弃用，换 ultralytics 2025-09 旗舰 YOLO26-seg
（yolo26s-seg.pt 已下载验证 11.5M 参数；官方报告较 YOLO11 +3.7 mask AP）】。依据：对比表覆盖延至 2025
（YOLO12=arXiv 2502.12524 attention-centric）与 CVPR23 Highlight 强骨干派
（InternImage DCNv3，官方 COCO 实例分割配置 mask mAP 42.5-44.8）。

## resize 约定（沿 NWPU 附则"原样保留"原则）
- YOLO12：LetterBox(640)——与 YOLO11 臂同款（ultralytics imgsz=640 原口径）
- InternImage-T：Mask R-CNN 系原口径 Resize(1333,800,keep_ratio)——与 maskrcnn 臂同款

## 实现载体
- YOLO12：复用 YOLO11 对齐脚本（--model 参数化，管线代码零改动）
- InternImage-T：克隆 OpenGVLab/InternImage 仓，编译 DCNv3 算子（目标环境 mm2 栈），
  WHU/NWPU 各一 augalign config（单类/10类、数据路径、bs×accum 适配 48G 单卡）

## 治理
逐臂独立审核 → smoke → EXP-0078..0081 发号。选模机制沿各官方仓惯例
（YOLO=fitness best.pt；InternImage=mmengine save_best coco/segm_mAP）。

---

# v2.3 扩展（2026-11-21 晚，用户批准新增三备选：FastInst/EOMT/EdgeCrafter）

## 范围
同一 v2.0/v2.1 契约（纯双翻转）新增 6 臂（3 方法 × 2 数据集）。
背景：rs4d/m2f/rtmdet 对齐后大幅下跌引发"表内需要更多不靠重增强撑分的新方法"需求。

## 三方法定性

| 方法 | 年份 | 框架 | 增强血统 | 对齐风险 | 环境 |
|---|---|---|---|---|---|
| FastInst | CVPR23 | detectron2(dt2) | 短边 choice 416-640+温和 crop（CondInst 同族） | 低 | dt2(已有) |
| EOMT | CVPR25H | PyTorch Lightning | LSJ (0.1-2.0) + DINOv2 ViT | 中（强骨干可能缓冲） | eomt(py311+torch2.7) |
| EdgeCrafter | TMLR26 | RT-DETR fork 独立栈 | mosaic-heavy (0.75-1.0) | 高（RTMDet 同族崩盘风险） | edgecrafter(py311+torch2.14) |

## resize 约定
- FastInst: RSE shortest 640/max 853（原 run 主档）→ 对齐=该分辨率+双翻转
- EOMT: 固定 (640,640) 或 (1280,1280)（原 run 配置尺寸）→ 对齐=固定+双翻转
- EdgeCrafter: ecdetseg 默认输入（mosaic 关闭后标准 resize）→ 对齐=固定+双翻转

## 治理
逐臂独立审核→smoke→EXP 发号→**发射门等用户命令**（用户明确要求）。
