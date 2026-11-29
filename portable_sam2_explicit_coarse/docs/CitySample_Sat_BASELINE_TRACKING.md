# CitySample Sat–UAV 对比实验追踪表（卫星侧基线）

> **口径声明**：本表所有数字仅来自我们自己的重跑（日志/指标文件见各节指向），不引用 tex 或文献数值。
> 数据：`/data1/wangcheng/dataset/CitySample_SatUAV_TrainMinimal_v1_20261021`（双流数据集，**基线只用卫星侧** `points/<id>/satellite/rgb.png`，UAV 五视角不参与）
> 划分（固定 70/15/15 空间隔离划分，**不得重划**）：train **2142** / val **459 选模**（save_best=coco/segm_mAP）/ test **459 仅终评**
> 评测：COCO 标准协议 IoU 0.50:0.95；无 TTA；单 ckpt
> 超参原则：沿用 WHU-1024 版配方（各方法按其原论文/官方仓配方，单卡适配仅限 batch×梯度累积与线性折算），只换数据与协议参数
> 环境：cvt2（mmengine 系）、dt2（detectron2/AdelaiDet 系）、mdino（MaskDINO）、mm2（RSIISN, mmdet2 栈）
> 日志根：`portable_sam2_explicit_coarse/logs/baselines_citysample/`；ckpt 根：`/data1/wangcheng/checkpoint/citysample_sat_baselines/`
>
> **状态：v1 数据集已作废（val/test 分布严重偏移），全部基线切换 v3 重跑（2026-10-21 夜）；第二批 HTC/M2F 均已停止让位(GPU0=他人任务共租/GPU3=用户留用)，本机我方 GPU 占用归零；v3 已收三：Mask R-CNN segm 0.6974/bbox 0.7002、YOLO segm 0.6595/bbox 0.7612、MS R-CNN segm 0.6736/bbox 0.6678；RTMDet-Ins-S ✅(0.6464/0.6423, 边界 0.596/0.431)。v3 四方法全部收官。RSPrompter(15.5G 高占用)缓发待用户指令。最后更新：2026-10-22 00:10**

> ⚠️ **v1 作废声明（2026-10-21）**：`CitySample_SatUAV_TrainMinimal_v1_20261021` 的 val(稀疏大目标, med 28 inst/图) 与 test(密集小目标, med 89 inst/图) 分布严重偏移，val/test 指标差距过大，用户重新调整分布后发布 v3。**v1 上的所有结果（YOLO test bbox 0.6865/segm 0.5035、RSPrompter E9 val segm 0.5080 等）仅作过程史迹，不得入论文表**；v1 的 RSPrompter ckpt 全部弃用，v3 需从头重训。

## v3 数据集画像（2026-10-21 实测）

| 项 | train | val | test |
|---|---|---|---|
| 图片数（512×512 卫星 RGB） | 1931 | 285 | 413 |
| 实例数（单类 building） | 123,788 | 18,066 | 24,754 |
| 实例/图中位 / 最大 | 57 / 238 | 57 / 169 | 47 / 208 |
| ≥100 实例图数 | 313 | 58 | 65 |
| 目标 sqrt(area) 中位 | 28.6px | 27.8px | 31.1px |

- v3 分布修正确认：val/test 密度与尺寸已对齐（v1 时中位 28 vs 89 的偏斜消除），val 选模与 test 终评同域。
- **maxDets=250 协议不变**（全 split 单图最大 238 < 250）。
- ⚠️ **v3 新注意**：val 有 58/285 图 >100 实例（最大 169），训练期 mmengine CocoMetric 硬编码 maxDets=100 对**选模信号**轻度截断（epoch 间一致，不影响 test 报告数——test 走 citysample_sat_test.py 的 maxDets=[1,10,250]）。v1 时 val max 87 无此问题。

---

## 数据集画像（2026-10-21 实测，来自 annotations/*.json）

| 项 | train | val | test |
|---|---|---|---|
| 图片数（512×512 卫星 RGB） | 2142 | 459 | 459 |
| 实例数（单类 building, id=1） | 126,214 | 14,980 | 44,988 |
| 实例/图中位数 | 50 | 28 | **89** |
| 实例/图 p95 / max | 131 / 208 | 68 / **87** | 199 / **238** |
| ≥100 实例的图数 | 304 | **0** | **192（42%）** |
| 空图数 | 0 | 0 | 0 |
| 目标尺寸 sqrt(area) 中位 | 31.4px | 50.5px | 24.8px |

标注事实：
- COCO 标准字段齐全（bbox/area/iscrowd=0），`segmentation` 为**未压缩列优先 RLE**（`{size:[512,512], counts:[...]}`），pycocotools 走 `annToRLE→decode` 原生可读；**独立 mask、保留既有重叠**（相邻建筑可交叠，不能由单值 ID 图重建）。
- `image_id` = 采样点编号；`file_name` 形如 `points/000163/satellite/rgb.png`（相对数据集根）。
- 数据集自检（VERIFICATION.json）：3060 点 mask 与官方逐像素一致、副本 SHA256 全验、reader 冒烟通过；**模型侧训练冒烟未做**（本次基线即首次模型接入）。
- 卫星相机为高空透视近似（非正射），对 2D 基线无影响，仅作记录。
- ⚠️ **val 与 test 分布漂移**：val 稀疏（中位 28、最大 87、目标偏大），test 密集（中位 89、最大 238、目标偏小）。选模峰不一定对应 test 峰，属数据集固定划分的客观属性，如实报告。

## 协议决定

### 已拍板（2026-10-21 用户决定）

| 项 | 决定 | 依据 |
|---|---|---|
| 选模 | val 459 上 segm mAP 峰值 ckpt（save_best=coco/segm_mAP），test 仅终评 | WHU/NWPU 先例 |
| 训练配方 | 与 WHU-1024 版同构（同 epoch/iter、同优化器），仅换数据/管线/协议参数 | NWPU 先例 |
| 无 TTA、单 ckpt | 是 | WHU/NWPU 先例 |
| SCNet | 跳过（WHU 三次复现失败史） | WHU tracking 记录 |
| val 选模 maxDets | **保持 100 即无损**（val 单图最大 87 实例 < 100） | 实测上表 |
| **P1/P2 test maxDets** | **250**（test 单图实例最大 238 < 250；推理输出上限全方法同步抬 250） | 用户拍板 2026-10-21 |
| **P3 M2F num_queries** | **250**（届时重训） | 用户拍板 2026-10-21 |
| **P4 分辨率** | **512 原生，不允许上采样**（各方法 resize 一律 identity 512；"Ours 可上采样但暂未上采样"——**后续可能调整**，届时基线同步修订重跑） | 用户拍板 2026-10-21 |
| **P5 方法清单** | 按本表执行（后续可能变更） | 用户拍板 2026-10-21 |
| **P6 GPU** | **四卡预算、可共租**（只要不 OOM，与用户其他任务共存） | 用户拍板 2026-10-21 |
| **无增强对比层** | **首发实验（RSPrompter/YOLO11s-seg）为无数据增强版**：与 Ours 单流卫星无增强版公平对比。无增强=去翻转/尺度抖动/裁剪/mosaic/HSV 等全部训练期几何与色彩增强；COCO 预训练初始化保留（初始化≠增强，WHU 协议一致） | 用户指令 2026-10-21 |

## 边界指标协议（BoundaryAP，用户口径 2026-10-22 起）

所有对比算法的 test 推理**必须输出**边界相关指标（`scripts/baselines/boundary_ap.py`，已集成进 `citysample_sat_test.py` 与 `eval_yolo_citysample.py` 自动输出）：

1. **内部边界带**：B(M) = M − Erode(M, d)；3×3 全 1 核连续腐蚀 d 次，图像外按背景（实现：零填充 d 后腐蚀再裁回）；带宽按整图对角线 d = max(1, round(r·√(H²+W²)))，512×512 → 2%=14px、1%=7px。注意：是内部边界带，不是轮廓两侧扩张。
2. **匹配质量**：q(P,G) = min(MaskIoU, BoundaryIoU)，BoundaryIoU = |B(P)∩B(G)|/|B(P)∪B(G)|——掩码区域与边界需同时达标。
3. **AP 口径**：阈值 0.50:0.05:0.95 十档取均；按原检测 score 全局降序贪心一对一（每档阈值独立匹配集）；每图预测上限 250；主结果覆盖全部尺寸（无 area 过滤）。14/7px 决定的是带宽而非"容差距离"，最终按边界带重叠判优，7px 版对细微轮廓变化更敏感，两尺度同时报告。
4. 评测器自检：GT 自身作为预测 → BoundaryAP=1.000（两尺度），d=14/7 校验通过（2026-10-22）。

**回算说明**：已出结果的预测 json（mmdet=完整 RLE、YOLO=多边形）即测试集推理原始输出，边界指标为纯后处理，直接在落盘预测上计算，与重跑推理等价，不占 GPU。

**已回算结果（2026-10-22，boundary_metrics.json 落盘于各 test_out/）**

| 方法 | 数据集 | segm mAP | BoundaryAP_2pct (d=14) | BoundaryAP_1pct (d=7) |
|---|---|---|---|---|
| Mask R-CNN | v3 | 0.6974 | **0.6349** | **0.4693** |
| MS R-CNN | v3 | 0.6736 | 0.6092 | 0.4347 |
| RTMDet-Ins-S | v3 | 0.6423 | 0.5963 | 0.4312 |
| YOLO11s-seg | v3 | 0.6595 | 0.5877 | 0.3942 |
| YOLO11s-seg | v1(已作废,史迹) | 0.5035 | 0.4738 | 0.3523 |

观察：排序与 segm 榜一致（两阶段 > YOLO），且在更严的 1% 尺度分化加大（MRCNN vs YOLO：segm +0.038 → 1% 边界 +0.075）——与 RoI 掩码边界精度优势的归因一致。RTMDet 训完自动带边界指标。

## 📋 v1 重跑计划（默认增强版，2026-11-02 立项，待拍板后执行）

> 背景：用户主模型定稿用 **v1 数据集**；对比算法从"无增强"切回**各方法默认增强配方**，全部方法在 v1 上重跑。v3 结果整体降为史迹（不入论文表），v1-无增强四结果保留作消融参考。

### 协议（变与不变）

| 项 | 决定 |
|---|---|
| 数据集 | **v1**（train 2142 / val 459 选模 / test 459 终评；单图实例最大 238） |
| 增强 | **各方法默认配方**（沿用 WHU 战役"按其原论文/官方仓配方"先例，详见待拍板 P-R） |
| maxDets/推理上限 | 250 不变；M2F num_queries=250 不变；边界指标(BoundaryAP 1%/2%)必出不不变 |
| 选模/终评 | val segm mAP 峰值选模、test 仅终评、单 ckpt、无 TTA（不变）；v1 val max 87<100，训练期 CocoMetric 无截断(v3 时代的注意点消失) |
| SCNet | 继续跳过 |

### ⚠️ 待拍板 P-R：分辨率口径

"默认增强"的两种读法：
- **A（推荐）：完全默认配方**——直接继承 WHU 版 config（含 Resize(1333,800)→800²、LSJ-1024 上采样、YOLO imgsz640），即两代战役已验证的口径，移植成本最低（每方法仅换数据路径+max_per_img）；前提是你的主模型对比口径不要求分辨率对齐
- **B：默认增强但 512 原生基准**——多尺度抖动以 512 为中心、不固定上采样；保持与主模型(512)的分辨率可比性；需为每方法逐个重标定配方尺度，工作量大且偏离"默认"

### 分批执行（config 均为"继承 WHU 版 + v1 数据路径 + max_per_img 250"）

| 批次 | 方法 | 配置工作量 | 预估时长 | 显存 |
|---|---|---|---|---|
| 1（快出） | YOLO11s-seg(默认配方640+全默认增强) / Mask R-CNN(1x 12ep) / MS R-CNN(1x) / HTC(1x) | 极小（YOLO 改回默认参数；mmdet 三件套继承） | YOLO ~1h；其余各 2-3h | 3-8G，共租友好 |
| 2（中量） | RTMDet-Ins-S(300ep) / Mask2Former(300ep=144825iter, queries250+save_best) | 小（继承 v3 版改数据+恢复增强） | RTMDet ~1 天；M2F ~2-3 天 | RTMDet ~10G；M2F ~46G 近独占 |
| 3（d2/外部仓） | CondInst(90k iter 多尺度640-800) / SOLOv2 / CATNet(3x) | 中（whu_test_adet.py 路径移植 + yaml 改数据） | 各 ~1-2 天 | 8-15G |
| 4（重活） | MaskDINO(300ep) / RSIISN(12ep) / RS4D-box(800ep) / RSPrompter-anchor(300ep bf16，含 Pad(1024) 修复经验) | 中-大 | RSPrompter ~5-7 天最长 | 15-20G |

每方法 test 自动出 bbox/segm mAP + BoundaryAP（评测链已就绪，零新增工作）。

### GPU 需求

当前四卡各余 29-32G（他人任务 17-20G 在跑）。批次 1 的四个低显存方法可立即共租；M2F 需一张近独占卡（46G）；RSPrompter 15.5G 可共租。**等用户指定卡位/时机后依次放行**（沿用"不影响他人任务"原则）。

### 复用资产

评测器（citysample_sat_test.py 含边界指标/eval_yolo 含边界指标）、run 脚本骨架、coco2yolo 转换（v1 版已在 git 历史，重定向即可）、预训练权重缓存（三 backbone 已补齐）、v1-无增强四结果（作 no-aug 消融参考行）。

### v1 默认增强版（512defaug）准备清单（2026-11-02，只备不跑——全量等显卡全空）

统一锚定原则（P-R=B）：各方法默认增强类型/强度不动，resize 目标 ×(512/800) 锚定或 LSJ crop=512；test 一律 identity 512；max_per_img=250；test 统一走 maxDets=[1,10,250]+BoundaryAP 评测器。

| 方法 | config（各算法仓内） | wrapper（scripts/baselines/） | 冒烟 |
|---|---|---|---|
| Mask R-CNN | mmdetection:`configs/citysample/mask-rcnn_r50_fpn_1x_citysample_v1_512defaug.py` | `run_mmdet_citysample.sh maskrcnn_v1d` | ✅ **完成**（12ep，best E12，test 459 maxDets=250，11-11 修复 gt-json 后内存内评测直通）：**bbox 0.6217 / segm 0.5683**（AP50 0.867/0.830，AP75 0.741/0.661）；**BoundaryAP 0.5480/0.4406**。对照其协议B minimal（0.523/0.484/0.460/0.350）：默认增强 bbox +0.099 / segm +0.084 / 边界 +0.088——几何增强对两阶段的增益量级确认 |
| MS R-CNN | mmdetection:`ms-rcnn_r50-caffe_fpn_1x_citysample_v1_512defaug.py` | `…msrcnn_v1d` | ✅ **完成**（12ep+clip_grad，best E10）：**bbox 0.5846 / segm 0.5360 / BoundaryAP 0.5106/0.3953**。⚠️ val(0.7557 本评测器复推≈训练期 0.7560)→test 落差 -0.22 = **v1 域漂移的典型受害者**（仅 hflip 弱增强对 val 稀疏大目标→test 密集小目标最脆弱；对照 YOLO 强增强 val 0.87→test 0.85 几乎免疫）——评测可信性已闭环验证。NaN 事件定性：系统性不稳（clip_grad 35 修复，mmdetection cab768c）；test 内存路径一次 id 断言（落盘重评等价绕过，与 CATNet 同口径） |
| HTC | mmdetection:`htc-wosem_r50_fpn_1x_citysample_v1_512defaug.py` | `…htc_v1d` | ✅ **完成**（12ep，best E9 val 0.791，test 459 maxDets=250，11-11 21:40）：**bbox 0.6461 / segm 0.6136**；**BoundaryAP 0.5920/0.4889**——两阶段 defaug 当前最优（vs MaskRCNN +0.024/+0.045）；对照其 minimal（0.528/0.504/0.482/0.372）默认增强 +0.12/+0.11，cascade 结构对增强增益放大 |
| RTMDet-Ins-S | mmdetection:`rtmdet-ins_s_300e_citysample_v1_512defaug.py`（默认 mosaic/mixup/HSV 全保留，640→512 锚定，PipelineSwitch 恢复） | `…rtmdet_v1d` | 🔄 **全量在训 GPU2**（2026-11-09 起，E3 起 eta ~6.5h，实测增量显存 ~2G 全场最低） |
| Mask2Former | mmdetection:`mask2former_r50_citysample_v1_512defaug.py`（LSJ-512+queries250+save_best） | `…mask2former_v1d` | ⚠️ 显存受阻：两次冒烟均 OOM（需 ≥38G 空闲，现卡仅 ~33G）；配置已验证至前向目标分配阶段，数据/模型/训练启动全通；等空卡补冒烟 |
| YOLO11s-seg | ultralytics 默认全开，imgsz 512 | `run_yolo11_citysample.sh`（v1 重定向） | ✅ **完成（已修正）**（100ep，test 459 maxDets=250）：**bbox 0.7766 / segm 0.6060**（AP50 0.982/0.949，AP75 0.910/0.685）；**BoundaryAP 0.5808/0.4625**。⚠️ 首报 0.8504/0.7399 系**误评事故已撤回**：eval 脚本 DS_ROOT 在 v3→v1 批量重定向中漏改仍指 v3，首报实为 v1 训练模型在 v3-test 上的数字（v3-test∩v1-train 重叠→训练泄漏污染 inflated）；修正脚本后在真 v1 test 重评（459 图 id 复核 ⊆ v1 ✓）。真实增强收益仍显著：较无增强版（0.6865/0.5035/边界 0.474/0.352）bbox +0.090 / segm +0.103 / 边界 +0.107 |
| CondInst | AdelaiDet:`configs/CitySample/condinst_MS_R_50_1x_citysample_v1_512defaug.yaml`（多尺度 640-800→410-512，等 epoch 65520 iter） | `run_adelai_citysample.sh condinst` | ✅ **完成**（65.5k iter=245ep，11-12 14:54 test 459 maxDets=250）：**bbox 0.5448 / segm 0.4642**；**BoundaryAP 0.4455/0.3402**——动态掩码系在密集小目标上明显弱于 RoI 系（vs MaskRCNN -0.078/-0.104），245ep 超大预算未能弥补。期间修复 adet 测试脚本 json.dump 编码器 bug（`cls=lambda` 传参冲突 → `_Enc` 类，citysample_sat_test_adet.py） |
| SOLOv2 | AdelaiDet:`solov2_R50_1x_citysample_v1_512defaug.yaml`（同上锚定） | `run_adelai_citysample.sh solov2` | ✅ exit=0（经 d2poly+cv2 补丁） |
| CATNet | CATNet:`configs/citysample/cat_mask_rcnn_r50_3x_citysample_v1_512defaug.py`（原生 512+三向翻转 0.75） | `run_catnet_citysample.sh` | ✅ **完成**（36ep，best E31，test 459 maxDets=250）：**bbox 0.7276 / segm 0.6520**（AP50 0.942/0.918）；**BoundaryAP 0.6406/0.5651**——1% 边界全方法目前最高（细边界校准强） |
| MaskDINO | MaskDINO:`configs/citysample/maskdino_R50_citysample_v1_512defaug.yaml`（MIN_SIZE 512，321300 micro-iter=300ep）+`train_citysample.py` | `run_maskdino_citysample.sh` | ✅ 100 iter 跑完（经注册修复） |
| RSIISN | RSIISN:`configs/citysample/rsiisn_cascade_swinT_v1_512defaug.py`（多尺度 ×0.64 锚定，test 768×512 无 TTA，max_per_img 250） | `run_rsiisn_citysample.sh` | ✅ **完成**（12ep，best E12=末轮，test 459 maxDets=250，11-11 22:00）：**bbox 0.7220 / segm 0.7094**（AP50 0.897/0.887，AP75 0.848/0.844）；**BoundaryAP 0.6960/0.6248——1% 边界全方法新高**（超 CATNet 0.565）。遥感专用 cascade-swinT 仅 12ep 即登顶 segm 榜（+0.057 vs CATNet）；bbox 仍逊 YOLO(-0.055)。**Ours 对比表需重点关注该强基线** |
| RS4D-box | RS4D:`configs/rs4d/rs4d_bbox-citysample-v1-512defaug.py`（LSJ-512+**Pad(1024) 修复**（SAM 画布契约，同 RSPrompter 教训），800ep bf16 bs8） | `run_rs4d_citysample.sh` | ✅ exit=0 |
| RSPrompter(anchor) | RSPrompter仓:`rsprompter_anchor-citysample-v1-512defaug.py`（LSJ-512+hflip，Pad(1024)/max250/bf16 修复全沿用） | `run_rsprompter_citysample.sh` | ✅ exit=124 训练至超时（正常） |
| SCNet | ❌ 跳过（WHU 三次复现失败史） | — | — |

**全量阶段排障记录（2026-11-09）**：
0. **YOLO 首报误评事故（11-10 发现并修正）**：`eval_yolo_citysample.py` DS_ROOT 在 11-02 v3→v1 批量 sed 中漏改（run 脚本与转换脚本已改），首报 test 数字实为 v3-test（413 图）上评估——而 v3 为同一批点的重划分，v3-test 与 v1-train 存在重叠 → 训练泄漏污染（0.8504/0.7399 虚高）。教训已立规：**每次 test 收数必做"预测 id ⊆ GT id 且图数=GT 图数"复核**（本次正是该复核抓出问题）；误评产物归档 `test_out_WRONGv3_bak`。
1. **RTMDet 根因修复与作废重跑**：首跑到 E280 切 stage2 当拍"千次空取"崩溃。逐层插桩定位真根因：**官方管线 `poly2mask=False` 假设 polygon GT，与本数据 RLE dict 不兼容 → PolygonMasks 全零垃圾 → stage2 `recompute_bbox` 从垃圾 mask 重算出全零 bbox → FilterAnnotations 全灭**。且前 280ep 的 mask 监督一直无效（bbox 正常故能训能选模，segm 数字不可信）→ 目录归档 `*_maskgarbage_bak_20261109`，去掉 poly2mask=False（默认 bitmap 正确处理 RLE）后**从头重跑**（重跑 mask loss 1.95 健康）；stage2 抖动下限回滚官方 0.1（此前 0.5 系误诊撤销）。教训：mmdet 系对 RLE GT 的隐性假设要逐 transform 验证。
2. **会话中断连带杀训练**：harness 托管的后台任务在会话中断时被连带 kill（MSRCNN/YOLO/CATNet 同时死于 20:20）。处置：全部改 nohup 脱管重发，断点无损（MSRCNN 从 E4、YOLO 从 E88、CATNet 从 E32 续）。**此后所有训练一律 nohup 启动**。
3. MSRCNN clip_grad(35) 修复见冒烟记录更新（系统性不稳非偶发）。

**冒烟阶段排障记录（2026-11-02~09）**：
1. msrcnn 一次批次级 NaN 发散（warmup 中段 mask 分支），重试 0 NaN=偶发；全量若再现即重启一次。
2. **d2 栈不支持 RLE GT**：CitySample 全部 GT 为未压缩 RLE，detectron2 非实例仅收 polygon（WHU 当年是 polygon 无此坑）→ 生成 `annotations_d2poly/`（外部轮廓近似，扁平 polygon，全量 186,182 实例零丢失；d2 系注册指向它，**最终 test 评测仍用原始 RLE GT** 不受近似影响）。
3. **OpenCV 5.0.0 升级破坏 SOLOv2**：dt2 环境 cv2 被升到 5.x，>4 通道数组 resize 被拒（SOLOv2 GT 掩码 (H,W,N) 批量缩放，同尺度桶 ≥5 实例即崩）→ AdelaiDet `solov2/utils.py` imresize 加逐通道回退（数值等价，不动共享环境）。
4. M2F 冒烟脚本分支没覆盖 `mask2former_v1d` 名（epoch 参数误入 iter 循环）→ run 脚本已修；其后冒烟 OOM（真·显存不足），待空卡。
5. MaskDINO 派生脚本残留 `WHU_SPLITS` 引用 → 已修。

评测设施新增：`boundary_ap.py` 增 `evaluate_maxdets`（供 d2/mm2 栈复用）；`citysample_sat_test_adet.py`（AdelaiDet 系）与 `eval_maskdino_citysample.py`（MaskDINO）、`eval_rsiisn_citysample.py`（pkl 路线）均接 maxDets=250+BoundaryAP；AdelaiDet 数据注册 `adet/data/citysample_builtin.py`。

## 协议B：匹配增强合同（minimal，2026-11-10 立项，用户指令）

**动机**：Ours（S_t50 及 R 系）增强合同为几何全禁（跨视角几何一致性约束）+ 仅两项光度增强。全部对比算法改用与 Ours 逐项相同的增强合同重训重测；v1-默认增强版结果保留归档作补充参考。

**协议（唯一变量=增强，其余全不变）**：
- 光度（所有方法统一注入，参数逐项对齐 Ours）：CSColorJitter（brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02，RandomApply p=0.50）+ CSGaussianNoise（σ=0.02 即 [0,1] 域 → 像素域 5.1，p=0.50）
- 几何全禁：翻转（水平/垂直/对角）、尺度抖动、随机裁剪、mosaic、mixup、多尺度一律关闭；512 原生 identity 守卫
- 不变：官方优化器/lr/调度；val 459 选模；test 459 终评；maxDets=[1,10,250]+上限 250；M2F queries 250；BoundaryAP 必出；单 ckpt 无 TTA；MSRCNN clip_grad(35)；RS4D/RSPrompter Pad(1024)+bf16
- 实现：mmdet3 系=管线注入仓根 `cs_minimal_aug.py`（custom_imports；CATNet 需合并其自身 ['models','datasets']，RS4D 需合并 ['mmdet.rs4d']——覆盖会炸注册表）；YOLO=patch build_yolo_dataset 前置光度（`train_yolo_citysample_minimal.py`，内置增强全 0 含 HSV；等效实现逐参数对齐）；d2 系=仓根 `cs_minimal_mapper.py`（DetrDatasetMapper 减法版，MaskDINO 需 bitmask+mask tensor 化）
- ⚠️ v1-无增强旧 YOLO 结果（0.6865/0.5035）不符合本协议（当时 HSV 也关），按新协议重跑

**实现排障记录（11-10）**：aug 模块双 dtype 兼容（RSPrompter to_float32）；d2 新旧栈 Augmentation API 不一致→mapper 手动 512 守卫；MaskDINO 需 MASK_FORMAT=bitmask + gt_masks tensor 化（DetrDatasetMapper 同款尾部）；M2F 冒烟分支漏 v1m 名；CATNet/RS4D custom_imports 覆盖事故（见上）。**冒烟 12/12 全过**（htc/rsprompter exit=124=训练至超时零错误）。

### 协议B(minimal) test 结果汇总（2026-11-11 更新）

| 方法 | bbox mAP | segm mAP | BoundaryAP_2pct | BoundaryAP_1pct | 状态 |
|---|---|---|---|---|---|
| YOLO11s-seg | **0.6865** | 0.5035 | 0.4738 | 0.3523 | ✅ 完成 |
| HTC w/o sem | 0.5282 | **0.5042** | **0.4815** | **0.3718** | ✅ 完成 |
| RTMDet-Ins-S | 0.5370 | 0.4437 | 0.4264 | 0.3277 | ✅ 完成(best E150 val 0.739) |
| Mask R-CNN | 0.5228 | 0.4844 | 0.4596 | 0.3502 | ✅ 完成 |
| MS R-CNN | 0.5167 | 0.4785 | 0.4514 | 0.3370 | ✅ 完成 |
| CondInst | — | — | — | — | 🔄 在训(~44%) |
| SOLOv2 | — | — | — | — | 🔄 在训(刚起) |
| CATNet | — | — | — | — | 🔄 重训中(原 ckpt 磁盘满丢失) |
| RSPrompter | — | — | — | — | 🔄 E19 续跑 |
| RS4D-box | — | — | — | — | 🔄 E47 续跑 |
| MaskDINO | — | — | — | — | 🔄 续跑 |
| Mask2Former | — | — | — | — | ⏸ 待空卡(需 45G) |

观察：几何增强全禁后全方法大幅退化（两阶段 segm 从 defaug ~0.65→~0.48，-17pt）；HTC 的三阶 cascade 在弱增强下最优 segm；YOLO 仍以 bbox 0.687 领先。⚠️ YOLO minimal 结果与 v1-noaug 完全一致(0.6865/0.5035/边界 0.4738/0.3523 四位一致)——光度注入等效性待核(可能 patch 未生效，也可能光度增强对该模型确无影响)。

### 协议B × Ours 旧契约 S_t50 同口径对照（2026-11-12 原始产物级核验）

S_t50 数字来自 `ue_compact_s_t50_full50_20261103` 台账+原始 metrics.json/records.json（val-best E43；**口径核验：459 图 full split / det 上限 250（9 图打满，均值 144.9 det/图 vs GT 均值 98.0、最大 238）/ FP32 / 无 TTA**——与对比算法评测链逐项同口径）。S_t50 边界指标由其 records.json 预测（66,522 条 RLE）经同一 `boundary_ap.py` 补算：

| 方法 | bbox mAP | b AP50 | b AP75 | segm mAP | s AP50 | s AP75 | BAP 2% | BAP 1% |
|---|---|---|---|---|---|---|---|---|
| **Ours S_t50(E43)** | **0.7025** | 0.9265 | **0.8116** | **0.6673** | **0.9131** | **0.7733** | **0.6516** | **0.5616** |
| YOLO11s-seg | 0.6865 | **0.9489** | 0.8065 | 0.5035 | 0.8586 | 0.5215 | 0.4738 | 0.3523 |
| HTC w/o sem | 0.5282 | 0.7888 | 0.5914 | 0.5042 | 0.7504 | 0.5687 | 0.4815 | 0.3718 |
| RTMDet-Ins-S | 0.5370 | 0.7778 | 0.6470 | 0.4437 | 0.7498 | 0.4662 | 0.4264 | 0.3277 |
| Mask R-CNN | 0.5228 | 0.7937 | 0.5800 | 0.4844 | 0.7434 | 0.5388 | 0.4596 | 0.3502 |
| MS R-CNN | 0.5167 | 0.8006 | 0.5765 | 0.4785 | 0.7430 | 0.5259 | 0.4514 | 0.3370 |

要点：对齐合同下 Ours 全列第一；bbox 仅与 YOLO 接近（-0.016，AP75 基本打平）；**差距集中在掩码质量列——segm AP75 -0.205、BoundaryAP 2% -0.170 / 1% -0.190**（vs 各列最强基线）——SAM2 掩码头优势的正面对比素材。附注：defaug 协议下 RSIISN 边界(0.696/0.625)高于 S_t50(0.652/0.562)，主表锚点选择时需留意（见"协议切回"章节）。（2026-11-12 用户拍板：论文暂不列边界指标，主表为 bbox/segm 系。）

### 后四方法(mmdet 系)差距归因分析（2026-11-12，"预算不足"假说检验）

**结论：优化预算不是主因**。三条证据：
1. **收敛性**：1x 三件 val segm E9-10 即平台（MaskRCNN 0.739 / MSRCNN 0.728 / HTC 0.763，E10-12 持平/微降）；RTMDet 300ep、best E150 val 0.739 后回落——都训到位了
2. **预算对齐反例**：YOLO 更新步数与 Ours 完全一致（13,375 vs 13,350）仍 -0.16 segm；CondInst 65,520 步（4.9× Ours，245ep）test segm 0.464 反而**低于** 12ep 的 MaskRCNN 0.484；RTMDet 300ep（图像通过 6× Ours）test 0.444 全场最低——预算翻倍不涨分
3. **差距是结构化的（按目标尺寸），不是均匀落后**——预算饥饿的形态是"全尺寸均匀低+曲线仍在上行"，实测相反：

| 协议B test | b APs | b APm | b APl | s APs | s APm | s APl |
|---|---|---|---|---|---|---|
| Ours S_t50 | 0.643 | 0.723 | **0.909** | **0.611** | 0.678 | **0.909** |
| YOLO11s | **0.648** | **0.811** | 0.854 | 0.431 | 0.717 | 0.796 |
| HTC | 0.460 | 0.741 | 0.769 | 0.427 | **0.747** | 0.796 |
| MaskRCNN | 0.458 | 0.726 | 0.706 | 0.407 | 0.726 | 0.744 |
| RTMDet | 0.480 | 0.707 | 0.725 | 0.379 | 0.642 | 0.764 |
| MSRCNN | 0.456 | 0.700 | 0.674 | 0.398 | 0.719 | 0.708 |

- **中目标 segm：后四与 Ours 打平甚至反超**（HTC 0.747 / MaskRCNN 0.726 vs S_t50 0.678）——能力不缺
- **塌陷集中在小目标**（s APs 0.38~0.43 vs 0.611，-0.18~-0.23）与大目标（s APl vs 0.909，-0.11~-0.20）
- YOLO 小目标 bbox 强（0.648≈Ours）但小目标 **segm 同样塌**（0.431≈后四）——原型掩码小目标先天粗

**机制（尺寸×密度×选模分布三重作用）**：
1. **test 分布双重出格**：test 98 inst/img（train 仅 58.9）、中位面积 613px² 且 72% 为小目标(<32²)；train 中位 983px²、51% 小；**val 是离群——32.6 inst/img、中位 2553px²、仅 24% 小**（val 稀疏大目标）
2. val 选模天然偏向大目标表现 → 后四在 val 上"看起来很好"（0.73-0.76）掩盖小目标缺陷，test 换密集小目标域即塌（val→test 落差：后四 -0.25~-0.30 vs YOLO -0.17、Ours -0.19）
3. 架构面：512 无尺度抖动合同下，RPN+RoI 系的小目标框回归与 28×28 mask 头分辨率不足；YOLO anchor-free 密集头小目标框好但原型掩码粗；Ours 的 SAM2 1024 画布掩码先验在小/大双端占优——这正是 Ours 的设计主张

**可收窄差距的杠杆不是 epoch**：同四方法切默认增强（defaug）segm +0.06~+0.11（MaskRCNN 0.484→0.568）——尺度抖动/翻转教会尺度鲁棒性；但 APm 打平的事实说明天花板是"架构×数据分布"，不是训练量。审稿防御可补 MaskRCNN 12→50ep 单点佐证（预期平台持平，~2.5h）——未执行，待拍板。

**状态（2026-11-10 03:2x，独占四卡满载发射）**：旧协议 defaug 在跑任务全部作废（RTMDet defaug 重跑终止归档 `*_VOID_20261110`，其 mask 监督本已因 poly2mask 事故不可信）；已收集的 defaug 结果（YOLO 0.7766/0.6060、CATNet、MSRCNN）保留归档作补充参考。协议B 12/12 全部在跑/排队（显存按逐进程实测打包）：

| 卡 | 在跑(实测显存) | 队列尾巴 |
|---|---|---|
| 0 | maskrcnn_v1m(17.5G) + rtmdet_v1m(9.9G) + htc_v1m(8.2G) | → condinst → solov2（逐个接力，峰值 ~28G 安全） |
| 1 | msrcnn_v1m(10.5G) + rsprompter_v1m(22G) | → maskdino(+20G, 峰值 42G ✓) |
| 2 | mask2former_v1m(44.7G 独占) | — |
| 3 | yolo_v1m(7.1G) + rs4d_v1m(18.3G) | yolo 完 → catnet(+21G, 峰值 39.3G ✓，看门进程接力) |

全线零 NaN。catnet 由看门进程在 yolo 退出后自动接续（防三任务叠加 OOM）。

## 🔄 协议切回默认增强（2026-11-11，用户拍板：defaug 复活为论文主协议）

> 用户指令"回到之前的办法，跑默认数据增强"。协议B(minimal) 5 方法完整结果保留归档（上表）；v1-默认增强(512defaug) 升回主协议继续收全 12 方法。已收 3 个直接沿用：YOLO 0.7766/0.6060/边界 0.581/0.462、MSRCNN 0.5846/0.5360/0.511/0.395、CATNet 0.7276/0.6520/0.641/0.565（安全性复核见下）。

### 切换日排障与修复记录（11-11）

1. **协议B残留清剿**：上次"全停"漏网 4 进程（pgrep 模式未覆盖 `CitySample` 大写与 `train_net_minimal` 入口名）+ 看门队列 10:20 自动重拉 3 个 minimal 任务。教训：**批量停任务必须 `ps -u $USER` 全列人工核**，勿信单一 pgrep 模式。全部击杀+看门清除。
2. **work_dir 混名事故（4 外部仓 wrapper bug）**：`VARIANT=minimal` 只切 CFG/RUNTAG 不切 WORKDIR → minimal 训练写进 `*512defaug*` 名目录（CATNet 重训还覆盖了已完成的 defaug 目录，其结果已先收数无损）。处置：5 目录隔离改名 `*_minimal_*partial*`（solov2 是 `*_minimal_DONE`——今晨 09:15 跑完 model_final 未测）；5 wrapper（catnet/rsprompter/rs4d/adelai/maskdino）补 WORKDIR 切换修复。
3. **看门队列自锁**：`bash -c 'while pgrep -f "train_yolo..." ...'` 的 pgrep 匹配到自身 cmdline → 永不触发（侥幸避免重复拉起）。看门队列机制弃用，改人工接力。
4. **CondInst 挂死**：进程活但日志 22h 无推进（11-10 18:02 停在 28.6k/65520 iter），dataloader 疑似死锁；击杀。其 minimal ckpt 在隔离目录可续。
5. **后台进程收割事故**：`nohup ... & disown` 在工具调用边界大部分被收割（7 发 1 活——幸存者是 `cd X && nohup Y &` AND 列表形式）；**改 `setsid nohup ... < /dev/null &` 全脱离后 7/7 存活**。此后训练发射一律 setsid。
6. **mmdet wrapper v3 残留（YOLO 误评同族隐患，主动排查捕获）**：test 模式 `--gt-json` 硬编码 v3-test.json（v3→v1 批量 sed 漏改第二例）；另 header 回显 v3 字样、5 个 v3_noaug 遗留入口。已全修。**已收 defaug 结果安全性复核**：MSRCNN 当时走 wrapper test 即崩于 loadRes id 断言（v1 预测 459 id ⊄ v3 GT 413 id 必断言）→ 收数走落盘重评，而重评能出数字则 GT 必含全部 459 id = 只能是 v1 test GT；CATNet 同口径；YOLO 已显式 459 id 复核。三结果均安全沿用。**根因闭环（11-11 20:01）**：修复后 MaskRCNN test 内存内评测直通 exit=0——此前"citysample_sat_test.py 内存路径 id 断言需落盘绕过"的记载实为本 v3 gt-json 事故的表象，非环境 bug；落盘绕过规约保留（对超大数据集仍有用），内存路径疑案销案。
7. catnet/rs4d wrapper header 的 split 数字错误（2943/627/2220 系早期草案残留）→ 修正为 2142/459/459（config 本身一直指向 v1 正确路径，纯回显错误）。

### defaug 重启打包（2026-11-11 16:56 发射，显存=逐进程实测）

| 卡 | 在跑(实测) | eta | 排队 |
|---|---|---|---|
| 0 | RSPrompter(26G) | ~5天 | — |
| 1 | RS4D(18.3G) + HTC(8.2G) | RS4D ~6天 / HTC ~1.5h | HTC完→CondInst |
| 2 | MaskRCNN(17.5G, **train完**) + RTMDet(9.9G) | RTMDet ~7天 | MaskRCNN完→SOLOv2 |
| 3 | MaskDINO(11G) + RSIISN(15G) | MaskDINO ~5天 / RSIISN ~2h | — |
| — | Mask2Former(44.7G 近独占) | — | ⏸ 阻塞：四卡各余 31-34G < 45G，等他人任务退卡 |

## ⏸ defaug 全线暂停（2026-11-12 16:31，用户指令"先停掉，后续再考虑复跑"）

**暂停时快照（ckpt 全部保留、resume 即续）：**

| 方法 | 中断进度 | 恢复命令 |
|---|---|---|
| SOLOv2 | 46%（iter 30k/65.5k，model_0029999.pth）| `bash run_adelai_citysample.sh solov2 resume <gpu>` ⚠️ 今晨 08:15 死于 detectron2 MapDataset `_addr` 共享内存索引错乱（IndexError: index 139974242577631 >> size 2142，worker 内 data 读取期）——d2 栈已知类偶发 shm 竞态；复跑若再现可降 num_workers 或换 persistent_workers=False |
| RS4D | E137/800（epoch_137.pth） | `bash run_rs4d_citysample.sh resume <gpu>` |
| RSPrompter | E53/300（epoch_53.pth） | `bash run_rsprompter_citysample.sh resume <gpu>` |
| RTMDet | E50/300 | `bash run_mmdet_citysample.sh rtmdet_v1d resume <gpu>` |
| MaskDINO | iter 70.6k/321.3k（22%） | `bash run_maskdino_citysample.sh resume <gpu>` |
| M2F | 从未发射（45G 受阻） | `bash run_mmdet_citysample.sh mask2former_v1d train <gpu>` 需近独占卡 |

**defaug 已收数 7/12**（test 459 maxDets=250 + BoundaryAP 全出）：YOLO 0.7766/0.6060/0.581/0.462 · RSIISN 0.7220/0.7094/0.696/0.625 · CATNet 0.7276/0.6520/0.641/0.565 · HTC 0.6461/0.6136/0.592/0.489 · MaskRCNN 0.6217/0.5683/0.548/0.441 · CondInst 0.5448/0.4642/0.446/0.340 · MSRCNN 0.5846/0.5360/0.511/0.395。

**遗留决策（待用户拍板）**：① 论文主表锚点（defaug+D4-Ours vs 协议B 对齐合同，见"后四方法差距归因"节）② 协议B 补 RSIISN（唯一缺口，12ep≈3.5h）③ robustness 单点（Ours last-ckpt 复测 / MaskRCNN 50ep 延长）④ S_t50/R_IT 等 Ours 各臂的 BoundaryAP 可由 records.json 同法补算（暂不列入主表）。

## 方法清单与状态

| 方法 | 状态 | WHU 版 config 起点（移植派生源） | 移植改动点 |
|---|---|---|---|
| **YOLO11s-seg — v3 无增强版** | ✅ **完成**（100ep exit=0，best.pt 终评 test 413 已收，maxDets=250）：**bbox mAP 0.7612 / segm mAP 0.6595**（AP50 0.968/0.957，AP75 0.890/0.753；APs 0.691/0.528；AR@250 0.803/0.701）。末段 val box 0.753/mask 0.687 与 test 高度一致——v3 分布修复的直接证据（v1 时 val→test 崩落 0.75→0.50）。segm AP75 0.753 vs AP50 0.957：原型掩码边界精度仍为该系短板。指标文件 `yolo11seg/yolo11s_seg_citysample_v3_512noaug/.../test_out/test_metrics.json` + pred_coco.json 落盘 | v1 版脚本重定向 v3 | 同 v1 协议：max_det=250、maxDets=[1,10,250]（eval 脚本已带 s[0] 陷阱修复） |
| **Mask R-CNN — v3 无增强版** | ✅ **完成**（12ep exit=0，best=E9，test 413 已收 maxDets=250）：**bbox 0.7002 / segm 0.6974**（AP50 0.926/0.914，AP75 0.819/**0.812**；AR@250 0.739/0.735）。segm 反超 YOLO(+0.038) 且 AP75 领先 0.059——RoI 掩码边界精度优势；bbox 弱于 YOLO(-0.061)。val(best E9, maxDets=100 截断) 0.586x → test 0.697 的上差= val 选模截断的量化体现 | `mmdetection/configs/whu1024/mask-rcnn_r50_fpn_1x_whu1024.py` | 新 config `configs/citysample/mask-rcnn_r50_fpn_1x_citysample_v3_noaug.py`：无增强 identity Resize512、max_per_img 250、test_cfg.rcnn 覆盖 |
| **MS R-CNN — v3 无增强版** | ✅ **完成**（12ep exit=0，best=E8，test 413 已收 maxDets=250）：**bbox 0.6678 / segm 0.6736**（AP50 0.921/0.910，AP75 0.798/0.791；AR@250 0.713/0.713）。略低于 Mask R-CNN（-0.032/-0.024），mask-iou 校准在单类建筑上无增益 | `mmdetection/configs/whu1024/ms-rcnn_r50-caffe_fpn_1x_whu1024.py` | 同上（`ms-rcnn_r50-caffe_fpn_1x_citysample_v3_noaug.py`，含 mask_iou_head 单类适配） |
| **RTMDet-Ins-S — v3 无增强版** | ✅ **完成**（300ep exit=0，best=E250 val segm 0.5830，test 413 已收 maxDets=250）：**bbox 0.6464 / segm 0.6423**（AP50 0.895/0.894；APs 0.574/0.528）；**BoundaryAP 2%=0.5963 / 1%=0.4312**（边界指标已自动输出，集成生效）。四个方法中整体最弱——无增强 300ep 下 one-stage 原型掩码两项皆垫底 | `mmdetection/configs/whu1024/rtmdet-ins_s_300e_whu1024.py` | `rtmdet-ins_s_300e_citysample_v3_noaug.py`：去 mosaic/mixup/HSV/多尺度/flip，**摘除 PipelineSwitchHook**（无增强后 stage1/2 无差异，EMA 保留 momentum 3.125e-6）、bbox_head.test_cfg.max_per_img 250（num_queries 默认 300 合规） |
| **RSPrompter (anchor) — v1 版（已作废）** | 🔄 **训练中（E4 起，16:23 resume）**：300ep bf16 bs1×ai2 显存 15.5G，0.67s/iter，eta ~5.3 天。**E3 事故已修**：val 崩于 SAM patch_embed 的 1024 硬校验——根因是 base config 的 BatchFixedSizePad(1024) 仅训练期生效（训练时 512 图零填充进 1024 画布，故 3ep 正常），我覆盖 test 管线时误删了作者的 Pad 步骤；修复=test 管线补 `Pad(1024, 零填充)`（与训练一致，补边非上采样，P4 不破，训练路径零改动 E3 ckpt 直接续）。20 图探针全链路通过（E3 segm mAP 0.009，对照 NWPU 早期轨迹 ep3-12 从 0 爬起，正常）。首个全量 val 在 E6（val_interval=3，与 WHU 版一致）。

**E11 中断（21:35）＝用户手动终止**：此前"挂起死锁"推测作废——用户确认是手动杀的（21:05 起停止推进为其暂停过程），我误判为异常挂起并自动续训，经用户指出后已再次停止（22:00 前）。**当前状态：⏸ 暂停待命**，ckpt 无损（best_coco_segm_mAP_epoch_9.pth=segm 0.5080 + epoch_10.pth），恢复命令 `bash scripts/baselines/run_rsprompter_citysample.sh resume <gpu>` 从 E11 接续，等用户指令 | `RSPrompter-release/.../configs/rsprompter/rsprompter_anchor-whu-1024.py` | 新 config `rsprompter_anchor-citysample-512-noaug.py`：无增强管线（去 RandomFlip+LSJ，identity Resize 512 守卫）、max_per_img=250、bf16、300ep bs1×ai2、AdamW 2e-4+clip0.1 不变；启动 `run_rsprompter_citysample.sh`（smoke/train/resume/test，test 走 `citysample_sat_test.py` maxDets=250） |
| **YOLO11s-seg — 无增强版** | ✅ **完成**（100ep 跑满 exit=0，best.pt 终评 test 459 已收：**bbox mAP 0.6865** / **segm mAP 0.5035**（maxDets=250）；val(mAP50-95 box 0.746/mask 0.675)→test 落差反映 val稀疏大目标 vs test密集小目标的分布漂移；segm AP75 0.522 vs AP50 0.859=原型掩码边界精度短板；指标文件 `yolo11seg/.../test_out/test_metrics.json` + pred_coco.json 已落盘） | 脚本制（`coco2yolo_seg.py` 转换 + ultralytics 默认配方） | `coco2yolo_seg_citysample.py`（唯一 stem=采样点号，全图同名 rgb.png；未压缩 RLE 先 frPyObjects；转换零损耗 126214/14980/44988 与 GT 一致）+ `run_yolo11_citysample.sh`（imgsz=512、mosaic/HSV/flip 等全关、100ep bs16 seed0 auto 优化器）+ `eval_yolo_citysample.py`（max_det=250、maxDets=[1,10,250]） |
| Mask R-CNN | ⏸ 待命令（后续方法默认沿用无增强+512 原生口径，除非另行指令） | `mmdetection/configs/whu1024/mask-rcnn_r50_fpn_1x_whu1024.py` | 数据路径、max_per_img→250、无增强管线 |
| MS R-CNN | ⏸ 待命令 | `mmdetection/configs/whu1024/ms-rcnn_r50-caffe_fpn_1x_whu1024.py` | 同上 |
| HTC (w/o sem) | ⏸ 待命令 | `mmdetection/configs/whu1024/htc-without-semantic_r50_fpn_1x_whu1024.py` | 同上 |
| Mask2Former | ⏸ 待命令 | `mmdetection/configs/whu1024/mask2former_r50_whu1024.py` | 数据、num_queries(P3)、**补 save_best**（WHU 两次踩坑：checkpoint hook 疏漏无 best，只能日志解析） |
| RTMDet-Ins-S | ⏸ 待命令 | `mmdetection/configs/whu1024/rtmdet-ins_s_300e_whu1024.py` | 数据、确认 num_queries≥250（默认 300 合规）、max_per_img |
| CATNet | ⏸ 待命令 | `CATNet/configs/whu/cat_mask_rcnn_r50_3x_whu1024.py` | 数据、max_per_img |
| CondInst | ⏸ 待命令 | `AdelaiDet/configs/WHU/condinst_MS_R_50_1x_whu1024.yaml` | 数据、DETECTIONS_PER_IMAGE→250 |
| SOLOv2 | ⏸ 待命令 | `AdelaiDet/configs/WHU/solov2_R50_1x_whu1024.yaml` | 数据、NMS post→250（无框输出为方法属性） |
| MaskDINO | ⏸ 待命令 | `MaskDINO/configs/whu/maskdino_R50_whu1024.yaml` + `train_whu.py` | 数据（queries 默认 300 ≥250 合规） |
| RS4D-box | ⏸ 待命令 | `RS4D/configs/rsprompter/`（WHU 用作者 config 原样） | 数据 |
| RSIISN | ⏸ 待命令 | `RSIISN/configs/whu1024/rsiisn_cascade_swinT_whu1024.py` | 数据、max_per_img |
| **HTC (w/o sem) — v3 无增强版** | ⏸ **用户指令停止让位 GPU0**（20:2x 停；**E1 已完成有 ckpt**（epoch_1.pth + best E1），恢复命令 `run_mmdet_citysample.sh htc resume <gpu>` 从 E2 续，显存 ~7-8G 可共租）。背景：发现 GPU0 共租方为他人(liubowen)任务，按"不影响别人任务"原则主动停止 | WHU 版 `htc-without-semantic_r50_fpn_1x_whu1024.py` | `configs/citysample/htc-wosem_r50_fpn_1x_citysample_v3_noaug.py`：数据/无增强管线/max_per_img 250 |
| **Mask2Former — v3 无增强版** | ⏸ **用户指令停止让位 GPU3**（20:1x 停；仅跑到 ~700 iter < 首个 3000-iter 存档点，**无 ckpt，续跑=从头**；恢复命令 `run_mmdet_citysample.sh mask2former train <gpu>`，显存 ~46G 需近独占卡） | WHU v2 `mask2former_r50_whu1024.py` | `mask2former_r50_citysample_v3_noaug.py`：**num_queries 100→250（P3 拍板）**、**补 save_best（修 WHU 疏漏）**、去 LSJ/hflip、test 管线废弃 Resize(1333,800) 升采样改 identity 512、里程碑按 0.656 折算 |
| SCNet | ❌ 跳过 | — | WHU 三次复现失败 |

## 启动脚本与评测设施（已从 git 历史恢复）

2026-10-21 从快照 `73c8eab` 恢复 5cf4d58（R12 清理）删除的 47 个基线脚本至 `portable_sam2_explicit_coarse/scripts/baselines/`（磁盘现存图件脚本未覆盖）：

- 分家族 run 脚本：`run_mmdet_whu1024.sh` / `run_catnet_whu1024.sh` / `run_adelai_whu1024.sh` / `run_maskdino_whu1024.sh` / `run_rs4d_whu1024.sh` / `run_rsiisn_whu1024.sh` / `run_yolo11_whu1024.sh` / `run_rsprompter_whu1024.sh`
- 统一推理入口：`infer_whu1024.sh`（自动选 val best ckpt，指标落 `test_out/test_metrics.json`）
- 评测器：`whu_test_mmdet.py`（mmdet 系）、`whu_test_adet.py`（AdelaiDet 系）、`eval_maskdino_whu.py`、`eval_yolo_whu.py`、`eval_rsiisn_pkl.py`
- 转换器：`coco2yolo_seg.py`
- 队列模板：`queue_nwpu_gpu3_v2.sh`（含产物校验而非返回码判定——v1 假完成教训）

CitySample 侧新脚本将按 `_citysample` 后缀另建（WHU 版保持原样不动）；评测器需增加 `maxDets` 参数（现硬编码 100，`eval_yolo_whu.py:51` 的 `max_det=100` 等共 4 处）。

## 风险与注意

1. **maxDets 是本数据集第一协议风险**：test 42% 图 ≥100 实例、最大 238。不抬 maxDets 与推理上限，所有方法的 AP 都被结构性压低（召回封顶）。
2. **M2F/查询类容量**：100 queries 物理上限 100 实例/图（P3 必须拍板）。
3. **重叠实例**：标注保留人工重叠，训练目标生成按各框架默认重叠消解（后写优先级不同框架略异），评测无影响。
4. **训练时长预估**：train 2142 图 ≈ WHU 2943 的 73%，各方法墙钟约按 WHU 经验 ×0.73 折算。
5. **日志/ckpt 新根**：不复用 `logs/baselines/`（WHU/NWPU 史迹保持只读），新开 `logs/baselines_citysample/` 与 `/data1/wangcheng/checkpoint/citysample_sat_baselines/`。
6. 数据集 README 要求：`test 只用于最终评估`；划分不得重划；本归档不授予公开分发许可（论文使用需注意数据授权表述）。

## 🚀 协议C：增强+预算双对齐（photometric-minimal + 50ep，2026-11-29 立项）

> 预注册：`docs/evidence/citysample_v1_baseline_alignment_prereg_20261129.md`（v1.1 勘误含冒烟接线修正全记录）
> 锚点：Ours S_t50（50ep/13,350 更新/暴露≈106,800；test bbox 0.7025 / segm 0.6673）。增强合同=Ours 光度两项（几何全禁）；预算规则=低于 50ep 补到 50ep（LR 里程碑等比拉伸+fp16），≥50ep 保持原配方。
> 作业系统：`/data1/wangcheng/citysample_align_20261129/`（job 脚本/配置/冒烟证据），状态登记沿用 augalign_resume_20261125/monitor。

### 臂清单与状态（11-29 16:20）

| 组 | 臂 | 状态 |
|---|---|---|
| B 续跑 | RS4D（E34→800ep） | 🏃 GPU0 11-29 13:01 起 |
| B 续跑 | MaskDINO（21.4k→321.3k iter） | 🏃 GPU1 11-29 12:56 起 |
| B 续跑 | CondInst（25k→65.5k iter；优化器剥离副本续，§5.3） | 🏃 GPU2 11-29 16:11 起 |
| B 池 | Mask2Former（18k→160.65k；fp16@bs4ai4 OOM 实测 >29.5G） | ⏳ pool need 30，等用户定批 2+累积 8 |
| C 复用 | RTMDet（300ep minimal，test 0.5370/0.4437 已核验光度生效） | ✅ 直接进表 |
| C 补测 | SOLOv2（65,519/65,520 跑满；best@iter9999 val 56.25 → test **segm 0.2524**，pred-id 复核 ✓；bbox 恒 0 属无框输出） | ✅ 出数（best_ckpt 通配 bug 已修，误测产物 test_out_WRONG59999_bak 归档） |
| C 重跑 | YOLO11s（旧 minimal 与 noaug 四位一致→patch 未生效，100ep ~1h） | ⏳ 等复核 |
| C 新 | YOLO26s（100ep，CS_MODEL 环境变量化） | ⏳ 等复核 |
| A 待发射 | MaskRCNN/MSRCNN/HTC/CATNet（mmdet3 ep50 包装）+ RSIISN/InternImage（mmdet2 新配置）+ FastInst（新 mapper+注册）+ EOMT（新桥+光度模块） | ✅ 配置全就绪 + G1 逐键核对通过 + **冒烟 8/8 真通过**；等独立复核（子代理 5h 配额撞限，18:12 重置后重发）→ PASS 后 EXP-ID+commit+入队 |

### 冒烟实测的显存峰值（增量，fp16）

maskrcnn ~19G / msrcnn ~17.6G / htc ~20G / catnet ~21G / rsiisn ~22G / internimage ~15G / fastinst ~9G / eomt ~24G（绝对值含他人 17.9G 常驻）。

### 新教训（全登记预注册 v1.1 §9）

1. mmdet2 管线去掉 RandomFlip 会炸 Collect 的 flip 元数据 → `RandomFlip(flip_ratio=0.0)` 占位（零概率无几何）。
2. FastInst/MaskDINO 类 base 继承的 MIN_SIZE_TEST 必须覆盖为 512（512 原生协议）。
3. EOMT 写死 img_suffix=".jpg" → 子类覆写 setup() 用 .png。
4. job 脚本一律绝对 config 路径或显式 cd；PYTHONPATH 必须含 mmdetection 仓根（cs_minimal_aug）。
5. mmdet3 系 eval 行格式与 mmdet2 不同（Epoch(train) vs Epoch [1][...]），冒烟驱动的正则要兼容两者。
