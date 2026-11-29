# CitySample-Sat v1 对比算法 campaign 预注册：增强对齐 Ours（光度两项）+ 样本暴露对齐（50ep）

- 日期：2026-11-29（v1.0，草稿至用户批准发射；批准前不上卡）；**v1.1 勘误**（2026-11-29，冒烟实测发现的三处接线修正，见 §9）
- 范围：`CitySample_SatUAV_TrainMinimal_v1_20261021` 卫星侧（train 2142 / val 459 选模 / test 459 终评，单类 building，512×512，固定 70/15/15 空间划分不得重划）
- 主对比锚点：**Ours S_t50**（`/data2/wangcheng/checkpoint/ue_compact_s_t50_full50_20261103`，test bbox 0.7025 / segm 0.6673，BoundaryAP 2%/1% = 0.6516/0.5616）
- 前序文档：`whu1024_baseline_aug_alignment_prereg_20261118.md`（WHU/NWPU augalign 合同）、`/data1/wangcheng/augalign_resume_20261125/prereg_draft_nwpu_budget_parity_v2_4.md`（NWPU 预算补齐规则）、`CitySample_Sat_BASELINE_TRACKING.md`（本数据集协议史）

## 1. 背景与动机

WHU/NWPU augalign campaign 的核心结论：基线必须在与 Ours 相同的增强合同与足够的训练预算下评测，否则对比表同时混杂"架构差异"与"增强/预算差异"。NWPU 补齐批（ep300）实测证明：12ep 臂补到 300ep 后 segm AP 普涨 15-30 点，**样本暴露量（epoch × 训练图数）对收敛至关重要**。

CitySample v1 上沿用同一思想，但有两个数据集特异性事实：

**事实 A（增强合同）**：Ours 在本数据集的增强 ≠ WHU/NWPU 的双翻转。因跨视角几何一致性约束，Ours 卫星臂（S_t50 及全部 R 系）**几何增强全禁**（无翻转/多尺度/裁剪），仅两项光度增强：
- 高斯噪声：p=0.5，σ=0.02（[0,1] 域，像素域≈5.1）
- ColorJitter：p=0.5（RandomApply），brightness=0.15 / contrast=0.15 / saturation=0.10 / hue=0.02

因此本数据集的"增强对齐"= 上轮 campaign 的**协议B（minimal）合同**（其 `cs_minimal_aug.py`/`cs_minimal_mapper.py` 即为此逐参数实现），而非双翻转。

**事实 B（预算）**：Ours = 50 epoch / 13,350 次优化更新（4GPU×1×累积2，有效批 8）/ 样本暴露 ≈106,800（每 epoch 取 2136/2142 张）。本数据集现有基线多数沿用 12ep（1x）配方 = 仅 24% 暴露量；其"E9-10 平台"发生在 1x 学习率两次衰减之后，属调度假平台（NWPU 同款现象）。12ep 臂的验证曲线与调度史支持补暴露量后继续上涨。

## 2. 增强合同（逐参数）

| 项 | 合同值 | 实现载体 |
|---|---|---|
| 几何增强 | **全禁**（翻转/多尺度/裁剪/mosaic/mixup/旋转/平移/剪切/透视全关） | 各配置管线 |
| 画布 | **512×512 原生 identity**（`Resize(512,512,keep_ratio=False)`；d2 系 `ResizeShortestEdge(512,512)`；RS4D/RSPrompter 测试侧 Pad(1024) 为零填充合同不变） | 各配置管线 |
| 光度① ColorJitter | brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02, p=0.5，四子操作每次随机顺序（torchvision 语义） | `cs_minimal_aug.CSColorJitter`（mm 系）/ `cs_minimal_mapper.CSMapper`（d2 系）/ YOLO patch |
| 光度② 高斯噪声 | σ=0.02（[0,1] 域），p=0.5，加性 | `cs_minimal_aug.CSGaussianNoise` / CSMapper / YOLO patch |
| 其余光度 | HSV/BGR/自动增强全关 | 各配置 |

**已登记的已知差异**（全臂一致，不构成臂间混淆）：
1. 算子顺序：本合同实现为 ColorJitter→Noise；Ours 快照为 noise→color（`order="noise_then_color_RGB_uint8"`）。两者均为逐参数对齐的独立光度算子，顺序差异登记为已知项。
2. 通道序：mm 系在 BGR uint8 上操作（hue 旋转方向与 Ours 的 RGB 域相反，幅度 0.02 极小）；每子操作收口 uint8 与 torchvision 全 float 链差 <1 灰阶。上轮协议B已复核为等效实现。

## 3. 预算规则（R1-R6，仿 NWPU v2.4）

- **R1 触发**（只看配置不看结果）：训练暴露量低于 Ours（<50 epoch 等价）的臂 → 补到 50ep；≥50ep 的臂保持原配方预算不动。
- **R2 调度**：补暴露量的臂从零重训到 50ep；优化器、峰值学习率、warmup、batch×累积、预训练起点、增强、选模机制全部不变；**学习率衰减位置等比拉伸**（如 1x 的 [8,11]→[33,46]，CATNet 3x 的 [28,34]→[39,47]）。
- **R3 不早停**（Ours 无早停；50ep 全程跑满后按验证曲线选模）。
- **R4 从零重训**，不接着旧 12ep/36ep 的 minimal run 续（旧调度末段 LR 已衰减到 1%）。
- **R5 旧结果保留原地**：新 run 进 `_ep50` 后缀新目录；协议B旧 12ep 结果作为下界参考保留。
- **R6 仅环境级提速**：`OMP/MKL_NUM_THREADS=4`；fp16 见 §5 登记偏差。

各臂预算对照（样本暴露 = epoch × 2142）：

| 臂 | 原配方预算 | 暴露量 vs Ours(≈106,800) | 动作 |
|---|---|---|---|
| Mask R-CNN / MS R-CNN / HTC | 12ep | 24% | 重训 50ep（R2） |
| RSIISN | 12ep | 24% | 新 minimal 配置 + 重训 50ep |
| CATNet | 36ep | 72% | 重训 50ep |
| InternImage-T / FastInst / EOMT | 12ep 等价 | 24% | 新桥 + 50ep |
| YOLO11s / YOLO26s | 100ep（13,375 更新≈Ours 13,350） | 200% | 保持 100ep（上轮即按预算对齐臂处理） |
| CondInst / SOLOv2 | 65,520 iter ≈ 245ep | ~490% | 保持原配方 |
| Mask2Former / RTMDet / MaskDINO | 300ep | 600% | 保持原配方 |
| RS4D | 800ep | 1600% | 保持原配方（带平台监视，见 §6） |

## 4. 臂清单与处置

| 组 | 臂 | 处置 |
|---|---|---|
| A 重训 50ep | Mask R-CNN、MS R-CNN、HTC、CATNet、RSIISN、InternImage-T、FastInst、EOMT | 新 `_ep50` 配置（§2 合同 + R2 预算）+ fp16 |
| B 续跑原配方 | CondInst（25k/65.5k）、Mask2Former（18k/160.65k）、MaskDINO（21,419/321,300）、RS4D（E34/800） | 同 minimal 配置同目录 resume |
| C 复用已完成 | RTMDet（300ep，best E150，test 0.5370/0.4437）；SOLOv2（65,519/65,520 跑满，best@iter9999 val 56.25，**需用 best ckpt 补 test**） | 落盘配置已核验光度两项在管线内 |
| C 重跑 | YOLO11s（旧 minimal 结果与 v1-noaug 四位一致，光度 patch 疑似未生效 → 重跑 100ep ~1h） | 同脚本、核验 patch 生效 |
| 新增 | YOLO26s（100ep，权重 `new/yolo26s-seg.pt`） | 扩展 minimal 脚本 --model |

排除：RSPrompter（Ours 基座）、SCNet（WHU 三次复现失败史）、EdgeCrafter（不入本 campaign，继续在 WHU/NWPU 池中等整卡）。

## 5. 登记偏差

1. **fp16 混合精度**（A 组重训臂 + M2F 视显存而定）：mmdet3 `AmpOptimWrapper(loss_scale=dynamic)`；mmdet2 `GradientCumulativeFp16OptimizerHook`；EOMT `16-mixed`。用户已在 NWPU 批（2026-11-27）批准同款偏差；实测省约 25% 时间与显存。bf16 在 mmcv 2.1 RoIAlign 上不可用。B 组续跑臂保持原精度（RS4D 本身 bf16）。
2. **RS4D 显式 `--resume-from`**：其 minimal partial 目录的 `last_checkpoint` 文件被污染（指向 defaug 目录的绝对路径），`--resume` 会加载错误来源权重；必须用显式 `--resume-from <本目录>/epoch_34.pth`。
3. **CondInst `ASPECT_RATIO_GROUPING=False`**（d2 流式采样器 IndexError 的既定 workaround，WHU 已登记同款）；**CondInst 续跑用剥离优化器的 ckpt 副本**（`model_0024999_noopt.pth`，模型+迭代数+调度器保留）：旧 partial 的优化器状态为旧版逐参数分组（126 组）与当前 d2 v0.6 构造（2 组）不兼容、无法加载；SGD 动量在 iter 25k 重塑——与本 campaign WHU CondInst 的实际语义一致（d2 v0.6 周期 ckpt 本不存动量），且仓内 `tools/remove_optim_from_ckpt.py` 为既有先例。原 ckpt 原样保留。
4. **M2F 显存**（11-29 15:03 GPU2 实测）：fp16 下 bs4×ai4 的峰值仍 **> 29.5 GB**（共租卡可用量），训练首个前向即 OOM（单次分配 2.58 GB 失败，卡已满 47.4 GB）。处置：入池等待近整卡（need 30）；若用户批准"批 2+累积 8"（等效批 16 不变，NWPU CATNet 同款已批先例），可在共租卡立跑。另注意：IterBased 循环每次重启要快进 dataloader 18,000 步（实测约 60 分钟，纯 CPU），重试代价高。
5. **d2 系训练 GT 为 d2poly 多边形近似**（d2 读不了未压缩 RLE），终评一律对原始 RLE GT——上轮协议B既有登记。

## 6. 选模与评测协议（沿用本数据集既定协议）

- 选模：val 459 上 `coco/segm_mAP` 峰值 ckpt（`save_best`，d2 系按 metrics.json 的 segm/AP 峰值，YOLO 按 fitness best.pt）
- 终评：test 459 单 ckpt、无 TTA、maxDets=[1,10,250]、推理上限 250、BoundaryAP 2%/1% 伴随指标；主指标 test bbox mAP + 伴随 test segm mAP 双报（单指标禁令）
- 每次 test 收数必做：预测 image_id ⊆ GT id 且图数=459（YOLO 误评事故立规）
- **RS4D 平台监视**：800ep 全程约 50h+，为最长臂；若验证曲线连续多窗口（≥3 个存档间隔）无新高，报用户批准后停（WHU ep155 先例），表值用 best ckpt 并注明。
- RS4D minimal resume 时若 60ep 窗口内无新高（best 仍为 E34），同样报批。

## 7. 门与治理

- **G1 配置核对**：每个新配置 vs 其 base 的叶子级 diff（`config_pairdiff.py`），差异必须恰为预期键集（管线/预算/精度/work_dir），证据落盘 campaign 目录。
- **G2 冒烟**：新配置 2ep 冒烟（**先清空 smoke 目录**——NWPU 假冒烟教训）；验收 = 退出码 0 + 损失有限 + 真实验证行 + 光度算子出现在 resolved 管线。续跑臂（配置未变）不冒烟；M2F fp16 单独冒烟测显存。
- **独立复核**：发射前子代理审计（配置/接线/排队/复用臂证据），VERDICT 落盘 `docs/reviews/`。
- **EXP-ID**：发射时登记 `docs/EXP_REGISTRY.md`（0088 起逐臂），按治理规程 commit。
- **追踪**：`CitySample_Sat_BASELINE_TRACKING.md` 新增 campaign 节；收尾出"对齐版全表 vs Ours S_t50"阶段汇总。

## 8. 期望与判读锚点

- 下界：协议B 12ep 旧结果（MaskRCNN 0.5228/0.4844、MSRCNN 0.5167/0.4785、HTC 0.5282/0.5042、CATNet 0.616/0.5423、RTMDet 0.5370/0.4437）——50ep 臂应显著超过。
- 上界语境：defaug 结果（RSIISN 0.7220/0.7094、CATNet 0.7276/0.6520、MaskRCNN 0.6217/0.5683）——对齐臂弱增强下低于 defaug 属预期（与 WHU/NWPU "RS4D/MaskDINO 掉、R-CNN 系无伤"的梯度一致）。
- Ours 锚点 0.7025/0.6673；注意 defaug 下 RSIISN/CATNet 已超过该值，对齐后差距形态待实测，如实报告。

## 9. v1.1 勘误（2026-11-29 冒烟实测接线修正）

三处均为"实现接线"而非"协议变更"，增强合同与预算规则一字未动：

1. **RSIISN / InternImage（mmdet2 栈）train_pipeline 增补 `RandomFlip(flip_ratio=0)`**：mmdet2 的 `Collect`（formatting.py:343）无守卫读取 `results['flip']`，其默认 meta_keys 含 flip/flip_direction；defaug 管线靠 RandomFlip 写入，minimal 管线删除该变换后首批次即 KeyError。补零概率翻转=无几何变化，仅补齐元数据（语义仍为几何全禁）。
2. **FastInst 配置覆盖 `INPUT.MIN_SIZE_TEST: 512 / MAX_SIZE_TEST: 512`**：base 继承 576/777 会把 512 原生图上采样，违反本数据集"512 原生不上采样"协议（WHU/NWPU 上 576 是方法原生口径故无需覆盖；CitySample 必须覆盖）。val/test 走默认 mapper 读这两键。
3. **EOMT 数据模块覆写 `setup()` 用 `img_suffix=".png"`**：EOMT 父类写死 `.jpg` 过滤，会把桥内全部 png 过滤成空数据集（num_samples=0）。桥保持原生 png（不重压图），子类改后缀过滤即可；标注 file_name=`<image_id>.png` 与 zip 内部名一致。CPU 干跑验证 train 2142 / val 459。

另登记两处发射期教训（与 NWPU 批同款）：job 脚本一律用绝对 config 路径（相对路径在无 cd 时解析失败）；mmdet3 系 job 的 PYTHONPATH 必须含 mmdetection 仓根（cs_minimal_aug 的 custom_imports）。
