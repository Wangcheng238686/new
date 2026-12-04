# G1 独立审核报告：AUGALIGN-WHU-20261118 / YOLO11s-seg 对齐臂

> 审核人：G1 独立子代理（与实现者无关，未采信实现者自验，全部证据自行重跑）
> 日期：2026-11-18　仓库：/home/wangcheng/project/new（对齐状态 commit `47ce6497`，脚本无未提交改动，`git log -1 -- <script>` 确认随该 commit 入库）
> 预注册：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md`（v1.1/v1.2/v1.3，v1.3 §7 登记 YOLO 实现方式）

## 0. 审核范围

- 被审脚本：`portable_sam2_explicit_coarse/scripts/baselines/run_yolo11s_seg_whu1024_augalign.py`（未修改任何被审文件）
- 依赖：ultralytics 8.4.133 @ `/data2/wangcheng/envs/cvt2`（与原 run 同环境，原日志头部实证）
- 参照：原 run 历史日志 `logs/baselines/yolo11s_seg_whu1024_default_train_20260830_135951_pid1396098.log`（overrides 行 + train/val 扫描计数 + "100 epochs completed"）
- 审核工具：审核人自写测试 `/tmp/augalign_yolo_g1_test.py`（单元级，种子与实现者 verify-aug 的 200000+i 不相交）与 `/tmp/augalign_yolo_g1_e2e.py`（真实 data.yaml 端到端），均用 `/data2/wangcheng/envs/cvt2/bin/python` 执行

## 1. 语义等价（契约 C1-C6 逐条）

**C4 重采样抖动 `AugAlignResampleJitter` — 符合**
- 门控：`np.random.rand() >= 0.5` 直接返回原 labels，P(触发)=0.5。实测 3000 次（种子 9173000+i）触发 1482 次 = 0.4940。
- 五档：`np.random.choice({560,600,640,680,720})` 均匀抽一，= 640×{0.875, 0.9375, 1.0, 1.0625, 1.125} = ±12.5%（工作画布 640，见下）。实测五档计数 292/326/262/288/314（5σ 容差内均匀）。
- 工作画布 640 的主张成立：`BaseDataset.load_image`（`ultralytics/data/base.py` L268-277）在读取时按 `r = imgsz/max(h0,w0)` INTER_LINEAR 下采样，WHU 原生 1024² → 进管线即 640²。端到端实证 `ds[0]` 的 `ori_shape=(1024,1024)`、`resized_shape=(640,640)`；且全部 2943 张训练图原生尺寸唯一值 = 1024（从 label 扫描的 shape 全量核对，无 0 corrupt，与原 run "2943 images, 339 backgrounds" 一致）。
- 坐标净恒等：instances 全程不动（代码零操作 + 实测 3000 次 bbox/segments bit-exact，0 违规）。净效应 = 双线性往返退化：`cv2.resize(640→s, INTER_LINEAR) → cv2.resize(s→640, INTER_LINEAR)`；s=640 档像素恒等（实测像素不变数 1780 = 未触发 1518 + s640 档 262，精确闭合）。
- 与 v1.3 登记的"YOLO 工作画布 640 抖动、与 mmdet3/d2 系原生空间抖动净退化语义等价（均为 ±12.5% 重采样往返）"一致。

**C2/C3 翻转 `AugAlignFlips` — 符合**
- 两枚独立骰子：h、v 各一次 `np.random.rand() < prob`。实测四态 none/h/v/hv = 774/756/733/737（≈0.25）；2×2 列联 phi = 0.0072（独立性成立）。
- 实例处理与官方逐位一致：先 `convert_bbox('xywh')` 再 `fliplr(w)`/`flipud(h)`，与 `RandomFlip.apply_instances`（`ultralytics/data/augment.py` L1573-1591）逐步相同；`Instances.fliplr/flipud`（`ultralytics/utils/instance.py` L341-372）同步翻 segments。强制翻转（hprob=1/vprob=0 与反向）与官方 `RandomFlip(p=1.0, direction=…)` 输出的 img/bbox/segments 三者逐位相等（实测）。
- 几何解析核对（3000 次全对）：box [100,100,500,500]@640² 四态映射 none=(100,100,500,500)、h=(140,100,540,500)、v=(100,140,500,540)、hv=(140,140,540,540)；bbox 宽恒 400.0（maxdev=0）；segments 角点同映射。
- 多 worker 熵源：`seed_worker`（`ultralytics/data/build.py` L230-234，L383 作为 worker_init_fn）对 np.random 逐 worker 播种，np RNG 无缺熵问题。

**LetterBox 方图恒等 — 符合**
- 官方 `LetterBox(new_shape=(640,640))` 在 640² 输入上 r=1.0、dw=dh=0（get_params 逻辑），实测像素与坐标均 bit-exact 不变（auto=True 变体亦然）。C1 画布 640=原 run imgsz，无第二变量。

**Format 与官方 build_transforms 一致 — 符合**
- 对照 `ultralytics/data/dataset.py` L320-332：bbox_format='xywh'、normalize=True、return_mask=use_segments、return_keypoint、return_obb、batch_idx=True、mask_ratio=hyp.mask_ratio、mask_overlap=hyp.overlap_mask 全同；`bgr=0.0` 为硬编码，官方为 `hyp.bgr if augment else 0.0`——train() 已显式传 bgr=0.0，两者等价。format_class 取 `self.format_class`（YOLODataset 类属性 = Format），与官方同一入口。Format 在 8.4.133 的签名确认上述 kwargs 全部合法存在。
- C6 顺序：Compose 实际组成 `[AugAlignResampleJitter, LetterBox, AugAlignFlips, Format]`（端到端打印实证），即 抖动→画布→hflip→vflip（两翻转在同一 transform 内按 h 后 v 执行，翻转可交换）。
- val/test 路径原样：augment=False 分支委托 `super().build_transforms` → 官方 `LetterBox(scaleup=False)+Format`（实测 val 池 transforms 组成 + scaleup=False）。

## 2. 注入完备性

**v8_transforms 完全绕开 — 成立**
- `v8_transforms`（augment.py L2773-2856）是 Mosaic/RandomPerspective/CopyPaste/MixUp/CutMix/Albumentations/RandomHSV/RandomFlip 的唯一组装点，仅被 `YOLODataset.build_transforms` 的 augment 分支（dataset.py L317）调用；对齐版重写该分支、从零拼装，不含上述任何类。真实构池实证 transforms 仅含 4 个自定义/官方基础变换。
- 数据侧唯一增强入口 = `BaseDataset.__getitem__ → self.transforms(...)`（base.py L411-413），无旁路；collate/缓存路径不施加增强。
- **trainer= 类对象注入在 8.4.133 受支持**：`engine/model.py` L849 `self.trainer = (trainer or self._smart_load("trainer"))(overrides=args, _callbacks=self.callbacks)`——传入的类对象被直接实例化。`AugAlignSegTrainer` 仅覆写 `build_dataset`，其余逐键继承官方 `SegmentationTrainer`（该类本身只覆写 __init__(task='segment')/get_model/get_validator 等，不含增强逻辑）；选模机制（fitness best.pt）未被触碰，符合 §5。
- `build_dataset` 与官方 `build_yolo_dataset`（`ultralytics/data/build.py` L237-285）逐参对照：imgsz/augment/rect=mode=='val'/cache/single_cls/stride/pad(0.0|0.5)/prefix/task/classes/data 全同；hyp 用 `copy.copy(self.args)`（官方 `copy(cfg)`，等价）；`fraction=1.0` 硬编码（官方 `get_split_fraction(cfg.fraction, mode)`，cfg.fraction 默认 1.0，等价；见非阻断建议 2）。
- **close_mosaic 无副作用**：trainer 在 epoch 100−10=90 调 `dataset.close_mosaic(hyp)` → 置零 4 个 mosaic 族键并重建 transforms（dataset.py L364-372）。对齐管线重建后组成不变（实测），A 系增强持续至 100ep 末，不存在"最后 10ep 增强消失"的隐性口径漂移；smoke(2ep) 下该触发条件在 setup 期即为真，同样无害。
- erasing/auto_augment/crop_fraction 为分类任务专用（augment.py L2919/L3002、dataset.py L1203-1204 均在 classify 路径），segment 任务下惰性——原 run 的 erasing=0.4 同样从未生效，两版无不对称。

## 3. 口径保持（原 run overrides 行逐键 diff）

原 run 日志 overrides 行 vs 对齐 `run_train()`：

| 类别 | 键 | 原 run | 对齐版 | 判定 |
|---|---|---|---|---|
| 训练口径 | epochs/batch/imgsz/seed/patience | 100/16/640/0/100 | 同（train 模式） | ✓ |
| 优化器 | optimizer/lr0/lrf/momentum/weight_decay/warmup_*/cos_lr/nbs/amp/deterministic | auto/0.01/0.01/0.937/5e-4/默认/False/64/True/True | 全部默认未传 | ✓ 等价 |
| 数据 | data.yaml（2943/627，0 corrupt）/fraction/single_cls/cache | 同文件/1.0/False/False | 同 | ✓ |
| 选模 | fitness best.pt、val=True、overlap_mask/mask_ratio | True/True/4 | 同 | ✓ |
| 起点 | yolo11s-seg.pt（Transferred 555/561）、task=segment | 同文件 | 同 | ✓ |
| 运行 | workers=8、exist_ok=True、device | 8/True/0 | 8/True/传入 | ✓ |
| 增强（唯一变量） | mosaic/hsv_h/s/v、translate/scale、erasing、fliplr | 1.0/0.015/0.7/0.4、0.1/0.5、0.4、0.5 | 全 0；hflip 由 AugAlignFlips(0.5) 承接 + 新增 vflip 0.5（C2/C3 契约） | ✓ 预期内 |
| 增强（防御性归零） | mixup/cutmix/copy_paste/bgr/degrees/shear/perspective/flipud/multi_scale | 已 0/惰性 | 显式 0/False | ✓ |
| 日志 | plots | True | **False** | 非阻断建议 1 |
| 输出 | project/name | whu1024_baselines/yolo11seg/…_default | …/augalign/yolo11seg/…_augalign | ✓ 契约要求新增目录 |

无漏关项：segment 任务下 ultralytics 的全部增强入口（v8_transforms 全家 + 分类专用的 albumentations/auto_augment/erasing/crop_fraction）或被从零拼装绕开、或任务惰性，闭合。

## 4. 独立分布复测（审核人自写，未用 --mode verify-aug）

`/data2/wangcheng/envs/cvt2/bin/python /tmp/augalign_yolo_g1_test.py`（N=3000，种子 9173000+i / 5511000+i，与实现者种子不相交）：

```
A1 jitter 门控率 0.4940（期望 0.5）                        PASS
A2 五档计数 292/326/262/288/314（5σ 内均匀）               PASS
A3 像素不变率 0.5933（理论 0.5+0.5×0.2=0.6）               PASS
A4 不变数 1780 = 未触发 1518 + s640 档 262（精确闭合）      PASS
A5 坐标恒等 0 违规（bbox/segments bit-exact）              PASS
B1 四态 0.258/0.252/0.244/0.246                           PASS
B2 h/v 独立性 phi=0.0072                                  PASS
B3 bbox 宽恒 400.0（maxdev=0.00e+00）                     PASS
B4 四态解析几何映射（bbox+segments）3000 次全对            PASS
C1-C3 LetterBox(640) 像素/坐标恒等（含 auto=True）         PASS
E1 强制 h/v 翻转与官方 RandomFlip img/bbox/seg 逐位相等    PASS
```

端到端 `/tmp/augalign_yolo_g1_e2e.py`（真实 data.yaml，镜像 run_train 的 cfg）：

```
D1 train transforms == [AugAlignResampleJitter, LetterBox, AugAlignFlips, Format]   PASS
D2/D3 全部 2943 张训练图原生 1024×1024（唯一值）                                      PASS
D4/D8 输出 img 张量 3×640×640（首 50 样本）                                          PASS
D5 ori_shape=(1024,1024)、resized_shape=(640,640)——加载期下采样实证                  PASS
D6 归一化 xywh bbox ∈ [0,1]                                                          PASS
D7 真实图像同 index 连续 24 次抽取 21/23 对不同（增强实际触发）                       PASS
D9 close_mosaic 重建后管线组成不变                                                    PASS
D10 val 池 == [LetterBox(scaleup=False), Format]（官方非增强路径原样）                PASS
```

实现者自带的 verify-aug 口径（可见触发率期望 0.4 = 0.5 门控 × 4/5 非恒等档）与我的门控/档位分解一致，交叉印证。

## 5. smoke/train 模式静态检查

- `--mode smoke`：epochs=2、val=False、name 追加 `_smoke`（与全量目录分离不覆写）、exist_ok=True、输出 project=/data1/wangcheng/checkpoint/whu1024_baselines/augalign/yolo11seg；增强对齐路径与 train 完全相同（同一 run_train，仅 epochs/val/name 三处分支）。2ep 下 close_mosaic 条件在 setup 期触发一次管线重建，同管线无害（D9 实证）。
- `--mode train`：口径见表 §3；argparse choices=[train, smoke, verify-aug]，默认 verify-aug（不训练），入口安全。

## 6. 问题分级

**阻断：无。**

**非阻断建议：**
1. `plots=False` 与原 run（plots=True）不同——仅影响训练曲线/混淆矩阵等图表产物，不影响训练动态与指标；若全量发射时希望与原 run 产物对齐可改回 True。
2. `build_dataset` 中 `fraction=1.0` 硬编码、rect 未合并 `cfg.rect or`——当前 args（fraction=1.0、rect=False 默认）下与官方逐键等价，但该脚本若未来被复用并传 fraction<1 或 rect=True 会偏离官方行为；建议后续加注释或透传。
3. `AugAlignFlips`/jitter 用 np.random，官方 RandomFlip 用 stdlib random——两者均在 DataLoader worker 内被 seed_worker 播种，分布等价（已实测），仅 RNG 流不同，无行为影响。
4. 理论边角：jitter 对非方图会先缩至 (s,s) 再回原尺寸（方图 WHU 不触发，D2/D3 证明全量 1024²）；无需处理，仅登记。

## 7. 结论

五元组语义（C1-C6）、注入完备性、口径保持（唯一变量=增强）、独立分布复测、smoke/train 可用性五项全部通过；无阻断问题。同意进入 G2 smoke 门。

VERDICT: PASS

## v2.0 复审记录

> 审核人：v2.0 契约变更复审子代理（独立于实现者与 v1.x G1 审核人，全部证据自行重跑）
> 日期：2026-11-18　被审提交：`46e2e338`（工作区对被审脚本 `git diff 46e2e338 -- <script>` 为空，无未提交改动）
> 契约依据：预注册 v2.0 段（用户决策"关闭对比算法多尺度增强"；C4' = 抖动整项移除，C1/C2/C3/C5/C6 不变）
> 环境：ultralytics 8.4.133 @ `/data2/wangcheng/envs/cvt2`（与 v1.x G1 及原 run 同环境）

### V1. diff 审计（改动恰为抖动移除 + verify 口径更新）

- `git show 46e2e338 -- <script>`：改动 = ① 删 `import cv2`；② 删 `JITTER_SCALES` 与 `AugAlignResampleJitter` 类整体（22 行）；③ Compose 中 `AugAlignResampleJitter()` 替换为一行 v2.0 注释，`LetterBox + AugAlignFlips + format_class` 拼装未动；④ `run_verify_aug` 删抖动段与 `jit` 计数，改为纯翻转四态输出；⑤ docstring 版本号 v1.2/v1.3 → v2.0。**无其他改动。**
- train 口径不变的形式化核验：对两版 diff 的全部 +/- 行 grep 训练键（epochs/batch/imgsz/seed/patience/优化器/全部增强超参/plots/workers/val/device/project/name/exist_ok/trainer），命中行仅为 `JITTER_SCALES` 删除行（因含 "scale" 子串误中）——`run_train()` 函数体逐字节未动：100ep/bs16/imgsz640/seed0/patience100、增强超参全零清单（mosaic/mixup/cutmix/copy_paste/erasing/hsv×3/bgr/degrees/translate/scale/shear/perspective/fliplr/flipud/multi_scale）逐项与 v1.x G1 §3 表一致。
- 残留引用扫描：脚本内 `cv2|JITTER|ResampleJitter` 零命中；全 scripts/ 目录对被审脚本的唯一外部引用 = `augalign_smoke_whu.sh` L90-92，仅传 `--mode smoke --device 0`，接口无抖动耦合。

### V2. 注入完备性复核（8.4.133 框架锚点重证）

- `v8_transforms`（Mosaic/RandomPerspective/CopyPaste/MixUp/CutMix/Albumentations/RandomHSV/RandomFlip 唯一组装点）仍仅被 `YOLODataset.build_transforms` 的 augment 分支调用；对齐版覆写该分支从零拼装，结构级构造实证 train 管线 == `[LetterBox, AugAlignFlips, Format]`（无任何 v8 家族成员、无抖动残留）；augment=False 分支委托 super() → 官方 `[LetterBox(scaleup=False), Format]` 原样。
- `BaseDataset.__getitem__ → self.transforms` 仍为数据侧唯一增强入口（无旁路）；`trainer=` 类对象注入在 `engine/model.py` 仍受支持；`close_mosaic` 经 `build_transforms` 重建管线，对齐版重建后组成不变（实测）。v1.x G1 §2 其余结论（build_dataset 逐参对照、fraction/rect 等价性）因代码未动直接沿用。

### V3. 独立合成分布复测（`/tmp/augalign_yolo_v2_retest.py`，种子 6248000+i / 13572460+i，与实现者 200000+i 及 v1.x 审核 9173000+i / 5511000+i 均不相交；N=3000，5σ 容差 119）

```
A1 四态 757/762/752/729（≈0.25 each）                        PASS
A2 h/v 独立性 phi=0.0030                                     PASS
A3 画布恒 640（0 违规）                                      PASS
A4 bbox 宽恒 400.0（maxdev=0，0 违规）                       PASS
A5 输出=纯翻转置换 bit-exact（无插值残留，v2.0 核心断言）      PASS
A6 bbox 四态解析映射 3000 次全对                             PASS
A7 segments 角点映射全对                                     PASS
B1 第二组种子 749/730/758/763（≈0.25 each）                  PASS
C  强制 h/v 翻转与官方 RandomFlip img/bbox/seg 逐位等价        PASS
D  LetterBox(640) 方图像素+坐标 bit-exact 恒等（真实 Instances）PASS
E1 train 管线 == [LetterBox, AugAlignFlips, Format]           PASS
E2 val 管线 == 官方 [LetterBox, Format]                       PASS
E3 管线重建（close_mosaic 语义）组成不变                      PASS
合计 14/14 PASS
```

A5 为 v2.0 专项新增：输出图像与"按态翻转的输入"逐位相等，证明管线内已无任何重采样/插值操作（若抖动残留则必不成立）。过程诚实登记：C 组首两轮 FAIL 系审核人自写测试缺陷（随机框出现 x2<x1 退化 + 共享 Instances 对象被 ours 原地改写后污染官方对照），与被审代码无关，修正构造后全对。

### V4. verify-aug 模式实跑

```
$ python run_yolo11s_seg_whu1024_augalign.py --mode verify-aug
YOLO v2.0 认证: none~0.250 h~0.241 v~0.256 hv~0.253 (期望各0.25) 违规 0/3000
```

与 v2.0 纯翻转口径一致：仅报四态频率 + 违规计数（含画布 640 与 bbox 宽 400 双校验），无抖动指标残留；数值与提交说明（0.250/0.241/0.256/0.253）一致，且与本复审独立测得的分布（V3）交叉吻合。入口默认 verify-aug 不训练，`--mode` choices 不变。

### V5. 问题分级

**阻断：无。**

**非阻断（登记，不阻碍 G2）：**
1. docstring L7-10 仍保留被删抖动的 v1.x 语义描述（"工作画布 640 → {560,600,640,680,720} → 回缩 640² …"）作为"已移除项"的历史括注，行文略绕；建议 G3 全量 commit 时清理为纯 v2.0 描述。
2. v1.x G1 非阻断建议 1/2（plots=False 与 fraction=1.0 硬编码）随代码未动原样沿用，结论不变。
3. 预注册 v2.0 "残留不对称登记"（Ours 实跑仍含插值退化、对齐臂无）已知悉，属诚实披露的契约内不对称，非实现缺陷。

### V6. 结论

diff 恰为契约变更本体、train 调用口径零漂移、注入完备性在 8.4.133 重证成立、独立双种子分布复测 14/14 全绿（含 v2.0 专项"纯翻转置换无插值残留"断言）、verify-aug 输出口径一致。v2.0 契约（C4'：LetterBox(640)+hflip0.5+vflip0.5，抖动整项移除）实现正确，同意进入 v2.0 G2 smoke 门。

VERDICT(v2.0): PASS
