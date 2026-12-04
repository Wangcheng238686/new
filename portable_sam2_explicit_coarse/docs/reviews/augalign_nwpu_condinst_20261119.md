# G1 独立审核报告：AUGALIGN-NWPU v2.1 / CondInst 臂（detectron2-AdelaiDet 栈）

> 审核人：G1 独立子代理（重新审核轮；前一位审核员被系统 OOM 终止未留报告，本轮全部证据自行重跑，不采信实现者自述）
> 日期：2026-11-19　家族：AUGALIGN-WHU-20261118 → NWPU 扩展附则 v2.1　臂：CondInst（#9/12）
> 契约依据：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` v2.0 修订（纯双翻转，C4' 抖动整项移除）+ NWPU 附则 v2.1（condinst/solov2 行 = RSE shortest 800 / max 1333；mapper 参数化 AUGALIGN_MIN/MAX_SIZE，默认 1024=WHU 回归不变）
> 参照方法论：`docs/reviews/augalign_whu_condinst_20261118.md`（v1.x G1 + v2.0 复审）、`augalign_nwpu_yolo11_20261119.md`

## 0. 审核范围与仓库状态

- 被审仓库：`/home/wangcheng/project/AdelaiDet`，对齐状态 commit **7688f76**（HEAD，工作树 clean，`git status` 零 M/零未跟踪——v1.x/v2.0 复审登记的遗留改动已由前置 commit 692c5a6 全部固化，复审 S3 项落实）。
- 本臂被审文件（`git show 7688f76 --stat` 恰 6 文件，本臂涉及 5 个 + 共享 mapper/defaults）：
  - `adet/data/augalign_dataset_mapper.py`：`build_augalign_augmentations(min_size=None, max_size=None)` 参数化（`min_size or [1024]` / `max_size or 1024` 回退默认）；mapper `__init__` 经 `cfg.INPUT.get("AUGALIGN_MIN/MAX_SIZE", WHU 默认)` 注入；
  - `adet/config/defaults.py`：+3 行（注释 + `_C.INPUT.AUGALIGN_MIN_SIZE=[1024]` + `_C.INPUT.AUGALIGN_MAX_SIZE=1024`），自 61e3c55 以来的全部 defaults 改动；
  - `configs/NWPU/condinst_MS_R_50_1x_nwpu.yaml`（原版入版，_BASE_ ../CondInst/Base-CondInst.yaml）与 `configs/NWPU/condinst_MS_R_50_1x_nwpu_augalign.yaml`（新增，_BASE_ 原版）；
  - `tools/train_net.py` / `adet/data/__init__.py`：`git diff 61e3c55..7688f76` 为空——elif 注入分支逐字未动（v2.0 复审结论直接沿用）。
- 环境：dt2（`/data2/wangcheng/envs/dt2`，detectron2 0.1.3 @ `/data2/wangcheng/detectron2-9eb4831` 开发副本，adet 以 editable 指向被审仓）；**环境锚定专项见 §2/S1（原 NWPU run 锚 d2 0.6）**。
- 审计脚本：`/tmp/augalign_nwpu_v21/{adet_test1_regression,adet_test2_cfgdiff,adet_test3_realdata}.py`（condinst 臂独立运行；v2.0 mapper 快照 `git show 61e3c55:...` 置于 /tmp stub 包做 A/B）。被审仓库零修改（仅读）。
- 内存纪律：合成为主；真实 NWPU 数据 condinst/solov2 各自单进程逐臂加载、`del`+`gc` 释放后再起下一臂进程，无双数据集驻留（`import adet.data` 仅注册 catalog 不加载 dict）。

## 1. mapper 参数化 WHU 回归（审后改动重点）——三层逐位验证

**A 结构逐位**：v2.0 快照 `build_augalign_augmentations()` vs v2.1 无参调用，逐 aug `__dict__` 签名相等：`[RSE(short_edge_length=(1024,), max_size=1024, sample_style='choice', interp=2), RandomFlip(0.5,h), RandomFlip(0.5,v)]`——恰三件套、无 RandomApply。✔
**B RNG 行为逐位**：同种子 A/B（N=500，`StandardAugInput.apply_augmentations`，1024² 图）输出图像 `np.array_equal` 500/500、翻转态序列一致 500/500。✔
**C 分布逐位复现**：新代码默认参数、seed 20261118、N=4000 → 四态 (0,0)/(1,0)/(0,1)/(1,1) = **948/1003/1028/1021，与 WHU v2.0 复审记录逐位相同**（RNG 消费序 choice(单档)+两枚 _rand_range 不因参数化改变）；画布 4000/4000 恒 1024²。✔
**新键语义**：`get_cfg()` 裸默认 `AUGALIGN_MIN_SIZE=[1024]`/`AUGALIGN_MAX_SIZE=1024`/`AUGALIGN=False`；两个 **WHU augalign yaml 均未设新键**（文本 grep + merge 后值=默认实证）；以 WHU yaml 构造 mapper → 增强列表与 v2.0 快照逐位相等（**新键仅显式设置时生效**成立）；`is_train=False` eval 增强=RSE((800,800),1333) 与原版同（eval 路径零影响）。✔
**NWPU 生效**：NWPU augalign yaml merge 后 `[800]/1333`；mapper 首段 `RSE((800,),1333,choice)`、后两段双翻转与 v2.0 逐位同签名。✔
新键全仓消费点仅 defaults 定义 + mapper 注入两处（grep 实证），不泄漏进模型/评测路径。微注：`min_size or [1024]` 对显式空列表回退 1024（防御式，无任何 config 使用，无行为面）。

## 2. NWPU yaml 深对比 + 原 run 出处交叉验证

- **augalign vs 原版 yaml**（adet get_cfg 全键展平，N_KEYS=381）：差异**恰为 4 键** `INPUT.AUGALIGN`（False→True）、`INPUT.AUGALIGN_MIN_SIZE`（[1024]→[800]）、`INPUT.AUGALIGN_MAX_SIZE`（1024→1333）、`OUTPUT_DIR`（augalign 专用新目录，尚不存在——G1 先于 G2 状态正常）。✔
- **调度逐键继承**：`MAX_ITER=19500`、`STEPS=(13000,17340)`、`IMS_PER_BATCH=8`、`BASE_LR=0.005`、`CHECKPOINT_PERIOD=EVAL_PERIOD=1000`、`MIN_SIZE_TRAIN=(640..800)/MAX 1333/TEST 800`、`DATASETS=(nwpu_train,nwpu_val)`、`FILTER_EMPTY_ANNOTATIONS=False`、`FCOS.NUM_CLASSES=10`、`WEIGHTS=R-50.pkl`、`FCPOSE_ON=False`（elif 可达）、`CROP/IS_ROTATE=False`、`MASK_FORMAT=polygon` 两臂同值。**勘误登记：任务简报"90k/78000 iter"中 90k 为 WHU 臂口径；NWPU 原 run 实际 19500 iter（300ep 折算），已对原 run 落盘 config 逐键核实**。✔
- **原 run 出处交叉**：原 run（2026-09-03，`tools/train_net.py --config-file configs/NWPU/condinst_MS_R_50_1x_nwpu.yaml` + opts OUTPUT_DIR）落盘 config.yaml vs 已入版原版 yaml 合并结果：差 9 键，全部为 **d2 defaults 面漂移**（见 S1）——5 键 run 侧独有（INPUT.RANDOM_FLIP、RETINANET.BBOX_REG_LOSS_TYPE/NORM、RPN.CONV_DIMS、SOLVER.AMP.ENABLED=False，均为 d2 0.6 defaults 键、CondInst 路径不消费）、1 键值差（WEIGHT_DECAY_BIAS：run=None→回退 WEIGHT_DECAY=1e-4，现=1e-4，**有效值相等**，两版 solver 源码核实）、+3 AUGALIGN 新键（默认 WHU 值）。yaml 内容本身与原 run 一致。✔（附条件）

## 3. NWPU 特查

- **注册链可达**：`import adet.data` → `builtin.py` L69 `from .nwpu_builtin import register_nwpu_datasets`（692c5a6 已入版）→ `nwpu_builtin.py` 注册 `nwpu_train/nwpu_val`（json+positive image set，路径含空格，cat id 1-10→0-9）。实证 `DatasetCatalog`：train **520 图/3178 实例**、val **130 图/743 实例**（零空标注图）、thing_classes=10、图片文件 520/520 存在（空格路径 os.path.isfile 直读）；**520/520 全部非方形**（517 种唯一尺寸，(358,709)…(1028,1728)）——v2.1 附则"NWPU 非原生方形"数据侧证实。✔
- **elif 可达**：`tools/train_net.py` L117-123 `FCPOSE_ON=False → elif cfg.INPUT.AUGALIGN → AugAlignDatasetMapper(cfg, True)`，与 61e3c55 逐字同（区间 diff 空）。✔
- val 兼任 test：`DATASETS.TEST=("nwpu_val",)` 两臂同值（深对比实证），test loader 走 DefaultTrainer 默认（未重写），与原 run 协议一致。✔

## 4. 合成分布 + 真实数据端到端（condinst 臂 22/22 PASS）

- **非方形 RSE 800/1333 语义**：5 个真实 NWPU 形状（含最扁/最大/中位）×5 次合成，输出尺寸与 d2 0.1.3 `get_transform` 解析式（shortest→800，若长边越界则按 1333/max 回缩，int(x+0.5)）**全部相等**；帽内最短边=800、最长边恒≤1333；触帽时（如 (358,709)→(673,1333)、(1028,1728)→(793,1333)）语义=原 run 640-800 choice 主档上限的无损取向，与附则依据一致（原 run MAX_SIZE_TRAIN=1333 同值）。✔
- **翻转精确性**：翻转态输出=解析缩放后 np.flip **逐位相等**（30/30 抽中样本）；无翻转态=纯缩放。✔
- **四态分布**：N=4000 双种子——seed 20261118 = 948/1003/1028/1021（与 WHU v2.0 三臂复测逐位一致，家族交叉印证）；seed 20261119 = 1000/1004/989/1007；各≈0.25（二项 se≈0.0068），χ²(3df)=3.938/0.186 < 7.815（h/v 独立）。✔
- **真实数据端到端**：8 张真实图过 mapper（is_train=True）：输出尺寸 8/8=解析语义、实例数 8/8 无损（无裁剪）、gt_boxes 全在画布内、`gt_masks=PolygonMasks`（condinst 路径，polygon 几何级联——框架级偏差沿用 WHU 登记）。✔

## 5. 问题分级

**阻断级：无。**

非阻断（登记，不阻碍本门；S1 为 G2/G3 发射前置条件）：
- **S1(v2.1) 环境锚定（adet 两臂共担，本轮最重要发现）**：NWPU 原 run 锚定 **detectron2 0.6 @ /tmp/detectron2-0.6（已被清理，不存在）**（原 run log "Environment info" 实证），而 dt2 现 editable 解析 **d2 0.1.3 @ 9eb4831**（WHU campaign 期切换）。若 augalign NWPU 臂按现状 dt2 裸启动，则与原 run 之间存在框架版本第二变量（defaults 面差 9 键已逐键定级：5 键 CondInst 不消费、WEIGHT_DECAY_BIAS 有效值相等、3 键 AUGALIGN 新键；但 d2 运行时本体差异未消除）。**处置**：G2/G3 启动必须显式锚 d2 0.6（`PYTHONPATH=/data2/wangcheng/detectron2-v0.6` + dt2 python）——已实测该组合下本臂 mapper 参数化、RSE([800],1333) 语义、WHU 默认三件套 seed 20261118 计数全部成立（1000/1000 尺寸正确、四态 245/261/247/247、默认参数复现 948/1003/1028/1021）；/data2 副本与原 /tmp 副本的 defaults 面等价性由 MaskDINO 臂出处交叉（0 键差）旁证。或经用户决策显式登记版本漂移并重基线。
- **S2(v2.1) 文档陈旧沿用**：mapper 模块 docstring 仍述 v1.x 五档抖动（v2.0 复审 S1 遗留；类 docstring 已在 7688f76 更新为"纯双翻转"）；建议随下次提交刷新（NWPU yaml 头注释已正确描述 v2.0+画布 800/1333）。
- **S3(v2.1)**：Ours 含插值退化抖动 vs 本臂无——v2.0 诚实条款按 v2.1 附则同样适用于 NWPU，论文口径照此。
- **S4(v2.1) 框架级偏差沿用**：polygon 无掩码 NEAREST 往返、PIL vs cv2 双线性核（v1.5 勘误已登记，NWPU 非方形下同构成立）。
- **S5(v2.1) 简报勘误**：任务简报"调度 90k/78000"之 90k 系 WHU 口径；NWPU 实际 19500/(13000,17340) 已对原 run 核实继承（§2）。

## 6. 结论

v2.1 提交恰为 mapper 画布参数化 + 2 个 NWPU yaml（+defaults 3 行），区间无夹带、注入分支逐字未动；WHU 回归三层逐位成立（结构/RNG 输出/分布计数复现 v2.0 记录），新键默认 [1024]/1024 且仅显式设置时生效；NWPU 深对比恰为 4 键（开关+双画布键+OUTPUT_DIR），调度 19500/(13000,17340) 逐键继承并对原 run 落盘核实；注册链 520/3178+130/743 可达、全非方形数据事实确立；RSE 800/1333 在非方形输入上解析语义精确、翻转逐位无损、四态≈0.25 双种子+家族交叉印证。唯一实质风险为 S1 环境锚定（发射前置条件，非本门否决项）。未发现阻断级问题。

VERDICT: PASS
