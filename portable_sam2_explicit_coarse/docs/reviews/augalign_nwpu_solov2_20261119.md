# G1 独立审核报告：AUGALIGN-NWPU v2.1 / SOLOv2 臂（detectron2-AdelaiDet 栈）

> 审核人：G1 独立子代理（重新审核轮；前一位审核员被系统 OOM 终止未留报告，本轮全部证据自行重跑，不采信实现者自述；与 CondInst 臂共仓共 mapper，但按臂独立执行验证）
> 日期：2026-11-19　家族：AUGALIGN-WHU-20261118 → NWPU 扩展附则 v2.1　臂：SOLOv2（#10/12）
> 契约依据：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` v2.0 修订 + NWPU 附则 v2.1（condinst/solov2 行 = RSE shortest 800 / max 1333）
> 参照方法论：`docs/reviews/augalign_whu_solov2_20261118.md`（v1.x G1 + v2.0 复审）、`augalign_nwpu_yolo11_20261119.md`

## 0. 审核范围与仓库状态

- 被审仓库：`/home/wangcheng/project/AdelaiDet`，对齐状态 commit **7688f76**（HEAD，工作树 clean；v1.x G1 登记的 `M solov2.py` 空 GT 补丁等已由 692c5a6 固化入版）。
- 本臂被审文件：`adet/data/augalign_dataset_mapper.py` + `adet/config/defaults.py`（与 CondInst 共享，A/B 回归见 §1）、`configs/NWPU/solov2_R50_1x_nwpu.yaml`（原版入版，_BASE_ ../SOLOv2/Base-SOLOv2.yaml，显式 `RESNETS.DEPTH: 50`、`SOLOV2.NUM_CLASSES: 10`）、`configs/NWPU/solov2_R50_1x_nwpu_augalign.yaml`（新增）；`tools/train_net.py` 注入分支 `git diff 61e3c55..7688f76` 为空（v2.0 结论沿用）。
- 环境：dt2（d2 0.1.3 @ 9eb4831 开发副本）+ **d2 0.6 跨版本交叉**（S1）；环境锚定专项见 §2/S1。
- 审计脚本：`/tmp/augalign_nwpu_v21/{adet_test1_regression,adet_test2_cfgdiff,adet_test3_realdata}.py`（solov2 臂独立进程）。被审仓库零修改。
- 内存纪律：真实 NWPU 数据单臂单进程（condinst 进程退出后本臂再加载），`del`+`gc` 释放；合成优先。

## 1. mapper 参数化 WHU 回归（审后改动重点）

与 CondInst 臂同函数、同证据链，本臂独立复跑关键项：

- **结构逐位**：v2.0 快照 vs v2.1 默认构造逐 `__dict__` 相等（`RSE((1024,),1024,choice,interp=2)` + 两枚独立 RandomFlip(0.5) h/v）。✔
- **RNG 逐位**：同种子 A/B N=500 输出 `np.array_equal` 500/500。✔
- **分布逐位**：默认参数 seed 20261118 N=4000 → **948/1003/1028/1021（WHU v2.0 复审记录逐位复现）**，画布 4000/4000 恒 1024²。✔
- **新键默认/显式**：裸 get_cfg 默认 [1024]/1024；两个 WHU augalign yaml（含 solov2 的）未设新键（文本+merge 实证）；WHU solov2 cfg 构造 mapper=三件套 1024 逐位（**WHU 回归不变**）；`is_train=False` eval=RSE((800,800),1333) 原版同。✔
- **NWPU 生效**：solov2 NWPU augalign cfg → mapper 首段 `RSE((800,),1333,choice)`（本臂独立断言）。✔

## 2. NWPU yaml 深对比 + 出处交叉

- 深对比（N_KEYS=381）：差异**恰为 4 键** = `INPUT.AUGALIGN` + `INPUT.AUGALIGN_MIN_SIZE`（[1024]→[800]）+ `INPUT.AUGALIGN_MAX_SIZE`（1024→1333）+ `OUTPUT_DIR`（augalign 新目录，不存在——G1 先于 G2 正常）。✔
- 调度逐键继承并核实原 run：`MAX_ITER=19500`、`STEPS=(13000,17340)`、`IMS_PER_BATCH=8`、`BASE_LR=0.005`、`CHECKPOINT_PERIOD=EVAL_PERIOD=1000`、`MIN_SIZE_TRAIN=(640..800)/1333`、`DATASETS=(nwpu_train,nwpu_val)`、`FILTER_EMPTY_ANNOTATIONS=False`、`SOLOV2.NUM_CLASSES=10`、`WEIGHTS=R-50.pkl`、`MASK_FORMAT=bitmask`（Base-SOLOv2 继承）、`FCPOSE_ON=False`（elif 可达）、`CROP/IS_ROTATE=False` 两臂同值。原 run（2026-09-03 `tools/train_net.py` + opts OUTPUT_DIR）落盘 config 交叉：差 9 键全为 d2 defaults 面漂移（5 键 SOLOv2 不消费、WEIGHT_DECAY_BIAS 有效值相等 1e-4、3 键 AUGALIGN 新键）——**简报"90k/78000"勘误：NWPU 实际 19500**（详见 CondInst 臂报告 §2/S5）。✔（附条件，S1）

## 3. NWPU 特查

- **注册链**：`import adet.data` → builtin.py L69 → nwpu_builtin（692c5a6 入版）注册可达；本臂独立实证 train 520/3178、val 130/743、10 类、文件全在（空格路径）、**全 520 图非方形**（517 唯一尺寸）。✔
- **GT 消费（SOLOv2 特有）**：本臂 mapper 输出 `gt_masks=BitMasks`（bitmask 格式，8/8 真图）——polygon 纯几何变换后在回缩画布一次性栅格化，与原 run 同一函数路径；**NWPU train/val 零空标注图**（json 全量统计 0/520、0/130），v1.x G1 依赖的 solov2.py 空 GT 合成补丁在本数据集上不触发（补丁已入版，两臂共享，行为面无差）。✔
- elif 分支、val 兼任 test（TEST=("nwpu_val",) 两臂同值）、test loader 默认路径——同 CondInst 臂证据（注入代码逐字未动）。✔

## 4. 合成分布 + 真实数据端到端（solov2 臂 22/22 PASS）

- 非方形 RSE 800/1333：5 真实形状×5 次输出=解析语义（shortest 800 / 越界回缩 max 1333，int(x+0.5)）；触帽样本 (358,709)→(673,1333) 等；翻转态=缩放后 np.flip **逐位相等**（30/30）。✔
- 四态分布 N=4000 双种子：seed 20261118 = **948/1003/1028/1021**（与 WHU v2.0 三臂、本族 CondInst/MaskDINO 复测逐位一致——四栈交叉印证 RNG 消费序 choice(单档)+两枚 _rand_range 与画布参数无关）；seed 20261119 = 1000/1004/989/1007；χ²=3.938/0.186（独立）。✔
- 真实数据端到端 8 真图：尺寸 8/8 解析语义、实例数 8/8 无损、gt_boxes 画布内、BitMasks (N,H,W)。✔

## 5. 问题分级

**阻断级：无。**

非阻断（登记；S1 为 G2/G3 发射前置条件）：
- **S1(v2.1) 环境锚定（与 CondInst 臂共担）**：原 NWPU run 锚 d2 0.6 @/tmp（已清理），dt2 现解析 0.1.3@9eb4831；augalign 发射必须显式 `PYTHONPATH=/data2/wangcheng/detectron2-v0.6`（已跨版本实测本臂共享 mapper 全项成立：默认参数 seed 20261118 计数逐位复现、RSE([800],1333) 非方形 1000/1000 语义正确）或显式登记版本漂移。详见 CondInst 臂报告 §5-S1。
- **S2(v2.1)**：mapper 模块 docstring v1.x 残留（v2.0 S1 沿用）；solov2 NWPU yaml 头注释正确。
- **S3(v2.1)**：Ours 重采样抖动不对称（v2.0 诚实条款，NWPU 同样适用）。
- **S4(v2.1)**：vflip 栅格化边界约定（pycocotools 整数边界，v1.x G1 §2.3(d) 定量登记）与 polygon 无 NEAREST/PIL 核偏差在非方形画布上同构成立。
- **S5(v2.1)**：简报调度数字勘误（90k→实际 19500，已核实继承）。

## 6. 结论

v2.1 改动对本臂 = 原版 yaml 入版 + augalign yaml（4 键差恰为预期）+ 共享 mapper 参数化（WHU 回归三层逐位成立、新键默认且显式生效、solov2 NWPU 臂 RSE([800],1333) 独立实证）；调度 19500/(13000,17340) 对原 run 落盘逐键核实；注册链与数据事实（520/3178、130/743、全非方形、零空标注）确立；GT 消费 BitMasks 单次栅格化与原 run 同机器；四态分布双种子≈0.25 且与全家族交叉印证。S1 环境锚定为发射前置条件而非本门否决项。未发现阻断级问题。

VERDICT: PASS
