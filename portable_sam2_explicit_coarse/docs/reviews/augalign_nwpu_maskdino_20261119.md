# G1 独立审核报告：AUGALIGN-NWPU v2.1 / MaskDINO 臂（detectron2 v0.6 栈）

> 审核人：G1 独立子代理（重新审核轮；前一位审核员被系统 OOM 终止未留报告，本轮全部证据自行重跑，不采信实现者自述）
> 日期：2026-11-19　家族：AUGALIGN-WHU-20261118 → NWPU 扩展附则 v2.1　臂：MaskDINO（#11/12）
> 契约依据：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` v2.0 修订（纯双翻转）+ NWPU 附则 v2.1（maskdino 行 = RSE 回缩 1024，原 LSJ 名义分辨率、与 WHU 对齐臂同款；发射走 train_nwpu.py --accum 8，NWPUTrainer 继承 train_net 的 mapper elif 链）
> 参照方法论：`docs/reviews/augalign_whu_maskdino_20261118.md`（v1.x G1 + v2.0 复审）、`augalign_nwpu_yolo11_20261119.md`

## 0. 审核范围与仓库状态

- 被审仓库：`/home/wangcheng/project/MaskDINO`，对齐状态 commit **d7eb74b**（HEAD，工作树 clean）。`git show d7eb74b --stat` **恰 2 文件**：`configs/nwpu/maskdino_R50_nwpu.yaml`（原版入版，_BASE_ ../coco/instance-segmentation/maskdino_R50_bs16_50ep_3s.yaml）+ `configs/nwpu/maskdino_R50_nwpu_augalign.yaml`（新增，_BASE_ 原版）。**mapper/`train_net.py`/`maskdino/__init__.py` 区间 `git diff 06109da..d7eb74b` 为空**——v2.0 复审过的三件套与注入分支逐字未动，本臂零代码改动（附则 maskdino 行无需参数化：WHU/NWPU 画布同为 1024）。
- 前置 commit 1a1ff3d（G3 前固化）：train_whu.py/train_nwpu.py 入版 + Base-COCO d2 0.6 运行必需补丁（STEM_TYPE/RES5_MULTI_GRID 注释）——v1.x G1 登记项落实，两臂共用同一工作树零分叉。
- 环境：mdino（`/data2/wangcheng/envs/mdino`，d2 0.6 @ `/data2/wangcheng/detectron2-v0.6`，torch 1.13.1+cu117）——与原 NWPU run 同版本栈（原 run log "detectron2 0.6"，原路径 /tmp/detectron2-0.6 已清理，defaults 面等价性见 §2 出处交叉 0 键差）。**无 adet 臂的版本漂移问题**。
- 审计脚本：`/tmp/augalign_nwpu_v21/mdino_test_maskdino.py`（本臂单进程全项，33/33 PASS；真实数据用后 `del`+`gc`）。被审仓库零修改。

## 1. yaml 深对比（N_KEYS=267）

- 差异**恰为 2 键**：`INPUT.DATASET_MAPPER_NAME`（coco_instance_lsj→**coco_instance_augalign**）+ `OUTPUT_DIR`（augalign 新目录，不存在——G1 先于 G2 正常）。✔
- 调度逐键继承：`MAX_ITER=78000`、`STEPS=(69331,75111)`、`IMS_PER_BATCH=2`、`BASE_LR=1e-4`、`CHECKPOINT_PERIOD=EVAL_PERIOD=2600`、`DATASETS.TRAIN/TEST=(nwpu_train,nwpu_val)`、`FILTER_EMPTY_ANNOTATIONS=False`、`SEM_SEG_HEAD.NUM_CLASSES=10`、`WEIGHTS=R-50-torchvision.pkl`、`AMP=True`、`MIN_SIZE_TEST=800`、`MASK_FORMAT=polygon`（键惰性：父 mapper 内部 convert_coco_poly_to_mask 自栅格化，两臂同值）。✔
- **原 run 出处交叉（0 键差）**：原 run（2026-09-04）落盘 config.yaml vs 已入版原版 yaml（get_cfg+add_maskdino_config 合并 dump）**全等**——原版 yaml 即原 run 实跑配置的逐键复现（含 1a1ff3d 固化的 Base-COCO 补丁态）；同时旁证 /data2/wangcheng/detectron2-v0.6 与原 run 所用 /tmp 副本 defaults 面等价。✔

## 2. mapper（未改动自 v2.0，独立复证）

`build_augalign_tfm_gens()` / 实例 `COCOInstanceAugAlignDatasetMapper(cfg_nwpu_augalign, True).tfm_gens` 恰三件套：`RSE([1024],1024,choice)` + `RandomFlip(0.5,h)` + `RandomFlip(0.5,v)`（两枚独立实例、参数逐项断言）——"RSE 回缩 1024"与 WHU 对齐臂同款（附则逐字）。原始臂仍 `coco_instance_lsj`（M3）。from_config 覆盖机制（@configurable 动态按实例类型）v2.0 复审已证、代码未动。✔

## 3. NWPU 特查：发射链 + val 兼任 test

- **NWPUTrainer 继承链**：`NWPUTrainer(Trainer)` 仅覆写 `__init__`（vars 差集恰 `__init__` 等 dunders）；`build_train_loader.__func__ is train_net.Trainer.build_train_loader.__func__`（继承未覆写）→ `elif cfg.INPUT.DATASET_MAPPER_NAME == "coco_instance_augalign"` 分支（train_net.py L207-209，与 06109da 逐字同）可达。✔
- **功能实证**：`train_net.Trainer.build_train_loader(nwpu_augalign_cfg)`（NUM_WORKERS=0 测试内联）→ loader 装载链 `DataLoader→ToIterableDataset→MapDataset._map_func(partial)._obj` 内嵌实例 **isinstance=COCOInstanceAugAlignDatasetMapper**；产出 batch 2/2 含 `padding_mask` 键（augalign 系 mapper 独有，else 分支 d2 默认 DatasetMapper 不产——功能反证走的就是 augalign 分支）。✔
- **--accum 8**：train_nwpu.py argparse `--accum default=8`；AccumAMPTrainer 复用 `inner.data_loader`（loader 不重建，mapper 保持）；bs2×accum8=有效 16 与原 run 同构。✔
- **原 run 入口同一性**：原 run 驱动日志含 train_nwpu.py L73 独有 `Command Line Args:` print + `config_file='configs/nwpu/maskdino_R50_nwpu.yaml', opts=[], accum=8` + mdino env——原 run 即 train_nwpu.py --accum 8，与 augalign yaml 头注释指定的发射口径逐字一致。✔
- **val 兼任 test 不变**：`DATASETS.TEST=("nwpu_val",)` 两臂同值（深对比）、EVAL_PERIOD=2600 同值、NWPUTrainer 不覆写 test/build_test_loader（默认路径）、原 run 同入口同协议（run_maskdino_nwpu.sh test 模式 DATASETS.TEST=("nwpu_val",)）。✔
- 模型侧唯一消费点 `if 'detr' in self.data_loader`（maskdino.py L259）：两 mapper 名均不含 'detr' → 同走 prepare_targets，无第二行为变量。✔
- **注册链**：train_nwpu.register_nwpu()（register_coco_instances，try/except 幂等）→ nwpu_train **520**/nwpu_val **130** 实证加载；全非方形。✔

## 4. 合成分布 + 真实数据端到端（RSE 1024 非方形语义）

- **解析语义**：4 形状×5 次合成输出=解析式（shortest→1024，长边越界按 1024/max 回缩，int(x+0.5)）；**非方形输入最长边恒=1024**（触帽后 newh/neww=1024 精确整数）——"回缩 1024"语义实证；方形对照 (512,512)→(1024,1024)。✔
- 真实数据 8 真图过 mapper：尺寸 8/8=解析语义、实例数 8/8 无损、`padding_mask` 8/8 全 False（无 pad 区域；模型不消费该键，v1.x G1 结论沿用）、`gt_masks` 已张量化 (N,H,W)=(2,780,1024)（DN=seg 要求满足）。✔
- **翻转精确性**：翻转态输出=解析缩放后 np.flip 逐位相等（30/30）。✔
- **四态分布**：N=4000 双种子（AugInput 式，真实 NWPU 型非方形 (512,917) 输入）：seed 20261118 = **948/1003/1028/1021（与 WHU v2.0 三臂复测逐位一致，四栈交叉印证）**；seed 20261119 = 1000/1004/989/1007；各≈0.25；χ²(3df)=3.938/0.186 < 7.815（h/v 独立）。✔

## 5. 问题分级

**阻断级：无。**

非阻断（登记，不阻碍本门）：
- **S1(v2.1) 文档陈旧沿用**：mapper 模块 docstring 仍述 v1.x 五档抖动 + "padding_mask 全 1"措辞（v2.0 复审 S1 + v1.x 措辞项遗留，惰性无行为效应）；建议随下次提交刷新。
- **S2(v2.1) d2 副本路径登记**：原 run 锚 /tmp/detectron2-0.6（已清理），现 mdino 解析 /data2/wangcheng/detectron2-v0.6——defaults 面经出处交叉 0 键差旁证等价，发射沿用 mdino 环境即可（run_maskdino_nwpu.sh 即如此）；不同于 adet 臂的版本切换问题，无需处置。
- **S3(v2.1)**：Ours 重采样抖动不对称（v2.0 诚实条款 NWPU 同样适用）。
- **S4(v2.1) 画布口径知悉项**：NWPU 非方形下 RSE([1024],1024) 使**最长边恒 1024、短边<1024**（如 (582,914)→(652,1024)、(1028,1728)→(609,1024)），批内尺寸经 ImageList padding 补齐（size_divisibility=32）——与原 run LSJ 1024²名义分辨率的差异属"RSE 回缩"附则条款的既定语义（与 WHU 对齐臂同款、原 LSJ 名义 1024 依据），非违约；论文表述"双向翻转 + RSE 1024"时知悉短边可变。
- **S5(v2.1) 框架级偏差沿用**：polygon 无掩码 NEAREST 往返、PIL vs cv2 双线性核（v1.5 勘误登记）。
- **S6(v2.1) G2 提示**：augalign 无 "dataloaders" 日志差异可循，smoke 触发证据建议沿用 mapper 对象 dump/样本落盘（本报告 §2/§3 已给构建与功能实证）。

## 6. 结论

d7eb74b 恰为 2 个 yaml（区间无夹带，mapper/注入分支零改动）；深对比恰为 {INPUT.DATASET_MAPPER_NAME, OUTPUT_DIR}，调度 78000/(69331,75111) 逐键继承且与原 run 落盘 config **0 键差**（出处完全保全）；NWPUTrainer 继承链/elif 可达性经装载链内嵌实例与 padding_mask 功能双证；--accum 8 与原 run 入口逐字一致；val 兼任 test 协议不变；RSE 1024 非方形语义解析精确、翻转逐位无损、四态≈0.25 双种子并与全家族交叉印证；真实数据端到端（实例无损/padding_mask/gt 张量化）全部通过。未发现阻断级问题。

VERDICT: PASS
