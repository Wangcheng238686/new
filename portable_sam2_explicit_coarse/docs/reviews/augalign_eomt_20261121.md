# G1 独立审核报告：AUGALIGN v2.3 / EOMT 两臂（WHU/NWPU）

> 审核人：G1 独立子代理（独立于实现者；全部证据自行重跑，未采信实现者自验）
> 日期：2026-11-21　被审仓：/home/wangcheng/project/eomt @ `2babfa9`（CVPR25 Highlight 官方仓 clone，官方上游 HEAD=`aa017c3`；被审提交 `2babfa9` 仅新增 3 个文件、+116 行，`git diff aa017c3 2babfa9 --stat` 证实零触碰上游任何已有文件）
> 契约依据：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md` v2.0（纯双翻转 C4'：画布→hflip 0.5→vflip 0.5）+ v2.1 NWPU 附则 + **v2.3 扩展节**（EOMT：固定 (640,640) 或 (1280,1280) + 双翻转；逐臂独立审核→smoke→EXP 发号）
> 环境实测：eomt @ `/data2/wangcheng/envs/eomt/bin/python`（py3.11 + torch 2.7.0+cu126 + lightning 2.5.1.post0 + torchvision 0.22.0 + timm 1.0.15）
> 审核工具（均 /tmp，未改被审仓一个字节）：`/tmp/eomt_audit/test_augalign_transforms.py`（翻转语义全套）、骰子独立性脚本、`main.py fit --print_config` 干跑（含 /tmp 渐进修复副本 fix1/2/3.yaml）、`COCOInstanceAugAlign.setup()` 实跑、timm 架构名直测、数据 json 逐字段核查

## 0. 审核范围

- `datasets/coco_instance_augalign.py`（AugAlignTransforms 纯双翻转 + COCOInstanceAugAlign 子类）
- `configs/dinov2/whu/eomt_augalign_whu.yaml`、`configs/dinov2/nwpu/eomt_augalign_nwpu.yaml`
- 数据路径可达性 + EOMT 专属数据格式差距评估（重点）

---

## 1. AugAlignTransforms 纯双翻转语义审计（实测全绿；1 项潜在缺陷登记为非阻断）

对照原 `datasets/transforms.py` 的 `Transforms` 类逐项确认，并在 eomt 环境实测（种子独立于实现者）：

### 1.1 LSJ/光度完整移除（要求 1 后半）

原 Transforms 管线 = color_jitter → RandomHorizontalFlip → **ScaleJitter** → pad → **RandomCrop** → 空掩码重试。新模块不含任何 `T.ScaleJitter` / `T.RandomCrop` / `F.adjust_*` / `pad` 引用（文件全文核验 + import 仅有 torch/F/COCOInstance）——**LSJ（ScaleJitter+pad+RandomCrop）与 ColorJitter 完整移除，C5 禁用清单满足**。保留的仅有固定 resize + 双翻转。

### 1.2 语义正确性实测（全绿）

| # | 项目 | 方法与结果 |
|---|---|---|
| T1 | 顺序=固定 resize→hflip→vflip（C6/C1） | 双骰 mock 为 (0.9,0.9) 时输出与 `F.resize(img,[640,640])` **逐位相等**（torch.equal）；翻转在 resize 后进行 |
| T1b | 掩码重采样核 | 输出掩码与显式 `InterpolationMode.NEAREST` 结果逐位相等、值域 {0,1}、dtype 保持 bool（tv_tensors.Mask 的 v2 默认即 NEAREST）；图像为双线性+antialias（uint8 默认）——与 Ours 的"图像 INTER_LINEAR/掩码 NEAREST"惯例一致 |
| T2 | box 翻转公式 | 同尺寸空间（画布=输入=640）下 hflip 公式 `[w-x2, y1, w-x1, y2]` 与 **torchvision 官方 RandomHorizontalFlip 公式逐位一致**，与翻转后掩码 bbox 的 IoU>0.97；vflip `[x1, h-y2, x2, h-y1]`（预注册笔误"h-y3/h-y1"应为 h-y2/h-y1）同样正确；h→v 复合 = 180° 旋转，逐位成立 |
| T3 | 两枚独立骰子 | 20000 次真实 RNG、按 4 个标准参照逐位分类：P(h)=0.4965、P(v)=0.4984、四格 {hh:4972, hv:4959, vv:4995, nhnv:5074}，卡方(1)=0.42 < 3.84——**独立且均匀**；两次独立 `torch.rand(1).item()` 无共享状态 |
| T2b/T2c | 掩码同步 | 所有翻转分支下 `masks` 与 `image` 同 dim 同步翻转（torch.equal 级）；labels/is_crowd 透传不动 |
| T4 | 非方形 NWPU 图 | 914×582 → 固定 640×640（keep_ratio=False 语义）实测通过，小目标（60×60px）NEAREST 缩放后存活 |

### 1.3 潜在缺陷 S1（登记，非阻断）：box 分支不做 resize

`forward` 的固定 resize 段只变换 image 与 masks，**不缩放 boxes**；随后翻转却用 resize 后的 w/h。实测：1024 空间 box [200,100,600,400] 经 640 画布 hflip 后得 [40,100,440,400]，而掩码 bbox 为 [265,63,515,250]——box 分支端到端语义错误。**现实影响=零**：EOMT `Dataset.__getitem__` 构造的 target 仅含 {masks, labels, is_crowd}（datasets/dataset.py L210-214），`MaskClassificationLoss`（Mask2Former 匹配器）从掩码内部派生框——`"boxes" in target` 恒 False，整段为死代码。判定：非阻断；建议修复时二选一（resize 段同步 `F.resize` boxes，或整段删除以防未来误用）。

### 1.4 与原管线的行为差异清单（均为预期或无差异）

- 原 `is_crowd` 过滤（Transforms.forward 首行 `_filter(~is_crowd)`）在新模块缺失——本 campaign 数据 WHU/NWPU 全部标注 iscrowd=0（json 逐条核查，见 §4.3），**无行为差异**；若未来引入 crowd 标注会混入训练，登记知悉；
- 原空掩码重试（RandomCrop 后 masks 全空则递归重抽）：固定 resize 不丢弃实例，无对应需求；
- 目标 dict 原位变更（rebind target["masks"]/["boxes"]）：DataLoader 每 `__getitem__` 新建 target，无跨样本污染。

**结论：AugAlignTransforms 本体语义合格（S1 为死代码缺陷，非阻断）。**

---

## 2. COCOInstanceAugAlign 子类审计（要求 2，通过）

- `kwargs.pop('scale_range', None)` 后 `super().__init__` 不再传 LSJ 参数——实测传入 `scale_range=(0.1,2.0)` 被拦截，父类以签名默认值构建（无害，随即被覆盖）；
- `self.transforms = AugAlignTransforms(img_size=self.img_size)` 覆盖生效——实测 `isinstance(dm.transforms, AugAlignTransforms)` 为 True、`img_size=(640,640)` 正确（setup() 引用 `self.transforms`，时序上 setup 晚于 __init__，覆盖必然先于任何数据访问）；
- 残留项（登记，非阻断）：`save_hyperparameters()` 在父类执行时按父类签名记录了 `scale_range=(0.1,2.0)`、`color_jitter_enabled=False` 的签名默认值（我们 pop 的是传入值）——hparams 中存在不再被消费的 LSJ 字段，仅影响 checkpoint 的 hparams 快照可读性，不影响行为。

---

## 3. yaml 审计（要求 3）：双臂各 3 项硬错 + NWPU 第 4 项——配置无法实例化

`main.py fit --config <yaml> --print_config` 实跑（解析即失败，无需 GPU/数据）：

| # | 缺陷 | 证据 | 定性 |
|---|---|---|---|
| H1 | encoder `init_args: {architecture: dinov2_vitb14_reg}`——`models/vit.py` `ViT.__init__` 签名仅 `(img_size, patch_size=16, backbone_name='vit_large_patch14_reg4_dinov2', ckpt_path)`，**无 `architecture` 参数**；且 `dinov2_vitb14_reg` 是 torchvision 命名，timm 1.0.15 直测 `RuntimeError: Unknown model`。正确写法 `backbone_name: vit_base_patch14_reg4_dinov2`（timm 名，实测可建，40×40 网格；timm checkpoint_filter_fn 会 bicubic 重采样 14→16 patch 权重，官方 640 配方即此模式） | WHU 干跑报 `error: Validation failed: Key 'architecture' is not expected` | **双臂硬错** |
| H2 | network `init_args: {decoder: {num_blocks: [6,6]}}`——`models/eomt.py` `EoMT.__init__` 签名仅 `(encoder, num_classes, num_q, num_blocks=4, masked_attn_enabled)`，**无 `decoder` 参数**；且 num_blocks 须为 int（`torch.ones(num_blocks)`、`attn_mask_probs[i-...]` 索引），`[6,6]` 即使展平到顶层也会构造出 6×6 概率矩阵并在索引处崩溃。"[6,6]"疑似从他法 decoder 层数误植。渐进修副本实测：修掉 H1 后下一错即 `Key 'decoder.num_blocks' is not expected` | 同上 | **双臂硬错** |
| H3 | `model.init_args` 缺 `attn_mask_annealing_enabled`（官方 COCO instance 配方显式开启，含 4 段退火步表）——jsonargparse 解析为 **null**（不报错但静默禁用掩码注意力退火，官方实例配方下为 True），行为副作用且未登记 | fix2 干跑 `--print_config`：`attn_mask_annealing_enabled: null` | **双臂硬错**（静默行为偏差；与 H1/H2 不同，此项不挡解析但挡"其余键集 diff 恰为预期"） |
| H4 | NWPU `path: /data1/wangcheng/dataset/NWPU\ VHR-10\ dataset/coco_eomt`——**YAML plain scalar 不认 `\ ` 转义**，解析值含字面反斜杠（yaml.safe_load 实测 repr `'/data1/wangcheng/dataset/NWPU\\ VHR-10\\ dataset/coco_eomt'`），该路径永不可达。应加引号：`path: "/data1/wangcheng/dataset/NWPU VHR-10 dataset/coco_eomt"` | yaml 解析实测 | **NWPU 臂硬错** |

正确的键（实测通过项）：`model.class_path=training.mask_classification_instance.MaskClassificationInstance` ✓；`network.class_path=models.eomt.EoMT` ✓；`encoder.class_path=models.vit.ViT` ✓；`data.class_path=datasets.coco_instance_augalign.COCOInstanceAugAlign` ✓；`img_size:[640,640]` 符 v2.3"EOMT 固定 640"且经 main.py link_arguments 自动注入 model/network/encoder（640/16=40 整除网格）✓；`num_classes` 1/10 与 WHU(单类 cat_id=1→连续 0)/NWPU(cat_id 1-10→0-9，EOMT 硬编码 CLASS_MAPPING 覆盖 1-10) 匹配 ✓；`max_epochs: 12` 同官方 COCO 配方 ✓；TensorBoardLogger 替代官方 WandbLogger 属环境适配，合理 ✓。

**登记的软性偏差（修硬错后仍需用户/治理表态）**：
- `num_q: 100` vs 官方 COCO instance 配方 `num_q: 200`；
- `batch_size: 4`（trainer 无 accumulate 配置）vs 官方默认 16——有效 batch 差 4 倍；
- `check_val_every_n_epoch: 1` vs 官方 2；
- H3 的退火缺失（官方 True+步表）。
EOMT 属新基线（无原 WHU/NWPU run），"原 config 逐键不变"的参照只能取官方 COCO instance 配方——上述偏差无一在预注册或提交说明中登记。

---

## 4. 数据路径可达性与 EOMT 专属格式差距（要求 4/5，重点）——**双臂阻断**

### 4.1 路径不可达（实测）

`COCOInstanceAugAlign.setup()`（继承自 COCOInstance，未覆写）实跑：
- WHU：`FileNotFoundError: .../WHU/coco_eomt/train2017.zip`（目录本身不存在）；
- NWPU：同（目录不存在），且 yaml 写法还有 H4 的反斜杠问题。

### 4.2 EOMT 期望的目录格式（读 datasets/coco_instance.py L155-178 + dataset.py 逐一确认）

EOMT **不读散装目录**，硬编码期望 COCO-2017 命名的三个 zip：

```
<path>/train2017.zip               # 内部成员 ./train2017/*.jpg（img_suffix='.jpg' 逐成员过滤）
<path>/val2017.zip                 # 内部成员 ./val2017/*.jpg
<path>/annotations_trainval2017.zip # 内部 ./annotations/instances_train2017.json + ./annotations/instances_val2017.json
```

匹配规则：zip 成员 basename 必须与 json `file_name` **逐字符相等**（`img_path.name not in self.labels_by_id` 则丢弃）；标注缺 `iscrowd` 字段会 KeyError；`category_id` 不在硬编码 80 类 CLASS_MAPPING 的标注被静默丢弃；无标注的图片整张丢弃（`if not self.labels_by_id[img_path.name]: continue`）。

### 4.3 我们的 2.4 格式与 EOMT 格式的逐项差距（json 全量核查）

| 项 | WHU（/data1/wangcheng/dataset/WHU） | NWPU（/data1/wangcheng/dataset/NWPU VHR-10 dataset） | 差距定性 |
|---|---|---|---|
| 标注 json | `2.4 annotation/annotation/{train,validation,test}.json`，2943/627/2220 | `coco_split/NWPU_instances_{train,val}.json`，**520/130**（另有一套 `instances_*.json` 454/196 是**另一划分，勿用**） | 文件名/位置需桥接；划分数字与预注册一致 ✓ |
| 图片 | `2.1 train/train/*.TIF`（2943）、`2.3 valid/validation/*.TIF`（627）、`2.2 test/test/*.TIF`（2220），RGB 1024² | `positive image set/*.jpg`（650，train 520 个 file_name 全部命中） | WHU 为 **.TIF**：EOMT 过滤器只认 `.jpg`，且 file_name 与成员名必须一致 |
| json 字段 | iscrowd 全 0 且字段存在 ✓；category_id={1} ✓（映射→0∈num_classes=1）；segmentation 全为多边形 list、无空 seg ✓ | iscrowd 全 0 ✓；category_id={1..10} ✓（映射→0..9）；全多边形、无空 seg ✓ | 兼容，无需改字段 |
| 空标注图 | train 339/2943、valid 137/627 **无任何标注** | 0 | **协议差异见 S2** |

### 4.4 差距结论与登记

- **阻断（BLOCKING，双臂）**：`coco_eomt` 目录与三 zip 不存在；且 2.4 散装目录格式 ≠ EOMT zip 格式。未桥接前 setup() 即 FileNotFoundError，G2 smoke 无法进行。
- **桥接方案（可行，无需改被审仓任何代码）**：写独立转换脚本（放治理仓 scripts/，与既往桥接同例）——(a) WHU：TIF 读取→RGB 重编码 .jpg（或改名+PIL 内容嗅探亦可工作，但真重编码更稳妥），json `file_name` 同步改 .jpg；(b) 按上表命名打三个 zip（train2017/val2017/annotations_trainval2017，内部路径逐字符对齐）；(c) NWPU 用 `NWPU_instances_*`（520/130）而非 `instances_*`；(d) WHU val→val2017、campaign val=627 全量。纯机械转换、有损环节仅 WHU TIF→jpg 一次重编码（与其他 mmdet/d2 系基线同性质，如需可再查既往各臂对 WHU TIF 的处理口径保持一致）。
- **S2 协议差异登记（阻断性：非阻断，但必须写入协议知悉）**：EOMT 管线**整张丢弃无标注图**——WHU 有效训练集 2943→2604、**有效 val 627→490**（NWPU 无此问题）。val 丢 137 张纯背景图会减轻 FP 压力，使 EOMT 的 val/test 指标与其他在完整 627 上评测的基线**不可严格同口径比较**。属 EOMT 官方管线固有行为（其 COCO 管线同样丢空图），"选模机制与官方一致"原则下予以保留并登记；论文表口径建议注明。
- **S3 开放项（非本审范围，登记）**：EOMT setup 只有 train/val 两个数据集，**无 test 通路**；NWPU val 兼任 test（v2.1 附则，自洽），WHU test 2220 的终评需另建独立评测 harness（pycocotools 对原 json），发射前须补。

---

## 5. 其他发现（登记）

1. **官方 val 即带随机增强的怪癖**：COCOInstance.setup 将**同一 transforms 对象**同时挂给 train/val Dataset，EOMT 官方 val 本来就在随机 LSJ+翻转下评测；对齐臂 val 相应变为随机双翻转（图像与掩码一致翻转，指标仍自洽）。属上游设计、对齐臂忠实继承，非新引入副作用；连同"无 ModelCheckpoint 配置（trainer_defaults 仅 ModelSummary+LRMonitor → 默认仅存最近 epoch，选模=末 epoch 模型）"一并登记为 EOMT 官方选模口径。
2. hparams 残留 `scale_range`（§2）；S1 box 死代码缺陷（§1.3）。
3. `seed_everything_default=0`（main.py）——种子有源，smoke 可复现。

---

## 6. 结论

AugAlignTransforms 纯双翻转语义本体合格（LSJ/光度完整移除、顺序符合 C6、双骰独立均匀、翻转公式与 torchvision 逐位一致、掩码同步、S1 死代码缺陷登记为非阻断）；COCOInstanceAugAlign 子类接线正确。但**两份 yaml 均无法通过 LightningCLI 解析**（H1 架构键名错误 + H2 decoder 键不存在 + H3 退火静默禁用；NWPU 另有 H4 反斜杠路径），**数据路径双臂不可达且 EOMT 专属 zip 格式未桥接（阻断）**，另有 4 项未登记的与官方配方的偏差。按 G1 门"其余键集 diff 恰为预期 + 无行为副作用"标准，两臂均不过。修复清单：① `architecture: dinov2_vitb14_reg` → `backbone_name: vit_base_patch14_reg4_dinov2`；② 删 `decoder:` 块（如需 EoMT 解码深度用顶层 int `num_blocks`，官方 instance 配方用默认 4）；③ 补 `attn_mask_annealing_enabled` 决策（默认建议 True + 按步数重算的步表）；④ NWPU path 加引号；⑤ 建 `coco_eomt` 三 zip 桥接（含 WHU TIF→jpg + file_name 同步改写，NWPU 取 NWPU_instances_* 520/130）；⑥ num_q/batch_size/check_val/退火 4 项偏差登记或回归官方值。修复后需重审（本报告作废于 H1-H4 修复点，§1/§2 结论可沿用）。

### 6.1 WHU 臂（configs/dinov2/whu/eomt_augalign_whu.yaml + coco_eomt/WHU 数据链）

增强模块语义合格；但 H1/H2/H3 三项硬错使配置无法实例化，数据路径不可达且 zip 桥接未建（阻断），WHU 另有空标注图丢弃的评测口径差异（S2）。不同意进入 G2 smoke。

VERDICT: FAIL

### 6.2 NWPU 臂（configs/dinov2/nwpu/eomt_augalign_nwpu.yaml + coco_eomt/NWPU 数据链）

增强模块语义合格；但 H1/H2/H3 + H4（反斜杠路径）四项硬错使配置无法实例化，数据路径不可达且 zip 桥接未建（阻断）；NWPU 无空标注图问题（S2 不适用），S3 test 通路与 WHU 同。不同意进入 G2 smoke。

VERDICT: FAIL
