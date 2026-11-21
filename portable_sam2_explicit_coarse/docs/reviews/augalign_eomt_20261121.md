# G1 独立审核报告：AUGALIGN v2.3 / EOMT 两臂（WHU/NWPU）

> **终态（R2，2026-11-21，eomt@`0dfcea2`）：双臂 VERDICT: PASS（附发射前登记条件，见 §R2.2）**。历程：R0 FAIL（H1-H4+数据阻断）→ R1 FAIL（H5）→ R2 PASS。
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

1. 【R1 勘误 2026-11-21：本条 R0 表述有误，更正如下】**val 通路无任何增强**：COCOInstance.setup 仅给 train_dataset 传 `transforms=`，val_dataset 不传（transforms=None）——EOMT 官方 val 以**原生分辨率原始图**出数，eval_step 内部按需 resize+pad 推理并回投原生尺寸。R0 误称"官方 val 带随机 LSJ+翻转评测"，作废；对齐臂 val 同样为原始 val（无翻转、无 resize），与官方逐位同构，协议干净。仍成立的登记项：**无 ModelCheckpoint 配置**（trainer_defaults 仅 ModelSummary+LRMonitor → 默认仅存最近 epoch，选模=末 epoch 模型），属 EOMT 官方选模口径。
2. hparams 残留 `scale_range`（§2）；S1 box 死代码缺陷（§1.3）。
3. `seed_everything_default=0`（main.py）——种子有源，smoke 可复现。

---

# R1 复审（2026-11-21 晚，eomt@`0a4b81f`；R0 报告 §1-§5 的语义/子类/数据结论继续有效，本段为增量复审）

> 触发：实现者按 R0 修复清单提交 `0a4b81f`（两 yaml 硬错修正 + tools/build_coco_eomt.py 数据桥 + 双数据集 zip 已生成），并确认 S1/S2/S3 按"上游固有行为"接受。R1 全部证据自行重跑。
> R0 结论存档：双臂 VERDICT: FAIL（H1-H4 硬错 + 数据路径阻断；本段取代 R0 §6 原结论，R0 修复清单 ①-⑥ 中 ①②④⑤ 已验证落实，③ 落实不当产生 H5，⑥ 未处理）。

## R1.1 四项修复逐一独立验证

| R0 编号 | 修复内容 | R1 独立验证 | 结果 |
|---|---|---|---|
| H1 | `architecture: dinov2_vitb14_reg` → `backbone_name: vit_base_patch14_reg4_dinov2` | git diff 核对 + `main.py fit --print_config` 双臂干跑 exit 0 + timm 1.0.15 实建（40×40 网格，timm checkpoint_filter_fn 会 bicubic 重采样 patch 权重 14→16，与官方 640 配方同模式） | **通过** |
| H2 | `decoder.num_blocks: [6,6]` → 顶层 `num_blocks: 6` | 干跑解析通过；EoMT(ViT-B, 12 blocks) 构造合法（attn_mask_probs=6、metrics=7、configure_optimizers 的 l2_blocks=6..11） | **通过**（数值偏差见 R1.4） |
| H3 | 补 `attn_mask_annealing_enabled: True` | **发现新硬错 H5：只开旗标未给步表**（`start/end_steps` 解析为 null），首训 batch 末必崩（见 R1.2） | **不通过** |
| H4 | NWPU path 双引号包裹 | yaml.safe_load repr 无反斜杠，路径串正确 | **通过** |

## R1.2 新硬错 H5（双臂）：退火旗标 True + 步表 null → 首个训练 batch 末 TypeError

- 解析实证（WHU 干跑 --print_config）：`attn_mask_annealing_enabled: true` + `attn_mask_annealing_start_steps: null` + `attn_mask_annealing_end_steps: null`；
- 崩溃路径（training/lightning_module.py `on_train_batch_end`，无 null 守卫）：`if self.attn_mask_annealing_enabled: for i in range(6): ... self.attn_mask_annealing_start_steps[i]` → 以真实 `MaskClassificationInstance` 类 + 6-block mock 网络实证：`TypeError: 'NoneType' object is not subscriptable`；即便绕过索引，`mask_annealing(None, 0, 1)` 亦 `TypeError: '<' not supported between instances of 'int' and 'NoneType'`；给 6 元步表后同路径正常（`mask_annealing(10,25,50)=0.655`）。官方仓惯例佐证：官方两份 COCO config 凡 enabled 必附等长步表（instance-L 4 段=其 num_blocks 4）；
- **修复要求**（二选一，且须登记）：(a) 补 6 元 `attn_mask_annealing_start_steps`/`end_steps`，步数按各臂实际 total steps 换算（WHU≈2604/bs4=651 步/ep×12ep≈7812；NWPU=130 步/ep×12ep=1560；官方 COCO 的 14782..73910 步表对本数据量无意义不可照抄）；或 (b) 回 `enabled: false` 并登记"偏离官方 instance 配方"。

## R1.3 数据桥验证（双臂，实测全绿——R0 §4.4 阻断解除）

`tools/build_coco_eomt.py` 产物逐项核验 + `COCOInstanceAugAlign.setup()` 端到端实跑（zip 成员名/file_name/解码/长度/真实翻转分布）：

| 项 | WHU | NWPU |
|---|---|---|
| train2017.zip | 2943 成员 `train2017/*.jpg`（TIF→JPG q95 重编码，解码 RGB 1024² 实证） | 650 成员（positive set 全量打入，Dataset 按 json 过滤，无害） |
| val2017.zip | 627 成员 `val2017/*.jpg` | 650 成员（同上，有效 130） |
| annotations_trainval2017.zip | `annotations/instances_{train,val}2017.json`，2943/143252 + 627/15926，file_name 全 .jpg，iscrowd 字段在，cats={1} | 同构，520/3178 + 130/743，cats={1..10}（正确取用 NWPU_instances_* 520/130，未误用 454/196 那套） |
| setup() 有效长度 | train=2604 / val=490（= 2943−339 / 627−137，S2 空图丢弃，与登记一致） | train=520 / val=130 |
| train[0,1,-1] __getitem__ | 3×640×640 uint8、bool 掩码 640²、labels∈[0,1)、实例全存活、is_crowd 全 0 | 同构，labels∈[0,10) |
| val[0,-1] __getitem__ | 原生 1024² 原始图（上游 val 无 transforms，见 §5.1 勘误），img/掩码尺寸逐对一致 | 原生尺寸，逐对一致 |
| 真实数据翻转分布（400 抽，4 参照逐位分类） | {none:91, h:93, v:107, hv:109} ≈ 均匀 | {none:95, h:105, v:102, hv:98} ≈ 均匀 |

附注：timm 权重源可达性已验（HF hub 302→CDN 正常），G2 smoke 首跑将下载 vit_base_patch14_reg4_dinov2.lvd142m。

## R1.4 遗留软偏差（不挡实例化，但按 G1"其余键集 diff 恰为预期"须在发射前登记/决断）

1. `num_q: 100` vs 官方 COCO instance 配方 200；
2. `num_blocks: 6`（ViT-B）——仓内官方 dinov2 config 无此取值（B 系 panoptic=3，L 系 instance=默认 4）；R0 的"[6,6]"被展平为 6，语义来源不明；
3. `batch_size: 4`（无 accumulate）vs 官方默认 16——有效 batch 差 4×；
4. `check_val_every_n_epoch: 1` vs 官方 2；
5. H5 修复方案本身（步表值或改 false）需随修复一并登记。

## R1.5 结论

四项修复中 H1/H2/H4 通过；数据桥双臂全绿（R0 阻断项解除，端到端数据链含真实翻转分布实测通过）；但 H3 的实施引入**新硬错 H5**（退火旗标 True + 步表 null，双臂首训 batch 末必崩，双路径 TypeError 实证），G2 smoke 将在第 1 步即失败。此外 R1.4 五项软偏差仍未登记。维持双臂不过门；H5 修复（一行步表或改 false + 登记）+ R1.4 登记后，仅须对改动点做增量 R2 复核（R1 已验证部分不再重跑）。

### R1.5.1 WHU 臂

R1.1 H1/H2 通过、数据链端到端全绿（2604/490、640 画布+双翻转实测、val 原生）；唯 H5（退火 null 步表首崩）阻断，R1.4 偏差未登记。不同意进入 G2 smoke。

R1 判定（存档，已被 R2 取代）：FAIL

### R1.5.2 NWPU 臂

R1.1 H1/H2/H4 通过、数据链端到端全绿（520/130、标注/图片/翻转实测）；同样被 H5 阻断，R1.4 偏差未登记。不同意进入 G2 smoke。

R1 判定（存档，已被 R2 取代）：FAIL

---

# R2 复核（2026-11-21 晚，eomt@`0dfcea2`；单点增量复核，R1 已验证部分不重跑）

> 触发：实现者按 R1 §R1.2 方案 (b) 修复 H5——`attn_mask_annealing_enabled` 改 False，偏离官方配方以 yaml 注释登记（"annealing 为训练优化细节非架构特性，官方步表不可照抄需自行换算"）。
> diff 核验：`git diff 0a4b81f 0dfcea2` 仅两 yaml 各 +/-（True→False + 2 行注释），无其他文件改动。

## R2.1 H5 修复验证（通过）

1. **解析**：双臂 `main.py fit --print_config` 干跑 exit 0，解析值 `attn_mask_annealing_enabled: false`、步表 null；
2. **崩溃路径关闭**：步表全仓唯一消费点 training/lightning_module.py L221/L223，位于 `on_train_batch_end` 的 `if self.attn_mask_annealing_enabled:` 守卫内（含 attn_mask_prob 日志同守卫）——flag=False 时步表 null 永不被触碰，H5 崩溃路径消除；
3. **行为语义知悉登记**：flag=False 时 `attn_mask_probs` buffer 恒为全 1 → 6 个解码块的 masked attention 自 step 0 起全程满开（"always-on"，无退火）——与官方 instance 配方（训练中退火至关）不同，属已登记偏离（yaml 注释在案）；该配置合法且确定性强；
4. **登记质量**：注释同时说明了关闭理由与官方步表不可照抄的原因，登记要素完备。

## R2.2 结论

R0/R1 全部硬错（H1/H2/H4/H5）与数据阻断均已修复并独立验证；AugAlignTransforms 纯双翻转语义（R0 §1）、子类接线（R0 §2）、数据桥端到端链（R1.3）证据链完整有效。**双臂通过 G1 复核门，同意进入 v2.3 G2 smoke 门**（smoke 建议：短训实证双翻转实际触发 + 损失有限 + exit 0；首跑将自动下载 DINOv2 ViT-B 权重，源可达性已验）。

**附条件（沿袭 R1.4，发射前须完成，不阻断 G2）**：num_q=100（官方 instance 200）、num_blocks=6（官方 dinov2 无此值）、batch_size=4 无累积（官方 16）、check_val_every_n_epoch=1（官方 2）共 4 项方法配方选择 + annealing=False 偏离，须在 EXP 登记表/发射申请中一并明示，保证论文口径可追溯。

### R2.2.1 WHU 臂（eomt@0dfcea2 终态）

H1/H2/H4/H5 全修复、数据桥 2604/490 端到端实测通过、增强语义合格、退火偏离已登记；R2.2 附条件为发射前义务。同意进入 G2 smoke。

VERDICT: PASS

### R2.2.2 NWPU 臂（eomt@0dfcea2 终态）

H1/H2/H4/H5 全修复、数据桥 520/130 端到端实测通过、增强语义合格、路径/引号/退火偏离均登记；R2.2 附条件为发射前义务。同意进入 G2 smoke。

VERDICT: PASS
