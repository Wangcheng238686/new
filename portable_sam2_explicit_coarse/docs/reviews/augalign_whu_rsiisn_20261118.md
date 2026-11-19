# G1 独立审核报告：RSIISN (Swin-T Cascade) 增强对齐臂（AUGALIGN-WHU-20261118 #8）

- 审核日期：2026-11-18　审核人：G1 独立审核员（ZCode 子代理，与实现者无关联）
- 审核对象仓库：`/home/wangcheng/project/RSIISN`，对齐 commit **bbc2aa0**（`git rev-parse HEAD` = bbc2aa0fd7af1a9eea4c1f656a3303a1235925d6）
- 待审文件：
  - 原 config（不动）：`/home/wangcheng/project/RSIISN/configs/whu1024/rsiisn_cascade_swinT_whu1024.py`
  - 对齐 config：`/home/wangcheng/project/RSIISN/configs/whu1024/rsiisn_cascade_swinT_whu1024_augalign.py`
  - 自定义变换：`/home/wangcheng/project/RSIISN/rsiisn_augalign.py`（含 `AugAlignVFlip`）
- 预注册契约：`docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md`（v1.1/v1.2/v1.3，C1-C6）
- 环境（实测）：`/data2/wangcheng/envs/mm2/bin/python`，Python 3.9.25，**mmcv 1.4.8**，mmdet 2.23.0，torch 1.13.1+cu117
  （注：原 config 头注释写 "mmcv-full1.7.2"，实际为 1.4.8——仅注释口径，原 config 不修改，登记为 N6）
- 审核方式：全部结论独立验证——直接读 mm2 环境 site-packages 源码 + 在仓根用 mm2 python 实测（命令与输出逐项附下）。审核脚本位于 `/tmp/augalign_review/`（探针 `file_probe_config.py`、`probe_fromfile.py`、`cfg_diff.py`、`synth_test.py`、`mask_check.py`），未修改被审仓库任何文件。

## 0. 审核范围外登记（按指令登记即可）

- 仓内未提交历史改动 `cascade-swin/code/coco.py`（`git diff` 共 1 文件 +2/-1：官方补丁硬编码作者路径 `/home/zwc/...` 改为形参 `jsonfile_prefix`）。经核对 site-packages `mmdet/datasets/coco.py` L340 已含同义修复（"官方补丁硬编码作者路径(zwc)已移除"），该仓内文件是源码镜像，**不影响训练/评测路径，与本对齐臂无关**，维持未提交状态登记。
- 未跟踪文件：`__pycache__/`（审核运行产生前已存在）、`configs/nwpu/`（另一数据集臂，非本审范围）。
- commit bbc2aa0 内容（`git show --stat`）：仅 3 个新文件（原 config 357 行入库 + 对齐 config 54 行 + 变换模块 45 行），符合"原 config 不修改、对齐版新增"的 §5 纪律。

## 1. mmdet2 双 RandomFlip 陷阱与 AugAlignVFlip 审核 —— **机制属实，修复正确**

**陷阱机制（源码实证，`/data2/wangcheng/envs/mm2/lib/python3.9/site-packages/mmdet/datasets/pipelines/transforms.py`）**：
`RandomFlip.__call__` L435 `if 'flip' not in results:` 才掷币；L456 `if 'flip_direction' not in results:` 才更新方向。第一个 RandomFlip 已写入 `results['flip']/'flip_direction'`，第二个 RandomFlip 两个分支全跳过，直接按**旧方向重放** L458-470 的翻转。即 hflip 后接 vflip-RandomFlip = 把水平翻转翻回去、垂直翻转永不发生。

**实证（`synth_test.py` A 节，2000 次）**：`[RandomFlip(0.5,horizontal), RandomFlip(0.5,vertical)]` 串联后，**最终图像与输入逐位相同的比例 = 2000/2000**（hflip 被抵消、vflip 从未触发）。若对齐 config 按预注册 §7 字面用第二个原生 RandomFlip，C2/C3 均不成立——实现者的规避判断正确。

**AugAlignVFlip 逐项对照（`rsiisn_augalign.py` L29-42）**：
- 独立掷币：`np.random.rand() >= flip_ratio` 提前返回，P(翻转)=0.5，与前一 RandomFlip 的 `np.random.choice`（L453）独立（四态独立性检验见 §5）。
- 图像：`mmcv.imflip(img, direction='vertical')`，与 RandomFlip L461-462 同 API 同语义。
- bbox：`b[:,1::4]=h-b[:,3::4]; b[:,3::4]=h-b[:,1::4]`，`h=results['img_shape'][0]`——与 `RandomFlip.bbox_flip` vertical 分支（L408-411，h=img_shape[0]）逐式一致。
- mask：`results[key].flip(flip_direction='vertical')`——`BitmapMasks.flip(self, flip_direction='horizontal')`（structures.py L290）关键字名正确，内部即 `mmcv.imflip` 逐实例翻转。
- 遍历 `results['bbox_fields'/'mask_fields']`——`LoadAnnotations` 注册 `bbox_fields=['gt_bboxes']`（loading.py L270）、`mask_fields=['gt_masks']`（L357），真实管线覆盖正确。
- 不改写 `results['flip']/'flip_direction'`（L11-12 注释声明且实测无 key 写入）——训练尾段 Normalize/Pad/DefaultFormatBundle/Collect（formating.py）不消费 flip 元数据，保留 hflip 记录无副作用。

**单元对照实测（D 节，强制翻转 vs `RandomFlip(flip_ratio=1.0, direction='vertical')` 基准）**：img 逐位相等 True / bbox 全等 True / mask 逐位相等 True；在先跑过 hflip RandomFlip 的 results 上运行后 flip 元数据保持不变 True。**通过**。

## 2. 门控分布与两段 Resize —— **通过**

**value 模式采样（无去重，重复项逐位置等概率）**：`Resize.__init__` L84-88 对 list 原样保存（`self.img_scale = img_scale`，仅 assert 元组列表，**无去重/无排序**）；`random_select` L105-121 用 `np.random.randint(len(img_scales))` 均匀取下标。故 10 项列表（6×1024² + 896/960/1088/1152 各 1）→ P(1024²)=0.6、P(其余各档)=0.1。

**分布实测（B 节，N=30000，seed=20261118）**：896:0.0978 / 960:0.0967 / 1024:0.6020 / 1088:0.1024 / 1152:0.1010；卡方 χ²=6.91（df=4，99% 临界 13.28）不拒绝 {0.6, 0.1×4}。与 C4 目标分布（0.5 不触发 + 0.5×0.2 抽中 1024）逐值等价——两路径在"实采尺度"边际分布上恒等，且 Ours 触发后抽中 1024 的 1024→1024 重采样本身是恒等操作，无可观测差异。

**第二段 Resize override 语义（`Resize.__call__` L278-313，与任务指定行号一致）**：第一段 Resize 经 `_random_scale` 写入 `results['scale']`（L207）与 `results['scale_factor']`（L238）。第二段进入 L299 `else`（scale 已存在）：无 override 时 L301 `assert 'scale_factor' not in results` **必炸**（实测 F 节：`AssertionError: scale and scale_factor cannot be both set.`）；`override=True` 走 L303-307 pop 掉旧 scale/scale_factor 后重采（单元素列表 → 恒 (800,800)）。config 的 `override=True` **必要且正确**。

**坐标回缩正确性（C 节，N=4000 全管线）**：末态尺寸恒 (800,800,3)（偏离 0/4000）；bbox 相对"先 ×0.78125 再按翻转态几何镜像"的精确期望最大误差 **1.5e-5 px**（float32 精度内恒等，满足 C4"坐标净效应=恒等"）；掩码：抖动=1024 时两步 (1024→1024→800,NEAREST) 与单步 1024→800 逐位相同 177/177，抖动≠1024 时 0/123 相同（NEAREST 往返量化边界——恰为 C4 v1.2 声明的真实作用，非缺陷）。C 节报告的 "net scale_factor err 0.1116" 为我方测试脚本读的是第二段 Resize 单步因子（800/896=0.8929）的口径问题，非实现缺陷；净坐标以 bbox 1.5e-5 px 为准。

## 3. 单变量纪律（mmcv Config 深对比） —— **通过**

实测（`cfg_diff.py`，双 `Config.fromfile` 全键扁平化对比）：除管线/work_dir/img_norm_cfg 口径外，
- 仅 align 多出的键：`_REPO`（值 '/tmp'——见 §4-B1 的副产品，非行为键，登记 N4）；
- 取值不同的键：`data.train.pipeline`（及顶层镜像变量 `train_pipeline`，消费入口仅前者）、`work_dir`（指向 augalign 新目录，预期内）；
- **其余全部相等**：model 全树（backbone/FPN/RoIExtractor+GeneralizedAttention/三段 CIoU bbox head/DiceLoss 复合 mask head/soft-nms test_cfg）、optimizer（AdamW 1.25e-3 + paramwise 免 decay）、optimizer_config（cumulative 4）、lr_config（warmup1000, step[8]）、runner 12ep、evaluation（interval1, save_best segm_mAP）、checkpoint/log/custom_hooks、data 全键（samples_per_gpu=2, workers, 三 split 路径）、**val/test pipeline（test_pipeline）逐字相等**、load_from/custom_imports/workflow 等。
- 管线结构：Load 两级逐字相等；对齐版仅把原 `[Resize(多尺度), RandomFlip]` 替换为 `[Resize(抖动), Resize(800²,override), RandomFlip(h), AugAlignVFlip(v)]`；尾段 Normalize/Pad/DefaultFormatBundle/Collect（含 img_norm_cfg 数值 [123.675,116.28,103.53]/[58.395,57.12,57.375]/to_rgb）**逐字一致（实测 True）**。C5 禁用清单项零引入。12ep AdamW 调度、CIoU/soft-nms/DiceLoss、软标签等均未触碰。

**C1 画布 800² 依据复核（E 节实测）**：原多尺度列表在 1024 方图 keep_ratio 下 (1200,800)/(1000,800)/(800,800) 三档均精确落 800×800，(800,600)→600²、(800,400)→400²，即原 run 实采画布 800² 占 3/5 为众数主档——config 注释的画布论证成立（原 run 亦有 600²/400² 各 0.2 的次要档，预注册 C1 未点名 RSIISN，取众数档属合理裁量，登记 N2）。

## 4. 运行时可达性 —— **不通过（阻断 B1）**

**机制（`mmcv/utils/config.py` L187-217）**：mmcv 1.4.8 `_file2dict` 把 config 复制到 `tempfile.TemporaryDirectory` 后以 `import_module` 导入临时副本（L205-207，事后 `sys.path.pop(0)`）。因此 config 执行上下文中 **`__file__` = 临时文件路径，不是原 config 路径**。

**实测证据链（三次独立复现）**：
1. `file_probe_config.py`（内容仅 `EXEC_FILE=__file__; REPO_DERIVED=dirname(dirname(abspath(__file__)))`）经 `Config.fromfile` 读出：`EXEC_FILE=/tmp/tmpm730my_t/tmpo561h51c.py`，`REPO_DERIVED=/tmp`。→ 对齐 config L26-28 的 `_REPO` 实为 **'/tmp'**，其 `sys.path.insert(0,'/tmp')` 无效。
2. `probe_fromfile.py`（放在仓外、以 CWD=仓根运行，忠实复刻真实启动形态：脚本目录在 sys.path[0]、CWD 不入 sys.path）：`Config.fromfile(对齐 config)` → **`ModuleNotFoundError: No module named 'rsiisn_augalign'`**。
3. `cfg_diff.py` 自身在 /tmp 下首跑即触发同一错误（仅在 `PYTHONPATH=/home/wangcheng/project/RSIISN` 下才可加载）。

**真实启动路径核查**：campaign 启动脚本 `scripts/baselines/run_rsiisn_whu1024.sh` 以 `cd RSIISN && python site-packages/mmdet/.mim/tools/train.py <config>` 启动——train.py 无任何 sys.path 插入（grep 无 sys.path），PYTHONPATH 未设（env 仅 PYTHONIOENCODING/PYTHONUTF8），conda activate.d 为空，`python 脚本` 模式 CWD 不进 sys.path。**故对齐臂在标准 mmdet2 启动路径上 config 解析即崩，训练无法开始。** 目前唯一能加载的形态是 `python -c`/交互式且 CWD=仓根（'' 入 sys.path 掩蔽）——该形态下实测通过但属非标准入口。附带副产品（掩蔽成功案例实测）：config 的 `insert(0,'/tmp')` 被 mmcv 自身 L208 `pop(0)` 抵消，反而把 mmcv 的临时目录残留在 sys.path[0]；且 `_REPO='/tmp'` 泄漏进合并后的 config dict（§3 深对比所示）。

**修复方向（供实现者参考，本审核不代改）**：mmcv 1.4.8 在导入前以 `{{fileDirname}}` 预定义变量替换回**原**文件目录（config.py L108-114/L195），`_REPO = _os.path.dirname('{{fileDirname}}')` 即可正确取到仓根；或将模块装入 site-packages / 以 `custom_imports` 指向可导入路径。

**伴生发现（阻断 G2，登记为 B2）**：G2 smoke 驱动 `scripts/baselines/augalign_smoke_whu.sh` rsiisn 分支调用 `tools/train.py`，而 **RSIISN 仓库无 tools/ 目录**（实测 `python tools/train.py` → `can't open file ... No such file or directory`）——即使 B1 修复，该入口也应以 `.mim/tools/train.py` 或仓内新建入口对齐。另 `augalign_smoke_evidence.py` 的 ARMS 表不含 rsiisn（mmdet2 系无采集器，G2 证据需另行准备）。

## 5. 独立合成分布复测 —— **通过**

合成样本：1024×1024 随机图 + 5 框（含贴边/跨半场）+ BitmapMasks，results 带 `img_fields/bbox_fields/mask_fields`（与 LoadImageFromFile/LoadAnnotations 真实输出同构，transforms.py 的注册机制全覆盖）。全管线 `Resize(10项) → Resize(800²,override) → RandomFlip(h,0.5) → AugAlignVFlip(0.5)`，N=4000（seed=42）：
- 抖动触发（实采尺度≠1024²）比例 0.3982（目标 0.4）；尺度边际 {896:0.0955, 960:0.0965, 1024:0.6018, 1088:0.0995, 1152:0.1067}；
- 四翻转态 (h,v)：{F,F}:0.250 / {F,T}:0.2377 / {T,F}:0.257 / {T,T}:0.2552；h/v 独立性 χ²=0.471（df=1，99% 临界 6.63）——独立成立；
- bbox 坐标恒等：四态下对精确几何期望最大误差 1.5e-5 px（见 §2）；
- 末态画布恒 800×800×3；
- 掩码 NEAREST 往返退化按档位精确分野（1024 档恒等 177/177，非 1024 档 0/123 恒等，另以强制各档单测复核 5/5 一致）；
- C6 顺序（抖动→回缩画布→hflip→vflip）与 config 阶段序列一致。

## 6. 问题分级汇总

**阻断（R1 复审均已解除，见 §8）**
- **B1（阻断→已解除）**：对齐 config 的 sys.path 自举在 mmcv 1.4.8 `Config.fromfile` 导入模型下失效（`__file__`=临时文件 → `_REPO='/tmp'`），标准 mmdet2 启动路径（`.mim/tools/train.py`，campaign 脚本现行形态）config 解析即 `ModuleNotFoundError`，训练无法开始（§4 三重实测）。修复：RSIISN commit 22ee6ac 改用 mmcv 预定义变量 `_os.path.dirname(_os.path.dirname('{{fileDirname}}'))`。
- **B2（阻断 G2→已解除）**：`augalign_smoke_whu.sh` rsiisn 分支入口 `tools/train.py` 在 RSIISN 仓不存在；smoke evidence 采集器无 rsiisn 臂。修复：new 仓 commit 71fedeb4 改 `.mim/tools/train.py` 绝对入口 + 绝对 config 路径，并新增 `augalign_smoke_evidence_mmdet2.py`。

**非阻断建议**
- N1：预注册 §7 mmdet2 路线字面为"翻转用原生 RandomFlip(direction=...)"，实现改用自定义 AugAlignVFlip——该偏离为**必要修正**（原生双 RandomFlip 实证 2000/2000 完全抵消，§1），语义完全满足 C2/C3；建议在预注册补一行偏差记录（v1.4 备注），实现侧无需改动。
- N2：C1 画布取 800² 为原 run 实采众数档（3/5），600²/400² 次要档弃用属预注册未点名处的合理裁量，config 注释已论证；建议在结果表脚注登记。
- N3：AugAlignVFlip 直接写 `results['img']` 而未遍历 `img_fields`——本管线该阶段恒为 ['img']（loading.py L78），等价；若日后复用于多 img_fields 场景建议改为遍历。
- N4：`_REPO` 泄漏进 config dict（值 '/tmp'）、临时目录残留 sys.path——B1 修复后自然消失，登记备查。
- N5：`cascade-swin/code/coco.py` 未提交历史改动（ outfile_prefix 硬编码→形参，site-packages 已同步），与本臂无关，维持登记。
- N6：原 config 头注释环境版本（mmcv-full 1.7.2）与实际（mmcv 1.4.8）不符，注释口径登记，不改原文件。

## 7. 首审结论（2026-11-18，基于 commit bbc2aa0）

增强语义本身（C1-C6：门控分布、override 回缩、独立 h/v 翻转、坐标净恒等、掩码 NEAREST 往返退化、顺序、尾段逐字保留）与单变量纪律**全部独立验证通过**；mmdet2 双 RandomFlip 陷阱的规避设计正确。但**运行时可达性不成立**：对齐 config 在本臂唯一真实启动路径上无法完成 `Config.fromfile`（`__file__` 在 mmcv 1.4.8 临时导入模型下失义，`import rsiisn_augalign` 必然 ModuleNotFoundError），且 G2 smoke 驱动的 rsiisn 入口文件不存在。按 G1 判定门（"增强语义等价 + 其余键集 diff 恰为预期 + **无行为副作用**"之可达性要件）：

VERDICT: FAIL（首审）

## 8. R1 复审记录（2026-11-18，独立复审员 ZCode——与首审同人，对修复重新独立验证）

**复审对象**：
- B1 修复 = RSIISN commit **22ee6ac**（仅改 `configs/whu1024/rsiisn_cascade_swinT_whu1024_augalign.py` 自举段 5+/1-；`git diff bbc2aa0 22ee6ac -- ':(exclude)该config)'` 为空，其余文件零改动，`rsiisn_augalign.py`/原 config 未触碰）
- B2 修复 = new 仓 commit **71fedeb4**（`augalign_smoke_whu.sh` 仅 rsiisn 分支改绝对入口 + 新增 `augalign_smoke_evidence_mmdet2.py` 44 行）

**a) B1 复现条件复审——确已解除**：
- 修复行 `_REPO = _os.path.dirname(_os.path.dirname('{{fileDirname}}'))`：mmcv 1.4.8 `_substitute_predefined_vars`（config.py L108-126）在**拷贝至临时目录前**以原文件目录做纯文本替换（本仓路径无引号/反斜杠转义风险），双层 dirname 正确取到仓根（单层确会误指 `configs/`，与实现者自述一致；未提交的中间错误版本无影响）。
- 实测（探针 `/tmp/augalign_review/probe_b1_fix.py`，外置脚本目录占据 sys.path[0]——与 `.mim/tools/train.py` 启动拓扑等价）：分别在 **CWD=/ 与 CWD=/tmp、`env -u PYTHONPATH`** 下，`Config.fromfile` 成功；`rsiisn_augalign` 自 `/home/wangcheng/project/RSIISN/rsiisn_augalign.py` 真实仓根文件导入；`AugAlignVFlip` 注册 True；按 `cfg.data.train.pipeline` 构建管线 10 级 = [LoadImageFromFile, LoadAnnotations, Resize, Resize, RandomFlip, **AugAlignVFlip**(flip_ratio=0.5, module=rsiisn_augalign), Normalize, Pad, DefaultFormatBundle, Collect]；合并 dict 中 `_REPO=/home/wangcheng/project/RSIISN`（值已正确）。
- 进一步经**真实 build_dataset 路径**验证（见 b 采集器独立复跑，CWD=/ 无 PYTHONPATH）：CocoDataset 构建成功并在真实数据上执行管线 200 次。

**b) B2 入口与证据复审——满足修复建议**：
- smoke 驱动 rsiisn 分支现为 `$PY_MM2 /data2/.../site-packages/mmdet/.mim/tools/train.py /home/wangcheng/project/RSIISN/configs/whu1024/..._augalign.py ...`（绝对入口+绝对 config，不依赖 cwd）——与我报告 §4-B2 的建议逐字对应；入口文件实测存在。
- 新采集器 `augalign_smoke_evidence_mmdet2.py`（mm2 专用，真实 `build_dataset(cfg.data.train)`）**独立复跑**（本人执行，`--n 200`，CWD=/，无 PYTHONPATH）：画布分布 `{(800,800): 200/200}`；scale_factor 直方 `{0.694:18, 0.735:18, 0.781:118, 0.833:20, 0.893:26}`（对应五档 800/1152..800/896 的第二段单步因子；期望 20/20/120/20/20，χ²≈2.4，df=4，99% 临界 13.28，不拒绝契约分布）；恒等档 0.590≈0.6；判定 OK，exit 0。与实现者报告的 {0.781:116/200=0.58} 在二项噪声内一致。

**c) 新增副作用复核——无**：
- 单变量纪律复测（`cfg_diff.py` 重跑，且此次**无需** PYTHONPATH 旁路即成功）：差异键集与首审完全相同（`data.train.pipeline`/`train_pipeline`/`work_dir` + 泄漏键 `_REPO`，后者值由 '/tmp' 变为正确仓根）；Load 段与尾段 Normalize/Pad/Bundle/Collect 仍逐字一致；model/优化器/调度/选模/val-test 管线仍逐键相等。
- N4 的两处化妆级残留依旧（非阻断、无行为影响）：`_REPO` 字符串仍进入合并 config dict；config 的 `insert(0,仓根)` 被 mmcv 自身 `pop(0)` 抵消后，mmcv 临时目录残留在 sys.path[0]（空目录，随后删除）。N1/N2/N3/N5/N6 登记不变。

**R1 复审结论**：B1/B2 两处阻断均已按建议正确修复并经独立复现验证解除；无新增副作用。G1 判定门三要件（增强语义等价、键集 diff 恰为预期、无行为副作用/运行时可达）现全部满足。

VERDICT: PASS

## 9. v2.0 复审记录（2026-11-18，独立复审员 ZCode 子代理——对契约变更重新独立验证，不采信实现者自述）

**复审依据**：预注册 v2.0 段（`whu1024_baseline_aug_alignment_prereg_20261118.md`「# v2.0 契约修订」）：用户决策关闭对比算法多尺度增强；C4' = 抖动整项移除，对齐管线 = [Resize 到画布] + hflip0.5 + vflip0.5 + 方法尾段；C1/C2/C3/C5/C6 不变（v1.x G1/R1 对这些条款的结论沿用）。**复审对象 = RSIISN commit 7cd4c7c**（`git rev-parse HEAD` 实测 = 7cd4c7c556e358722526212f2ac910a10710e804）。

**a) diff 恰为抖动移除（git 独立核对）**：
- `git show 7cd4c7c --stat` = 仅 `configs/whu1024/rsiisn_cascade_swinT_whu1024_augalign.py` 1 文件（10+/20-）；`git diff --name-only 22ee6ac 7cd4c7c` = 仅该文件——`rsiisn_augalign.py`、原 config、仓内其余文件零改动。
- 管线内变更恰为：v1.x 两段 Resize（十项复制加权列表 + `Resize(800², override=True)`）→ 单段 `Resize(img_scale=(800,800), keep_ratio=False)`（无 override）；`RandomFlip(h,0.5)` + `AugAlignVFlip(0.5)` 与 `{{fileDirname}}` 双层 dirname 自举段（L24-29）逐字未动。

**b) 单值 Resize 无 override 的 mmdet2 语义（源码级重读，transforms.py L278-313）**：
`__call__` L290 首判 `'scale' not in results`——真实管线 LoadImageFromFile/LoadAnnotations 不产 'scale'/'scale_factor'，唯一一段 Resize 走 L298 `_random_scale`；`__init__` L87 将单值 tuple 包装为 `[(800,800)]`，`_random_scale` L198-199 `len(img_scale)==1` 分支直接取 `img_scale[0]`——**确定性，且不消耗随机数**。L299-307 的 override 分支仅当 results 已含 'scale' 时可达（v1.x 双段场景），v2.0 单段管线不可达，去掉 `override=True` 语义正确（保留亦为死旗标）；L301 assert 无触发路径。

**c) 真实启动拓扑未回退（B1 复核）**：实测 cwd=/、`env -u PYTHONPATH`、脚本目录占据 sys.path[0]（与 `.mim/tools/train.py` 启动等价拓扑）：`Config.fromfile` 成功；`rsiisn_augalign.__file__ = /home/wangcheng/project/RSIISN/rsiisn_augalign.py`（真实仓根）；`AugAlignVFlip` 注册 True；`cfg._REPO` = 真实仓根；`.mim/tools/train.py` 入口存在。真实 `build_dataset(cfg.data.train)` 同拓扑成功（见 e）。

**d) 非管线键深对比零差异**：双 `Config.fromfile` 全键扁平化复跑：only_in_align=['_REPO']、only_in_orig=[]、取值不同 = ['data.train.pipeline','train_pipeline','work_dir']——与 R1 集合完全一致，v2.0 未引入任何新差异键。管线内 stage 级对比：Load 两级与尾段 Normalize/Pad/DefaultFormatBundle/Collect 逐字相同（实测 True）；test_pipeline 相等 True。

**e) 合成语义 + 真实数据抽验（独立脚本 `/tmp/augalign_review_v2/rsiisn_probe.py` + 现有采集器）**：
- 合成 N=4000（seed=20261118；fresh results 无 'scale'/'scale_factor' 前置条件成立）：画布恒 {(800,800,3)}；scale_factor 恒 {(0.78125, 0.78125)}（=800/1024，v2.0 单值确定性）；四翻转态 {FF:1067, FT:991, TF:973, TT:969}，h/v 独立 χ²=1.215（df=1，99% 临界 6.63）；bbox 对"缩放+翻转态几何镜像"期望最大误差 0.0 px——**AugAlignVFlip 独立掷币未受 v2.0 改动影响**。
- 真实 WHU train 集（采集器 `augalign_smoke_evidence_mmdet2.py`，cwd=/、无 PYTHONPATH、--n 200）：画布 {(800,800):200}、scale_factor 单值 {0.781:200}、判定 OK、exit 0。

**f) 登记项（均非阻断）**：
- v2.0 后 `_random_scale` 单值分支不消耗 RNG（v1.x 十项列表每样本消耗 1 次 randint）——随机流口径变化属新契约内正常现象，翻转掷币自身独立性不受影响；
- 仓内状态与 v1.x 登记一致（`cascade-swin/code/coco.py` 未提交历史改动 N5、`__pycache__/`、未跟踪 `configs/nwpu/`），无新增改动；
- 'scale_idx'=0 仍写入 results（下游无消费者，备查）。

**判定**：v2.0 变更恰为 C4 抖动移除（diff 逐行核对）；非管线键零差异；B1 修复未回退；单值 Resize 无 override 的 mmdet2 语义正确；画布/scale_factor 恒定与双翻转独立性经合成+真实数据双验通过。C1/C2/C3/C5/C6 沿用 v1.x G1+R1 结论且本次复核确认未受变更影响。

VERDICT(v2.0): PASS
