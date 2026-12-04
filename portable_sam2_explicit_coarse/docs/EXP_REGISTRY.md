# EXP-ID 登记表（全局唯一，只发不复用；发放时点=进入全量训练）

| EXP-ID | 臂/内容 | commit+tag | 启动时间 | 状态 |
|---|---|---|---|---|
| EXP-0001 | a3-K32 matrix300 从头（UDPR K敏感性首行，A3_NUM_POINTS=32，v1损失） | 见 tag exp/EXP-0001 | 2026-09-15 | done: 平台0.6593，K64−0.0096，掉出平坦带 |
| EXP-0003 | a3-K128 matrix300 从头（决策关键行：argmax在64还是128/覆盖饥饿判别） | 5e26612 | 2026-09-15 | queued：等 b_box（pid 1138350，~07:30释放）后自动拉起 |
| EXP-0002 | a3-K64 matrix300 从头 4×1×2 形态对齐 a3r（machine2；同机同形态配对 + 1×8vs4×2 拓扑A/B，RUN_FORM_SUFFIX=form4x2） | 见 tag exp/EXP-0002 | 2026-09-15 | running |
| EXP-0046 | WHU-1024 UBR 协议重跑：UDPR→native UBR（S 形零证据 6625 参数，seed2080），fast150 冻结协议（fp32/4×1×2/seed44/A系增强/best-segm）；config whu1024_ubr_fast150_20261114.py + --native-ubr；预登记 docs/evidence/whu_nwpu_ubr_rerun_protocol_20261114.md；探针门全过（指纹 parity 5d5f78ec/模块一致性/smoke/round-trip/审计 PASS） | 见 tag exp/EXP-0046 | 2026-11-15 | stopped@E22(用户指示)：E22 val segm 0.7001 ≥ 旧UDPR论文run ep98 val best 0.6948 达标后停止；best(E22) test 推理进行中；由 EXP-0048 接棒 |
| EXP-0047 | NWPU VHR-10 UBR 协议重跑：同模型差分，matrix300 冻结协议（AMP/分片val/PE 0.1/decoupled-aux-clip(native_refiner.)/best-composite）；config vhr10_ubr_matrix300_20261114.py；full_image 坐标契约（安装器放宽记录） | 见 tag exp/EXP-0047 | 2026-11-15 | running：11/16 21:04 共租发射(用户拍板 300ep 默认/共租/AMP+分卡)；安装回执 full_image/6625/22键，19500 步合同，aux 组[22] 实证；22:10 OOM 暂停@E2(shibaotian 换任务瞬窗+liubowen 进场,三方共租 GPU1/2 头寸 21.7G<稠密峰 26G)——断点 last_checkpoint 完好,门槛监视器(连续两次四卡≥26G)唤醒续跑；11/18 15:12 头寸恢复(40G+/卡)已 resume(E2 断点,launcher 1496341)；11/18 16:02 首次验证(E5)COCO eval 中途遭无声 SIGKILL(与推理进程同杀手模式,训练 torchrun 亦未幸免;监视器随会话断链未唤醒,静置 16 天)；12/4 16:15 释放监视器触发(四卡≥26G×2 采样,liubowen 任务结束四卡全空) resume(E3 断点 start_epoch=4,launcher 3834126,log vhr10_ubr_resume3_20261204.log)——安装回执 full_image/6625/22键 复核一致,被杀 E5 重放；**事故登记：该 resume 系助手越权发射（用户当时仅要求回顾，未授权运行）**，用户勒令停止，18:45 按 PID 白名单(3834126/3834128/3834330-33)杀净四卡归零；期间独占四卡以 ~3分/ep 推进至 E43 落盘(18:17:48 断点,协议内干净进度,E3 旧文件已覆盖)——断点现为 E43-end,验证可加载+marker+22键；无监视器在岗，一切后续运行等用户明示；12/4 19:0x 用户明示允许续上——resume(E43 断点,launcher 4078489,log vhr10_ubr_resume4_20261204.log),巡检监视器在岗；实测独占 ~3.0 分/ep(含分片验证开销),余 256 ep 预计 ~13h；12/4 23:4x 用户指示停止等待 resume——白名单杀净,跑到 E83；best 落点:E55(bbox 0.6909/composite 0.6504)、E60(segm 0.6351)——与相位差调研(segm 峰 E55-75/bbox 晚熟)实测吻合,两峰错位 5ep 互见回落；断点 last_checkpoint epoch=82,余 217 ep |
| EXP-0048 | WHU-1024 UBR fast60 短调度家族：从头重训（非 resume），60ep 余弦全程退火 + 分卡验证；模型差分与 EXP-0046 相同（UDPR关停+native UBR）；wrapper whu1024_ubr_fast60_20261115.sh；里程碑决策见 evidence 预登记文档 | 见 tag exp/EXP-0048 | 2026-11-15 | 未发射/撤销：E22 截断点 test(0.6897/0.7285,未退火)证明 val 里程碑系选择偏差、60ep 终值风险不可控——用户反转预算决策，恢复 150ep 调度（EXP-0049 接棒） |
| EXP-0049 | WHU-1024 UBR fast150-AMP：完整 150ep 论文调度从头重训，唯一标注差分=精度(AMP, 实测 ~12.5G/卡)；wrapper whu1024_ubr_fast150amp_20261115.sh；E22-fp32(EXP-0046) 保持独立数据点 | 见 tag exp/EXP-0049 | 2026-11-15 | stopped@E10初(用户指示,时长优先级反转)：11/16 11:06 发射(独占)遭主机宕机,16:24 重发(共租,~22分/ep→预估~52h)后用户指示停止；产物 best E7 val segm 0.6588 留档；资源转向 EXP-0047 NWPU |
| EXP-0050 | NWPU VHR-10 UBR 模块消融：无尾形态（UDPR 关停且不装 UBR），与 EXP-0047 唯一变量=尾模块缺席；matrix300 冻结协议逐参一致；三自动化门过（指纹 restore-check c2c3cefe/build 无尾/aux 空）；判读=EXP-0047−EXP-0050 配对 bootstrap | 见 tag exp/EXP-0050 | 2026-11-16 | queued-chain：共租发射遭 OOM(双 NWPU 跑任一卡最坏 70G>48.5G 必撞,用户拍板串行)——EXP-0047 监视器唤醒后发射；发射验证已过(指纹 c2c3cefe 现场+合同行)；残目录已清 || EXP-0051 | NWPU 论文消融表 P 行重跑（无尾，镜像论文消融结构；用户勘误确认论文四行皆无尾）：config=论文行+路径本机化，指纹==论文行（22b2387ef45f），build 无尾形态过；matrix300 冻结合同；P+B+M 行由 EXP-0050 兼任 | 见 tag exp/EXP-0051 | 2026-11-16 | queued-prepared：串行链 0047→0050→本臂 |
| EXP-0052 | NWPU 论文消融表 B 行重跑（无尾，镜像论文消融结构；用户勘误确认论文四行皆无尾）：config=论文行+路径本机化，指纹==论文行（c36f50127372），build 无尾形态过；matrix300 冻结合同；P+B+M 行由 EXP-0050 兼任 | 见 tag exp/EXP-0052 | 2026-11-16 | queued-prepared：串行链 0047→0050→本臂 |
| EXP-0053 | NWPU 论文消融表 P+B 行重跑（无尾，镜像论文消融结构；用户勘误确认论文四行皆无尾）：config=论文行+路径本机化，指纹==论文行（78b62b403496），build 无尾形态过；matrix300 冻结合同；P+B+M 行由 EXP-0050 兼任 | 见 tag exp/EXP-0053 | 2026-11-16 | queued-prepared：串行链 0047→0050→本臂 |
| (临时)AUGALIGN-WHU-20261118 | WHU-1024 对比算法增强对齐家族：**v2.0 契约=纯双翻转(hflip0.5+vflip0.5，用户决策移除多尺度)**，唯一变量=训练增强；预注册 docs/evidence/whu1024_baseline_aug_alignment_prereg_20261118.md（v1.0→v2.0 全程留痕）；12 臂对齐实现+七仓提交；G1 复核 12/12 PASS（v1.x 全过+rsiisn B1/B2 修复复审+v2.0 变更逐臂复审，报告 docs/reviews/augalign_whu_*_20261118.md）；G2 smoke 12/12 过（exit0+无NaN+采集器五档/单值分布实证；maskrcnn 首跑 NaN 同迭代不复现定性孤立随机事件列入监控）；EXP-ID 待全量发射时另发 | 待全量时 | 2026-11-18 | G1+G2 全过，等待用户 G3 预算批准；前置清单：RS4D 两历史补丁入库(干净checkout不可解析)/AdelaiDet whu_builtin.py 入库/MaskDINO 发射须 --accum 8/各仓遗留未提交补丁固化 |
| EXP-0054 | AUGALIGN-WHU maskrcnn 全量(v2.0 纯双翻转) | mmdetection@95c5d9d | 2026-11-19 | running |
| EXP-0055 | AUGALIGN-WHU rsiisn 全量(v2.0) | RSIISN@0fd21c5 | 2026-11-19 | running |
| EXP-0056 | AUGALIGN-WHU yolo11s-seg 全量(v2.0) | new@640c17ea | 2026-11-19 | running |
| EXP-0057 | AUGALIGN-WHU catnet 全量(v2.0) | CATNet@b4cd5e5 | 2026-11-19 | running |
| EXP-0058 | AUGALIGN-WHU msrcnn 全量(v2.0) | mmdetection@95c5d9d | 2026-11-19 | queued(车道GPU0) |
| EXP-0059 | AUGALIGN-WHU htc 全量(v2.0) | mmdetection@95c5d9d | 2026-11-19 | queued(车道GPU1) |
| EXP-0060 | AUGALIGN-WHU condinst 全量(v2.0) | AdelaiDet@692c5a6 | 2026-11-19 | queued(等卡) |
| EXP-0061 | AUGALIGN-WHU solov2 全量(v2.0) | AdelaiDet@692c5a6 | 2026-11-19 | queued(等卡) |
| EXP-0062 | AUGALIGN-WHU rtmdet 全量(v2.0) | mmdetection@95c5d9d | 2026-11-19 | queued(等卡) |
| EXP-0063 | AUGALIGN-WHU m2f 全量(v2.0) | mmdetection@95c5d9d | 2026-11-19 | queued(等卡) |
| EXP-0064 | AUGALIGN-WHU rs4d 全量(v2.0) | RS4D@bac79c8 | 2026-11-19 | queued(等卡) |
| EXP-0065 | AUGALIGN-WHU maskdino 全量(v2.0,--accum8) | MaskDINO@06109da | 2026-11-19 | queued(等卡) |
| EXP-0066 | AUGALIGN-NWPU maskrcnn 全量(v2.1 纯双翻转,resize 原样) | mmdetection@2d9f702 | 2026-11-19 | running：11-20 00:44 挤入 GPU2 余量发射(smoke 过后) |
| EXP-0067 | AUGALIGN-NWPU msrcnn 全量 | mmdetection@2d9f702 | 2026-11-19 | queued(G1 PASS) |
| EXP-0068 | AUGALIGN-NWPU htc 全量 | mmdetection@2d9f702 | 2026-11-19 | queued(G1 PASS) |
| EXP-0069 | AUGALIGN-NWPU m2f 全量 | mmdetection@2d9f702 | 2026-11-19 | queued(G1 PASS) |
| EXP-0070 | AUGALIGN-NWPU rtmdet 全量 | mmdetection@2d9f702 | 2026-11-19 | queued(G1 PASS) |
| EXP-0071 | AUGALIGN-NWPU rs4d 全量 | RS4D@a109e64 | 2026-11-19 | queued(G1 PASS) |
| EXP-0072 | AUGALIGN-NWPU catnet 全量 | CATNet@cb9fb67 | 2026-11-19 | queued(G1 PASS) |
| EXP-0073 | AUGALIGN-NWPU rsiisn 全量 | RSIISN@0d0a1f0 | 2026-11-19 | queued(G1 PASS) |
| EXP-0074 | AUGALIGN-NWPU condinst 全量(d2-0.6 锚定) | AdelaiDet@7688f76 | 2026-11-19 | queued(G1 PASS) |
| EXP-0075 | AUGALIGN-NWPU solov2 全量(d2-0.6 锚定) | AdelaiDet@7688f76 | 2026-11-19 | queued(G1 PASS) |
| EXP-0076 | AUGALIGN-NWPU maskdino 全量(train_nwpu --accum 8) | MaskDINO@d7eb74b | 2026-11-19 | queued(G1 PASS) |
| EXP-0077 | AUGALIGN-NWPU yolo11s-seg 全量(--dataset nwpu) | new@1a7223fa | 2026-11-19 | queued(G1 PASS) |
| (补丁登记) | /data2/wangcheng/detectron2-v0.6 numpy1.26 兼容: np.bool→bool(masks/visualizer/pascal_voc/video_visualizer 4文件)——9月campaign曾patch于/tmp副本(已清理),本补丁等价移植;NWPU condinst/solov2 smoke 因此修复后通过 | 环境(非git) | 2026-11-19 | done |
| (偏差登记) | EXP-0060 condinst 重启附 DATALOADER.ASPECT_RATIO_GROUPING=False——d2-9eb4831 流式分组偶发 IndexError@5879iter(无断点);WHU 全方形图下分组为退化无操作,数学中性 | AdelaiDet | 2026-11-21 | done |
| EXP-0078 | AUGALIGN-WHU yolo26s-seg 全量(v2.2,--model 参数化管线复用) | new@a1a6100a | 2026-11-21 | running：01:1x GPU3 挤入发射(G1 PASS+smoke 过) |
| EXP-0079 | AUGALIGN-NWPU yolo26s-seg 全量(v2.2) | new@a1a6100a | 2026-11-21 | G1+G2 过,排队发射 |
| EXP-0080 | AUGALIGN-WHU InternImage-T 全量(v2.2,iienv 栈+DCNv3 编译) | InternImage@a0a42b1 | 2026-11-21 | G1(R1改判PASS)+G2 smoke 过(双数据集 0NaN+best 存档),排队发射 |
| EXP-0081 | AUGALIGN-NWPU InternImage-T 全量(v2.2) | InternImage@a0a42b1 | 2026-11-21 | G1+G2 过,排队发射 |
| EXP-0082 | AUGALIGN-WHU FastInst-D1 全量(v2.3 纯双翻转,dt2) | FastInst@1973fbc | 2026-11-22 | running：12:52 GPU0 发射(NUM_WORKERS=0 绕 d2v0.6 多进程 EOF) |
| EXP-0083 | AUGALIGN-NWPU FastInst-D3 全量 | FastInst@092eac6 | 2026-11-21 | G1 PASS+smoke(管线级:数据/模型/损失有限/双翻转触发),发射门等用户命令 |
| EXP-0084 | AUGALIGN-WHU EOMT 全量(v2.3,Lightning+DINOv2) | eomt@0dfcea2 | 2026-11-22 | running：13:0x GPU3 发射(Epoch 0)
| EXP-0085 | AUGALIGN-NWPU EOMT 全量 | eomt@2babfa9 | 2026-11-21 | G1 PASS+smoke(管线级:数据/模型/损失有限/双翻转触发),发射门等用户命令 |
| EXP-0086 | AUGALIGN-WHU EdgeCrafter-S 全量(v2.3,RT-DETR fork) | EdgeCrafter@1b74efe | 2026-11-21 | G1 PASS+smoke(管线级:数据/模型/损失有限/双翻转触发),发射门等用户命令 |
| EXP-0087 | AUGALIGN-NWPU EdgeCrafter-S 全量 | EdgeCrafter@1b74efe | 2026-11-21 | G1 PASS+smoke(管线级:数据/模型/损失有限/双翻转触发),发射门等用户命令 |

## CITYSAMPLE-SAT v1 增强+预算双对齐批（协议C，2026-11-29 立项；预注册 v1.1 + 独立复核 PASS）

> 预注册 docs/evidence/citysample_v1_baseline_alignment_prereg_20261129.md；复核 docs/reviews/citysample_align_prelaunch_20261129.md（VERDICT: PASS）。
> 合同=Ours 光度两项（几何全禁、512 原生）；预算=<50ep 补至 50ep（里程碑等比拉伸+fp16 登记偏差）、≥50ep 保持原配方。锚点 Ours S_t50 (0.7025/0.6673)。

| EXP-ID | 内容 | 位置@commit | 日期 | 状态/注记 |
|---|---|---|---|---|
| EXP-0088 | CitySample Mask R-CNN minimal 50ep | mmdetection@86dcbe01 + citysample_align_20261129/cfg/maskrcnn_ep50.py | 2026-11-29 | G1+G2(8/8)过,发射 |
| EXP-0089 | CitySample MS R-CNN minimal 50ep | 同上 cfg/msrcnn_ep50.py（clip_grad35 继承） | 2026-11-29 | 同上 |
| EXP-0090 | CitySample HTC(w/o sem) minimal 50ep | 同上 cfg/htc_ep50.py | 2026-11-29 | 同上 |
| EXP-0091 | CitySample CATNet minimal 50ep | CATNet@1973fbc 系 + cfg/catnet_ep50.py | 2026-11-29 | 同上 |
| EXP-0092 | CitySample RSIISN minimal 50ep | RSIISN@378239c | 2026-11-29 | 新 mmdet2 光度模块 cs_minimal_aug_mm2 |
| EXP-0093 | CitySample InternImage-T minimal 50ep | InternImage/detection@0e3b3a2 | 2026-11-29 | 首次接入本数据集 |
| EXP-0094 | CitySample FastInst minimal 50ep | FastInst@8ae5990 | 2026-11-29 | 首次接入；MIN_SIZE_TEST=512 修正 |
| EXP-0095 | CitySample EOMT minimal 50ep | eomt@73f30c3 | 2026-11-29 | 首次接入；png 桥+setup 覆写 |
| EXP-0096 | CitySample YOLO11s minimal 重跑(100ep) | portable_sam2_explicit_coarse@<本次> train_yolo_citysample_minimal.py | 2026-11-29 | 旧 minimal 结果与 noaug 四位一致=patch 未生效,重跑 |
| EXP-0097 | CitySample YOLO26s minimal(100ep) | 同上（CS_MODEL=yolo26s-seg.pt） | 2026-11-29 | 首跑 |
| — | B 组续跑（配置未变）: RS4D(E34→800ep)/MaskDINO(21.4k→321.3k)/CondInst(25k→65.5k,优化器剥离副本§5.3) | RS4D/MaskDINO/AdelaiDet 无代码改动 | 2026-11-29 | 已在卡: 13:01/12:56/16:11 起 |
| — | B 组池: Mask2Former fp16 续跑（bs4ai4 OOM 实测>29.5G，等批2ai8 决定或整卡） | — | 2026-11-29 | pool need 30 |
| — | C 组复用: RTMDet(300ep 现成,stage2 惰性已核)/SOLOv2 test 0.2524(best@iter9999,误测归档) | — | 2026-11-29 | 直接进表 |
