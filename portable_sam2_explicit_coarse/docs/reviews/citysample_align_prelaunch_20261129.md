# CitySample-Sat v1 对齐批 全量发射前独立复核（pre-launch audit）

- 复核时间：2026-11-29 18:15–18:30（独立子代理）
- 对象：预注册 v1.1（docs/evidence/citysample_v1_baseline_alignment_prereg_20261129.md）+ 全部配置/桥/job 脚本/预算数学/冒烟证据
- 结论：**VERDICT: PASS**（零 BLOCKER；发现均为 MINOR/NOTE，见下）

## 审计范围与结果（9 项全过）

1. **合同保真** PASS — Ours 快照实为 noise→color（ue_minimal_dataset.py L36-38 + whu_instance_dataset.py L358），基线五套实现统一 jitter→noise，预注册 §2 已登记该顺序差异与 BGR/uint8 域差异，臂间一致。
2. **mmdet3 ep50 包装**（4 个）PASS — 与 base 的叶子 diff 恰为 6 键（fp16×2 + 预算×3 + work_dir）；MSRCNN clip_grad35、CATNet custom_imports 正确继承。
3. **mmdet2 桥**（RSIISN/InternImage）PASS — PIPELINES 注册（非 mmcv.transforms）、{{fileDirname}} 自举、RandomFlip(0.0) 元数据占位、Normalize 逐值匹配 base、GradientCumulativeFp16OptimizerHook 参数正确。
4. **FastInst** PASS（重点核）— mapper 自实现完整 __call__（读图→光度→RSE512→标注→tensor），不调用 super().__call__（父类会重读磁盘图）；导出/注册/dispatch 全通；MIN/MAX_SIZE_TEST=512 修正在场。
5. **EOMT** PASS — CSMinimalTransforms 纯光度+固定 resize；setup() 覆写 img_suffix=".png"；桥实测 2142/459 张与标注 file_name 一致。
6. **Job 脚本** PASS — 监视器约定齐备；绝对/相对路径一致性（先 cd 再相对）；M2F 仅标量键覆盖、不触碰 dynamic_intervals 元组。
7. **预算数学** PASS 无算术错 — CondInst/SOLOv2 65,520×8/2142≈245ep(490%)、M2F 300ep、MaskDINO 300ep、50ep=Ours 的 100.3%（包装头注释明示）。
8. **复用臂** PASS 附两条注记 — **RTMDet stage2 为惰性残留**（custom_hooks 仅 EMAHook、无 PipelineSwitchHook，切换从未触发；300ep 全程光度管线，声明准确）；SOLOv2 test 0.2524 出自 best@iter9999（误测产物已归档 test_out_WRONG59999_bak_20261129）；YOLO11s 重跑判定成立（旧 args.yaml 全部增强键为 0，patch 未生效）。
9. **冒烟证据** PASS — 8 配置全有修复后真通过记录（含 mmdet2 重跑与 eomt；原始日志 42 个真实训练步+完整 val 行人工核验）；预修复失败记录隔离在旧文件。

## MINOR/NOTE（不阻塞）

- 冒烟计数器正则只认 mmdet3 格式，mmdet2/Lightning 臂 trainlines/val-lines 显示 0（原始日志已人工核验真实训练）。
- eomt 光度算子在数据模块而非 resolved config，photomark=0 属预期（代码级核验 + CPU 干跑 2142/459 独立复核）。
- peakMB 为卡级采样，fastinst/eomt 增量是下界（受共租污染）。
- RS4D best 前提已被超越：best_coco_segm_mAP_epoch_68.pth（11-29 18:02）已在盘上，§6 平台监视应改盯 E68。
- RTMDet stage2 惰性块建议在追踪文档加一行注记防误读。
- 三臂 B 组续跑已在卡（RS4D/CondInst/MaskDINO）——属预注册批准的续跑（配置未变），A 组重训全部未发射，本审计仍有效拦在批量算力之前。
