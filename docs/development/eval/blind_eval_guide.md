# 盲评怎么彻底做完：H3 阶段 2 人工盲评操作手册

**版本** v1.1 · 2026-12-04 · 作者 blind-eval-runner
**适用素材** `out/h3-matrix/blind/`（M1–M6 六格，13 条冻结 prompt）。product 上的源目录是 `/mnt/vdb/fizgig/eval/blind/`，本机是它的完整副本。
**配套文档** 协议见 `docs/development/eval/blind-eval-protocol.md`，统计脚本见 `docs/development/eval/blind_eval_stats.py`。本手册只讲「怎么把还没做的打分做掉，并让结果能出数」。

---

## 0. 现在到哪一步了

| 事项 | 状态 | 证据 |
|---|---|---|
| R1 78 对视频完整性 | **已完成** | 156/156 段均为 24.0fps / 24 帧 / 768×1376，0 偏差；每格 26 段（13 对×2）|
| R1 成对观看页 | **已完成** | `out/h3-matrix/blind/index.html`；离屏渲染自测：78 对、156 个 video 标签、0 个缺失路径、13 个 prompt 锚点 |
| R1 待打分清单 | **已完成** | `out/h3-matrix/blind/round1_checklist.md`（78 行表格）|
| R1 空白打分模板 | **已完成** | `out/h3-matrix/blind/round1/scores_template.csv`（表头 + 78 空行）|
| **R1 实际打分（78 对）** | **未完成，必须人眼做** | `round1/scores.csv` 不存在 |
| R2 打分（13 条 × 6 格） | 未完成 | `round2/scores.csv` 不存在 |
| R3 打分（2 条 × 6 格） | 未完成 | `round3/scores.csv` 不存在 |
| 统计与结论 | 未完成 | 依赖上面三项 |

已经有两份历史统计报告（`.tmp-run/session-6a82313b/report_all30.md`、`.tmp-run/f1f1ec17-e38f-427d-919d-d918dc12764c/report.md`）显示 R1 全部 52 对「无效」、胜出率算不出来。原因不在素材，也不在脚本：那两份报告读的定稿轮（4 格 M6/F1/F2/F3，52 对）的 `scores.csv` 里 `choice` 列是空的，`r1_stats()` 把空判定记成 `invalid`。所以「无效」等于「没人打分」，不是「视频坏了」。

---

## 1. 目录与文件约定

```
out/h3-matrix/blind/
├── blind_map.json          匿名映射表（seed 20261129）。打分结束前不要给评审人看
├── index.html              R1 成对观看 + 打分页（本机直接双击打开）
├── round1_checklist.md     78 对逐条表格：prompt / 格 / 训练配置 / 需核对元素
├── round1/
│   ├── scores_template.csv 空白模板（pair_id,choice,reviewer,notes）
│   ├── pair001_in_domain_sunset_01_M1/{A.mp4,B.mp4}   ← 78 个目录，命名 pairNNN_<prompt>_<cell>
│   └── scores.csv          打分产物（要自己建，还没有）
├── round2/<prompt_id>/{1..6}.mp4   13 个目录，编号 1–6 对应哪些格见 blind_map.json round2.slots
└── round3/<prompt_id>/{1..6}.mp4   2 个目录（in_domain_sunset_01/02），同上
```

A 位 / B 位的含义以 `blind_map.json` 的 `round1.map[pair_id]` 为准：`A` 与 `B` 各是 `"base"` 或 `"Mx_lora"`。`index.html` 左边永远放 A、右边永远放 B，不重新打乱，这样导出 CSV 里的 `a`/`b` 能直接回查。

---

## 2. 步骤一：复核完整性（十分钟，可随时重跑）

目的是在打分前把「视频坏了」和「人没打分」彻底分开。用 OpenCV 逐段数帧，不要用文件管理器预览（预览会跳帧，看不出真实帧数）。

```python
import csv, glob, os, sys
import cv2

ROOT = r"C:\Users\jaggar\Projects\supertuner\out\h3-matrix\blind\round1"
rows, bad = [], []
for d in sorted(glob.glob(os.path.join(ROOT, "pair*"))):
    if not os.path.isdir(d):
        continue
    for side in ("A", "B"):
        f = os.path.join(d, side + ".mp4")
        if not os.path.exists(f):
            bad.append((os.path.basename(d), side, "missing")); continue
        cap = cv2.VideoCapture(f)
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        ok = abs(fps - 24.0) < 0.01 and n == 24 and w == 768 and h == 1376
        rows.append((os.path.basename(d), side, "ok" if ok else "deviation", fps, n, f"{w}x{h}", os.path.getsize(f)))
        if not ok:
            bad.append(rows[-1])
with open("probe_round1.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["pair","side","status","fps","frames","res","bytes"]); w.writerows(rows)
print("files:", len(rows), "bad:", len(bad))
for b in bad: print(" BAD", b)
```

判定标准：`files` 应为 156，`bad` 应为 0。2026-12-04 实测结果就是 156 与 0，全部 `(24.0, 24, 768x1376)`，每格 26 段。跑在 product 上时用 `/mnt/vdb/fizgig/repo/venv/bin/python`（系统没有 ffmpeg，cv2 与 imageio_ffmpeg 都在 venv 里）；本机任选一个装了 opencv-python 的解释器。

---

## 3. 步骤二：打开播放页，开始第一轮打分

本机浏览器直接打开：

```
file:///C:/Users/jaggar/Projects/supertuner/out/h3-matrix/blind/index.html
```

页面按 prompt 分 13 段，每段下面 6 张卡（M1–M6），全页 78 张。每张卡包含：

- 左（A 位）/ 右（B 位）两段视频，`preload=none`，点开才加载，不会一次拉 99MB；
- 标题行：pair_id、格号、该格的训练配置（如 M1=73 帧/3 段、M6=124 帧/30 段）；
- 「对比什么」一行：这一对是 base（无 LoRA）对该格 LoRA，同 prompt 同 seed，只差挂不挂 LoRA；
- 「需核对元素」：该 prompt 的 expected_attributes，例如 sunset / calm water / warm orange light；
- 三个按钮：左胜 / 右胜 / 一样；
- 快捷键：`A` 左胜、`D` 右胜、`S` 一样、`W` 跳到下一张未评的卡。

**身份是隐藏的**：打分前两侧只显示「左（A 位）」「右（B 位）」，卡上不会写着哪边是 base、哪边是 LoRA。打完这一对，或者点顶部「揭晓全部身份」，才显示 `base（scale=0）` 与 `Mx（scale=1）`。这样「知道自己在看 LoRA」不会影响判断，同时打完还能复盘。

**评分存在浏览器 localStorage**，刷新、关页都不丢；`清空本地评分` 会先确认再清。顶部进度条与 `x / 78` 是当前已打分数。

---

## 4. 步骤三：逐对怎么判（这是唯一不能自动化的一步）

1. 先填顶部「评审人」，例如 `reviewer-1`。这个名字会写进导出的 CSV。
2. 一张卡里**两段都完整看一遍**再判。不要看完左边就开始想右边。
3. 判的依据是该卡上的「需核对元素」：数量对得上不对得上、动作有没有发生、镜头运动方向对不对、主体长相是否稳定。画质与流畅度只在「元素都对上」之后再比较。
4. 只问一个问题：**哪一段更符合这段文字描述**。不是问哪段更漂亮。
5. 分不出来就按「一样」（记 `tie`）。**不要留空**，留空会被统计脚本记成 `invalid`，等于白看。
6. 一轮 78 对大约 60–90 分钟。建议 20 对一批，每批之间离开屏幕几分钟；眼睛疲劳后 tie 会变多，这是常见的偏差来源。
7. 想做得更稳就找 2–3 个评审人各打一遍。统计脚本会自动算 Krippendorff alpha（nominal），alpha < 0.6 说明判断题本身有歧义，要回头看 prompt 与 expected_attributes，而不是勉强凑一个结论。

---

## 5. 步骤四：导出、合并成 `round1/scores.csv`

点顶部「导出打分 CSV」，得到 `round1_scores_reviewer-1.csv`，列是 `pair_id,choice,reviewer,notes`，`choice` 取值 `a` / `b` / `tie`，未评的对 `choice` 为空。

把导出的文件放进 `out/h3-matrix/blind/round1/`（比如改名 `scores_reviewer-1.csv`），然后合并：

```python
import csv, glob, os
D = r"C:\Users\jaggar\Projects\supertuner\out\h3-matrix\blind\round1"
out, seen = [], set()
for f in sorted(glob.glob(os.path.join(D, "scores_reviewer-*.csv"))):
    for r in csv.DictReader(open(f, encoding="utf-8-sig")):
        pid = (r.get("pair_id") or "").strip()
        ch = (r.get("choice") or "").strip().lower()
        if not pid or not ch:
            continue
        key = (pid, r.get("reviewer"))
        if key in seen: continue
        seen.add(key)
        out.append({"pair_id": pid, "choice": ch, "reviewer": r.get("reviewer") or "reviewer", "notes": (r.get("notes") or "").replace("\n", " ")})
w = csv.DictWriter(open(os.path.join(D, "scores.csv"), "w", newline="", encoding="utf-8"), fieldnames=["pair_id","choice","reviewer","notes"])
w.writeheader(); w.writerows(out)
print("rows:", len(out), "pairs:", len({r["pair_id"] for r in out}))
```

多个评审人的行叠加在同一个文件里，脚本按 reviewer 分组算一致性。写完先自查：`pairs` 应等于 78；小于 78 说明还有人没打完。

---

## 6. 步骤五：出统计

统计脚本只有四个参数：`--blind-dir`（含 `blind_map.json` 的目录）、`--clip-dir`（可选，格目录下有 `clip_scores.json` 时用于和 CLIP 排序做相关）、`--out`（markdown 路径）、`--json`。它固定去 `盲评目录/round1|round2|round3/scores.csv` 找输入。

```bash
cd C:/Users/jaggar/Projects/supertuner
python docs/development/eval/blind_eval_stats.py \
  --blind-dir out/h3-matrix/blind \
  --out docs/experiments/stage2-blind-eval.md \
  --json out/h3-matrix/blind/blind_stats.json
```

三份 `scores.csv` 没齐也能跑：缺的那一轮统计为 `None`，不会报错。想看 CLIP 一致性就把 `--clip-dir` 指到有 `Mx/clip_scores.json` 的目录。

---

## 7. 步骤六：第二轮（六格混排排序）

素材：`round2/<prompt_id>/1.mp4 … 6.mp4`，13 个目录，共 78 段。编号和格号的对应在 `blind_map.json` 的 `rounds.round2.map[prompt_id].slots`，例如 `{"1":"M4","2":"M2",...}`。评审时**不要看映射表**。

每段按三个维度各打 1–5 整分：

| 维度 | 看什么 |
|---|---|
| quality | 清晰度、噪点、形变、闪烁 |
| motion | 运动是否自然、有无卡顿或拖影 |
| adherence | 是否照 prompt 说的做 |

产物 `round2/scores.csv`，列固定为 `prompt_id,anon_id,quality,motion,adherence,reviewer`；`anon_id` 就是文件名去掉 `.mp4`（`1`–`6`）。脚本按 `slots` 反查格号，再算每格三维均值与总分，按总分排名，并算区间型 alpha。

---

## 8. 步骤七：第三轮（域内概念召回）

素材：`round3/in_domain_sunset_01/{1..6}.mp4` 与 `in_domain_sunset_02/{1..6}.mp4`，共 12 段。只问一件事：这段里**有没有出现日落**（暖光、低角度太阳、天空色温）。是记 1，否记 0。

产物 `round3/scores.csv`，列 `prompt_id,anon_id,sunset_present,reviewer`。脚本按 `rounds.round3.map[prompt_id].slots` 反查格，算每格召回率，再比较高数据量格（≥30 段）与低数据量格（≤3 段）的均值：高档格召回明显低于低档，就是过训的信号，要回退训练步数。

---

## 9. 步骤八：门槛检查与结论写法

协议里的三条验收线，出数之后逐条对照：

| 轮次 | 指标 | 门槛 | 出处 |
|---|---|---|---|
| 轮 1 | 最佳格 adherence_win_rate | ≥ 0.75 | blind-eval-protocol.md 验收线 |
| 轮 2 | 最佳格三维总分（满分 15） | 比 M1 至少高 2 分 | 同上 |
| 轮 2 | 与 CLIP self_cosine 排序的 Spearman | ≥ 0.6 | 同上 |
| 轮 3 | 高数据量格召回 | 不低于低数据量格 | 否则判过训 |
| 速度 | 124 帧格 s/step | < 20 | 同上 |

结论写进 `docs/experiments/stage2-blind-eval.md`，必须包含：素材版本与 seed、评审人数量、每轮有效对数与 invalid 数、每格胜出率与 alpha、门槛是否通过、以及一句「结论只覆盖本批素材」的范围声明。胜出率的分母是**有效对**（lora_win + base_win + tie），不是 78。

---

## 10. 步骤九：收尾

- `blind_map.json` 打分结束前不给评审人看，结束后随结论一起公开；**任何时候都不要改它**，改了前面所有分数就废了。
- 本机 `out/h3-matrix/blind_final/` 是 4 格定稿轮（M6/F1/F2/F3，52 对），和本目录（6 格 M1–M6，78 对）是两批素材，分数不能混着算。要评定稿轮就复制本文目录结构单独走一遍。
- product 上只看、只读，不要杀那边的进程（当时 GPU 利用率 100%，有别的任务在跑）。
- 产物归档：`round1/scores.csv`、`round2/scores.csv`、`round3/scores.csv`、`blind_stats.json`、结论 markdown 一起提交；`out/` 在 gitignore 里，分数若要长期留存就复制一份到 `docs/experiments/` 附件目录。

---

## 11. 常见坑

| 现象 | 原因 | 处理 |
|---|---|---|
| 统计报告里 R1 全是 invalid、胜出率 n/a | `choice` 列为空 | 用播放页打分并导出，不要手抄 |
| 播放页视频不显示 | 用了 `round1/pair001/A.mp4` 这种短路径 | 真实目录名是 `pair001_in_domain_sunset_01_M1`，以 `blind_map.json` 的键为准 |
| 打完 78 对但统计只有 52 对 | 用了定稿轮 4 格的 `scores.csv` | 两批素材分开 |
| CSV 打不开 / 中文乱码 | Excel 默认按本地代码页 | 用 `utf-8-sig` 读，或直接文本编辑器 |
| 同一对被两个人打分导致胜出率虚高 | 每行都计入分母 | 脚本按行统计，多人评审要看 alpha 与一致性，必要时先按人分开出数 |
| 看视频时觉得「都一样」就跳过 | 跳过等于 invalid | 不确定就选 tie，tie 是有效判定 |

---

## 12. 待办清单

- [ ] 按第 2 节在本机重跑一次完整性核对，确认仍是 156/156。
- [ ] 安排 2 名评审人，各用第 3 节播放页打完 78 对，导出 `scores_reviewer-*.csv`。
- [ ] 按第 5 节合并成 `round1/scores.csv`，检查 `pairs == 78`。
- [ ] 按第 7 节打 R2（13×6 段，三维 1–5），写 `round2/scores.csv`。
- [ ] 按第 8 节打 R3（2×6 段，0/1），写 `round3/scores.csv`。
- [ ] 按第 6 节跑统计，按第 9 节对门槛，写 `docs/experiments/stage2-blind-eval.md`。
- [ ] 把分数与结论归档，公开映射表。

---

## 变更记录

| 版本 | 日期 | 变更 |
|---|---|---|
| v1.0 | 2026-12-04 | 初稿 |
| v1.1 | 2026-12-04 | 修正轮2/轮3 真实目录（13×6 段、2×6 段，不是 4 段）；统计命令改成 `--blind-dir`；协议文件名改为带连字符；补身份隐藏说明、离屏渲染自测结果与 invalid 归因 |
