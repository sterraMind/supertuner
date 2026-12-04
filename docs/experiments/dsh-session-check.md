# dsh 会话检查记录

版本：1.0（2026-12-04）。用户要求检查同目录下的 dsh 会话，本文件记录检查结果，避免下次再重复排查。

## 检查了什么

检查了三处，分别是 `C:\Users\jaggar\Projects\dsh`、`C:\Users\jaggar\Projects\dsh-session-marker`，以及 `C:\Users\jaggar\Projects\supertuner\.tmp-run` 下的会话目录。

## 结论

| 位置 | 是什么 | 是否需要处理 |
|---|---|---|
| `Projects\dsh` | 空目录 | 不需要。它不是会话目录，里面没有任何会话文件。 |
| `Projects\dsh-session-marker` | 会话状态标记工具的项目仓库（npm 包 dsh-session-status-marker，1.4.0） | 不需要。它是用户自己的工具，跟 supertuner 的会话无关。 |
| `supertuner\.tmp-run\session-16a0240f` | 某次会话的 pytest 临时目录（engine-pytest-tmp 六个、hf-cache、uv-cache） | 可清理。806 个文件全是测试与缓存的中间产物，没有结论数据。 |
| `supertuner\.tmp-run\session-6a82313b` | 盲评统计会话（blind_map.json、scores.csv、report_all30.md） | 保留。报告里 R1 大部分对被判无效，只有 2 对被评，见「盲评状态」一节。 |
| `supertuner\.tmp-run\f1f1ec17` | 另一份盲评统计（h3_blind_scores.csv、report.md） | 保留。结论同 session-6a82313b。 |
| `supertuner\.tmp-run\handover` | 早期会话的交接摘要（digest.txt 283KB、session.jsonl 70MB） | 保留。是同一项目早期会话的交接记录，不是新指令。 |
| `supertuner\.tmp-run\blindtest` | 盲评试跑（4 个文件） | 保留。 |

## 盲评状态

两份报告（session-6a82313b 与 f1f1ec17）结论一致：

- 轮 1 遵循度 A/B：F1 有 1 个 base 胜、12 个无效；F2 有 1 个平、12 个无效；F3 与 M6 共 13 个无效。胜出率无法计算。
- 轮 2 质量排序：只有 M6 一条被评（画质 4、运动 3、遵循 5，总分 12/15），其余格没有被评。
- 轮 3 概念召回：F1 0.000、F2 0.500、F3 0.000、M1 0.000、M6 0.000，f1f1ec17 报告还记 F2 0.500。样本太小，不能下结论。

判断：人工盲评实际没有做完。素材（eval/blind/round1 78 对、R2 13 条、R3 2 条）齐全，但评审人只对极少数对被打分，其余被记为「无效」。要把盲评跑完，需要让评审人按 index.html 评分页把 78 对全部打完并导出 CSV，再用 blind_eval_stats.py 重算。

## 给后续会话的提示

- 检查 dsh 会话时，真正要看的是 `supertuner\.tmp-run` 下的 session-* 与 handover 目录，不是 `Projects\dsh`（那个是空目录）。
- 盲评报告在 `.tmp-run\session-6a82313b\report_all30.md` 与 `.tmp-run\f1f1ec17\report.md`，两份结论一致。
- `session-16a0240f` 里的 806 个文件是 pytest 与缓存的中间产物，可以整体删除，不影响任何结论。
