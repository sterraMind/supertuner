# 训练机资源快照记录

版本：v1.0（2026-12-04）
用途：记录进入 GPU 或磁盘阶段之前的资源状态。快照只描述采集时刻，不替代开工前复查。

## 采集命令

```bash
ssh -o BatchMode=yes product "nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader; df -h /mnt/vdb /; free -h"
```

## 2026-12-04 16:19 Asia/Shanghai

| 项 | 值 |
|---|---|
| GPU | RTX 4090，已用 498 MiB / 24564 MiB，利用率 0% |
| /mnt/vdb | 196G，已用 179G，剩余 7.0G，使用率 97% |
| / | 49G，已用 30G，剩余 17G，使用率 65% |
| 内存 | 94GiB，已用 18GiB，可用 74GiB |

结论：GPU 空闲，但 /mnt/vdb 只剩 7.0G。此时不适合启动新的 H3 训练、长视频分块缓存或新权重下载。根分区 17G 剩余也不能容纳 41.5GB 权重。

## 历史状态

- 2026-12-01：/mnt/vdb 约 32G 剩余，musubi 与 VBench 环境安装后。
- 2026-12-04 上午：/mnt/vdb 14G 剩余，musubi 速度对照启动前。
- 2026-12-04 16:19：/mnt/vdb 7.0G 剩余。

后续动作必须先获得磁盘空间，再启动占用 /mnt/vdb 的任务。删除文件或进程之前需要向用户说明对象、理由和影响，并获得明确批准。