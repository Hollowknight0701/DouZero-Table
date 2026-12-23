# DouZero 实景牌桌

用一台 USB 摄像头、一副扑克牌和 Windows 电脑记录三人斗地主。网页在本机运行，摄像头读取实体牌，玩家确认后推进牌局。本地 DouZero 按已知手牌和公开出牌记录给出建议。

**[下载 Windows x64 离线便携版](https://github.com/Hollowknight0701/DouZero-Table/releases/latest/download/DouZero-Table-Windows-x64.zip)**　·　[版本与 SHA-256 校验值](https://github.com/Hollowknight0701/DouZero-Table/releases/latest)　·　[安装及排错](RUN.md)

## 在另一台电脑上运行

1. 用 Windows 10 或 11 的 64 位 x86 电脑下载上方 ZIP。GitHub 的 **Code → Download ZIP** 是开发用源码包，运行环境在 Releases 便携包中。
2. 将压缩包**完整解压**到可写的短路径，例如 `D:\Cards\`。打开其中的 `DouZero-Table` 文件夹。
3. 接上摄像头，关闭其他占用摄像头的软件，双击 **Start.cmd**。首次加载请保留启动窗口。默认浏览器会打开 [本机牌桌](http://127.0.0.1:18787/)。
4. 网页右上角点 **关闭服务** 会释放摄像头并保留进度。仅关闭浏览器标签页时后台仍在运行，再次双击即可回到牌桌。

便携包内含 CPU 推理环境、前端页面、两份视觉权重和三份 DouZero 权重。无需另装 Python、Node.js、CUDA 或前端开发工具。运行时无需登录和联网。若系统缺少 VC++ 运行库，请先看 [运行指南](RUN.md)。本版仅提供 Windows x64 包，macOS、Linux 和 Windows ARM 尚未验证。

## 一局怎样进行

| 阶段 | 操作 |
| --- | --- |
| 初始手牌 | 摆出我方 17 张，每张露出完整点数与花色，大小王尽量露出一整列 JOKER。可分批确认。 |
| 叫分 | 核对首叫玩家与上家所在的画面方向。按顺序不叫或叫更高的 1、2、3 分。三家不叫则重发。叫分提示使用规则估算。 |
| 底牌 | 确定地主后展示三张底牌。确认后系统按身份分配手牌。 |
| 出牌 | 清走该出牌区的旧牌，放好当前动作。识别后核对并点“出牌”或“不出”。轮到我方时显示建议。识别错误可手动修正或撤回。 |
| 结算 | 记入三家积分、胜负场次和胜率。“对局记录”可查看每局身份、底分、炸弹、胜方及得分。清零后新起一组，历史仍保留。 |

摄像头优先匹配 Logitech C270。普通桌面也可以拖动鼠标框选区域，或选“恢复全画面”。自动定位针对项目桌布，换桌布、镜头或牌面后请重新核对。实测重点为 C270 的 1280 × 720 画面。

## 数据保存在本机

首次运行在程序目录生成 `data/`。其中 `session-live.json` 保存当前进度与累计分，`rounds.sqlite3` 保存逐局结算，`startup.log` 记录启动诊断。若需迁移自己的进度，先关闭服务，再将整个 `data` 文件夹备份到新版本对应位置。覆盖前先保留目标机器原有数据。

每局历史记录的粒度是结算摘要。当前对局存档可包含手牌及出牌序列，历史库未逐手记录模型建议及采纳情况。发布包不带个人牌局、相机录像、账号、训练集或真实样本。页面内的源码链接仅在主动点击时访问 GitHub。

## 开发与复现实验

安装 64 位 Python 3.12 及其 Windows 启动器后，双击 **Setup.cmd** 联网建立虚拟环境并自测，然后双击 **Start.cmd**。也可以在仓库根目录执行以下 PowerShell 命令。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B tests\smoke.py
.\Start.cmd
```

[requirements-lock.txt](requirements-lock.txt) 记录本次便携版的具体包版本，便于复核依赖。若要在相同平台精确重建，可在干净虚拟环境中将安装命令的 requirements.txt 替换为 requirements-lock.txt。自测使用临时数据库与模拟画面，覆盖模型加载、网页、识别接口、叫分、决策、首手出牌和 SQLite，不会向真实战绩写入测试结果。

[研究脚本](src/research/) 支持固定发牌、分座位对照和点数误差注入。具体命令和便携包构建方式见 [RUN.md](RUN.md)。发布前使用 8 组先前用于开发的照片进行回放，牌面与已有 54 张标签一致。这只用于回归检查，无法估计新环境准确率。决策存在失误可能，建议人工核对。

## 目录与许可

- `src/table/index.html` 是完整本地前端，`desk.py` 负责摄像头和本地 HTTP 服务，`launch.py` 负责单实例启动。
- `src/table/auction.py`、`engine.py`、`ledger.py` 分别负责叫分和结算、规则和策略、历史记录。
- `src/poker.py`、`src/vision.py` 和 `src/table/{live,mat,detail,quick}.py` 负责识别、分区与多帧投票。
- `src/table/models/` 包含推理权重，重要文件摘要见 [assets.sha256](assets.sha256)。

本项目新增代码按 [GNU AGPL v3](LICENSE) 发布。请保留 [第三方声明](THIRD_PARTY.md) 及各组件原有许可。用于个人学习、研究和参与者知情同意的实体牌局。
