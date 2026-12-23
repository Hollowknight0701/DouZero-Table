# 运行、自测和发布

## Windows 便携版

- 领取 [DouZero-Table-Windows-x64.zip](https://github.com/Hollowknight0701/DouZero-Table/releases/latest/download/DouZero-Table-Windows-x64.zip)，完整解压到本地短路径。建议留出 2 GB 以上可用磁盘空间。
- 在资源管理器双击 `Start.cmd`。必要时手动打开 http://127.0.0.1:18787/ 。此地址只在启动服务的同一台电脑可用。
- 解压后可右击 `Start.cmd`，选择“发送到 → 桌面快捷方式”。请保留整个文件夹。
- 原创背景音乐随包提供。浏览器第一次收到点击后启用音频。报牌选择浏览器可访问的本机中文语音，未安装时保留提示音。可在 Windows 语言和语音设置中安装中文语音后重启浏览器。
- 建议在程序运行前先安装常用系统更新。若提示 `MSVCP140.dll`、`VCRUNTIME140.dll` 或缺少相关组件，可从 [Microsoft 官方说明](https://learn.microsoft.com/zh-cn/cpp/windows/latest-supported-vc-redist) 安装 x64 运行库后重试。

### 检查下载与环境

在下载目录运行第一条命令，将结果与同一 Release 中的 .sha256 文件比对。第二条在解压后的程序根目录执行。

```powershell
Get-FileHash .\DouZero-Table-Windows-x64.zip -Algorithm SHA256
.\runtime\python.exe -B tests\smoke.py
```

仅从可信来源取得模型和运行包。程序会加载 PyTorch 模型，替换前需核对来源。

### 摄像头与桌布

默认优先使用名称含 C270 的 DirectShow 设备，其次使用第一台摄像头。多摄像头时先关闭服务，在程序根目录用 PowerShell 列出设备编号并指定需要的编号。示例中的 1 可替换，环境变量只影响当前窗口启动的进程。

```powershell
.\runtime\python.exe -B -c "import cv2;from cv2_enumerate_cameras import enumerate_cameras;print([(c.index,c.name) for c in enumerate_cameras(cv2.CAP_DSHOW)])"
$env:DOUZERO_CAMERA = "1"
.\Start.cmd
```

固定镜头，尽量俯拍，让牌角避开反光。空间有限时可按手牌、底牌、出牌区依次移动桌布。上家在画面哪一侧应在首叫前选好。自动定位看不到白线和区域文字时，在预览里拖选需要识别的区域，确认后留意下一手的扫描范围。花色冲突时只在点数核对无误后使用忽略花色选项。

### 排错

| 现象 | 处理 |
| --- | --- |
| 双击后没有网页 | 先解压全部文件，确认文件夹可写，查看启动窗口与 data/startup.log。若端口已有旧版运行，先通过旧网页关闭服务。 |
| 没有预览 | 检查 Windows 摄像头隐私设置中的桌面应用权限，关闭占用相机的会议软件和其他牌桌，再核对编号。 |
| 识别到旧牌 | 清理当前轮对应区域，将点数与花色完整露出。也可重扫或手动修正。 |
| 下载源码后没有 runtime | 直接改用 Release 便携 ZIP，或按 README 安装源码依赖。 |
| 更新版本 | 关闭旧版服务，备份 data，解压新版到新目录，按需复制旧 data。不同电脑的统计不会自动合并。 |

## 可重复的电脑模拟

在便携包根目录执行下列命令。源码环境可将 runtime\\python.exe 换成 .venv\\Scripts\\python.exe。默认写入 src/research/pilot，重跑前请备份先前结果。

```powershell
.\runtime\python.exe -B src\research\benchmark.py --deals 100 --seed 20261222
.\runtime\python.exe -B src\research\rank_noise.py
```

前者将相同牌局按五套策略组合模拟，W 是当前权重，B 默认为简单规则策略。固定地主并跳过叫分、摄像头和人工确认。计分按模拟环境的每炸翻倍，不含实战叫分或春天。后者模拟首个决策点的点数错误，关注建议变化。两者均与真实战绩分开。

## 维护者重建便携包

在干净的 Windows x64 克隆目录中安装对应版本依赖，再下载 [Python 3.12.10 官方嵌入包](https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip)。工具会核对该文件的 SHA-256。请先提交你准备发布的变更，确保工作树干净。下方命令使用尚不存在的 dist/runtime 目录。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
.\.venv\Scripts\python.exe -B tools\runtime.py python-3.12.10-embed-amd64.zip dist
.\.venv\Scripts\python.exe -B tools\package.py dist\runtime dist\DouZero-Table-Windows-x64.zip
```

发布工具按 Git 已跟踪文件清单打包源码，附加运行环境和校验文件。发布前检查包内不含私人数据和凭据，并将 ZIP 解压到另一目录，运行 smoke.py。重新构建可因时间戳、依赖分发包等因素产生不同的文件哈希。
