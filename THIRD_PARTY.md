# 第三方组件与模型来源

项目新增代码依据 [AGPL-3.0](LICENSE) 提供。本文件列出上游来源，保留各组件的版权和许可，不将第三方作品重新标为项目原创。

| 内容 | 来源和说明 |
| --- | --- |
| DouZero 游戏、观测与网络代码 | [kwai/DouZero](https://github.com/kwai/DouZero)，[Apache-2.0](licenses/DouZero-Apache-2.0.txt)。本项目的适配器、HTTP 服务、叫分和实体牌桌逻辑单独实现。 |
| 三个座位的 WP 预训练权重 | 本地来源记录指向 [pineoncellar/DouZero_API](https://github.com/pineoncellar/DouZero_API)，该项目标注 Apache-2.0。保留原始张量和三角色命名。 |
| 普通牌检测 | [Md Faruk Alam，realtime-poker-card-detection-jetson](https://github.com/farukalamai/realtime-poker-card-detection-jetson)，保留 [MIT 通知](licenses/52-card-MIT.txt)。上游说明列出 [Playing Cards 数据集](https://universe.roboflow.com/augmented-startups/playing-cards-ow27d/dataset/4)。此处不提供训练集。 |
| 视觉推理与权重 | [Ultralytics](https://github.com/ultralytics/ultralytics)，见 [AGPL-3.0](https://www.ultralytics.com/license)。两份检测模型的检查点均含 AGPL-3.0 标注。joker_best.pt 来自项目提供的单类角标训练。发布时将训练绝对路径替换为相对标识，逐项核对张量字节未变。 |
| 识别特征与音频 | 以项目提供的样本提取大小王及桌布特征，未附整套实拍照片。背景音乐由 [合成脚本](tools/music.py) 生成。报牌选择接收设备上安装的本地语音，未附 Windows 系统合成语音包。 |
| 便携环境 | [CPython Windows 3.12.10 嵌入版](https://www.python.org/downloads/release/python-31210/) 及列于 requirements-lock.txt 的第三方包。Python 许可见运行包 runtime/LICENSE.txt。保留各包 *.dist-info 下的许可证、元数据与模块内声明。NVIDIA Python 管理模块的声明在 pynvml.py 顶部。系统 VC++ 组件见 [Microsoft](https://learn.microsoft.com/zh-cn/cpp/windows/latest-supported-vc-redist)。 |

## 依赖源码

可按 [依赖版本表](requirements-lock.txt) 在 [PyPI](https://pypi.org/) 对照各项目及其源分发。主要上游包括 [PyTorch](https://github.com/pytorch/pytorch)、[TorchVision](https://github.com/pytorch/vision)、[NumPy](https://github.com/numpy/numpy)、[OpenCV Python](https://github.com/opencv/opencv-python)、[Pillow](https://github.com/python-pillow/Pillow) 和 [cv2-enumerate-cameras](https://pypi.org/project/cv2-enumerate-cameras/)。便携包按推理用途精简了缓存、开发头文件和静态链接库。Windows 相机采集采用 DirectShow。

引用 DouZero 研究时请参见 [Zha 等，DouZero: Mastering DouDizhu with Self-Play Deep Reinforcement Learning，ICML 2021](https://proceedings.mlr.press/v139/zha21a.html)。
