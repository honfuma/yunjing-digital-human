# 第三方组件与许可说明

本项目自身代码采用 MIT License。以下第三方组件不包含在本仓库中，或仅通过脚本在用户本机下载/安装，其版权与许可归各自作者所有。

| 组件 | 用途 | 许可 | 来源 |
| --- | --- | --- | --- |
| MuseTalk 1.5（TMElyralab） | 神经口型推理管线 | MIT | https://github.com/TMElyralab/MuseTalk |
| sd-vae-ft-mse（Stability AI） | VAE 编码/解码 | MIT | https://huggingface.co/stabilityai/sd-vae-ft-mse |
| Whisper（OpenAI） | 音频特征提取 | MIT | https://github.com/openai/whisper |
| face-parsing.PyTorch（zll） | 人脸解析蒙版 | MIT | https://github.com/zllrunning/face-parsing.PyTorch |
| OBS Virtual Camera | 虚拟摄像头驱动（可选，不随仓库分发） | GPL-2.0 | https://github.com/obsproject/obs-studio |
| PyTorch / torchvision / torchaudio | 深度学习运行时 | BSD-3-Clause | https://pytorch.org |
| OpenCV、Pillow、NumPy、edge-tts、pyvirtualcam 等 | Python 运行依赖 | 各自开源许可 | 见 `requirements.txt` / PyPI |

## 模型权重提示

MuseTalk 模型权重由上游单独发布，下载与使用须遵守上游的模型许可和使用条款；本仓库不重新分发权重文件。MuseTalk 的 NOTICE 提到其权重训练涉及 HDTF 与私有数据集，商业化使用前请自行确认上游条款。

## 内置演示形象

`assets/avatars/` 下的三个内置形象为 AI 生成的演示素材，仅用于展示界面与推理链路。若用于商业发布，请自行确认肖像、商标及平台内容合规要求，或替换为你拥有权利的形象素材。
