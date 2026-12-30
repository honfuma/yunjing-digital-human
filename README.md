# 云镜数字人直播助手（Yunjing Digital Human）

一个在 Windows 本地运行的数字人直播 / 口播工具：浏览器控制台 + 虚拟摄像头 / 透明背景输出，支持精灵口型、MuseTalk 神经口型、脚本 TTS、音频/视频驱动与直播包装。

> 当前版本：**v2.1.3**  
> 适用系统：Windows 10 / 11 64 位  
> 开源协议：MIT（第三方组件见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）

## 功能特性

- **内置 3 个数字人形象**：林知夏、陈启明、小迪；支持上传自定义形象（PNG / JPG / WebP）。
- **精灵口型**：轻量实时口型、眨眼、呼吸与轻微摆动，纯 CPU 可用。
- **MuseTalk 神经口型（可选）**：基于 MuseTalk 1.5，在 NVIDIA 显卡上本地推理，RTX 4060 Ti 8GB 实测有效语音帧约 25 fps，显存约 2.2 GB。
- **驱动方式**：脚本试播、上传音频 / 视频、实时摄像头动作捕捉、待机。
- **直播画面包装**：标题、副标题、品牌角标、滚动字幕条、弹幕、商品卡切换。
- **输出能力**：
  - 1280×720 / 1920×1080 实时预览；
  - 虚拟摄像头（需本机安装 OBS Virtual Camera 模块）；
  - 透明背景：预览棋盘格、RGBA PNG 截图；虚拟摄像头/直播采集走纯色绿幕抠像；
  - 浏览器透明源页面 `/stage.html`。
- **内置任务队列与进度条**：依赖安装、模型下载、形象预计算、试播验证均可在界面查看进度。

## 环境要求

- Windows 10 / 11（64 位）
- Python **3.11**（主环境）
- FFmpeg（建议加入 PATH）
- 可选：NVIDIA 显卡（8GB 显存以上体验较好）+ Python **3.10**（神经口型独立环境）

> 神经口型与主程序必须分环境：主环境是 Python 3.11 + NumPy 2.x；MuseTalk 使用独立的 Python 3.10 环境（`neural-venv`）并锁定 NumPy 1.23.5 / torch 2.0.1+cu118。

## 快速开始

```powershell
git clone https://github.com/honfuma/yunjing-digital-human.git
cd yunjing-digital-human

# 安装主程序依赖（Python 3.11）
py -3.11 -m pip install -r requirements.txt

# 启动（或双击 启动云镜数字人.bat）
py -3.11 app.py
```

浏览器会自动打开 `http://127.0.0.1:8765/`。首次启动可选择内置形象并试播。

### 虚拟摄像头（可选）

仓库**不内置** OBS Virtual Camera 的二进制模块，避免直接分发第三方驱动。需要使用虚拟摄像头时，任选一种：

1. 安装 OBS Studio 并启用其 Virtual Camera，按 `tools/install_virtual_camera.ps1` 的说明将 `obs-virtualcam-module64.dll` / `obs-virtualcam-module32.dll` 放到 `vendor/obs-virtualcam/` 后运行 `安装虚拟摄像头.bat`；
2. 或直接使用预览画面 / `/stage.html` / 透明 PNG 截图接入你的直播或合成工具。

## 神经口型引擎（MuseTalk 1.5，可选）

模型权重较大（约 4.4 GB），不随仓库分发。可在界面「大模型」页按向导安装，也可以手动执行：

```powershell
# 1) 创建独立 Python 3.10 环境
py -3.10 -m venv neural-venv

# 2) 安装 PyTorch cu118 与神经依赖（详见 requirements-neural.txt 头部注释）
# 3) 下载 MuseTalk 源码与权重（界面按钮或脚本）
#    源码会下载到 neural-engine/MuseTalk，权重到 models/
```

界面中的操作顺序：

1. 环境自检；
2. 安装依赖；
3. 下载模型（支持国内镜像与断点续传）；
4. 对当前形象执行「形象预计算」；
5. 点击「试播验证」，确认帧率、显存和首帧延迟；
6. 试播达标后再开播。

相关脚本：`tools/download_unet_fast.py`、`tools/download_torch_wheels.ps1`。

## 目录结构

```text
.
├─ app.py                     # 本地 HTTP 服务与控制台后端
├─ stage_window.py            # 纯净直播画面窗口
├─ core/
│  ├─ assets.py               # 形象素材与默认文案
│  ├─ camera.py               # 虚拟摄像头输出
│  ├─ drivers.py              # TTS / 音频 / 视频 / 动作驱动
│  ├─ lipsync.py              # 音频口型与时间轴
│  ├─ neural_engine.py        # MuseTalk 神经口型推理与融合
│  ├─ neural_install.py       # 独立神经环境安装与模型下载
│  ├─ neural_manager.py       # 神经 worker 管理与任务
│  ├─ neural_worker.py        # 独立推理子进程
│  ├─ renderer.py             # 画面渲染、包装与透明输出
│  ├─ store.py                # 状态与配置持久化
│  └─ textdrive.py            # 文本/语音口型驱动
├─ web/                       # 浏览器控制台（原生 HTML/CSS/JS）
├─ assets/avatars/            # 内置演示数字人形象
├─ tests/                     # 单元测试
└─ tools/                     # 维护与下载脚本
```

## 透明背景说明

- 预览页与「截图」支持真透明（RGBA PNG）。
- 虚拟摄像头、窗口采集等传统视频链路不携带 Alpha 通道，透明模式下会输出纯色绿幕（默认 `#00FF00`），供直播软件做色度键抠像。
- 若直播平台/合成软件支持透明通道素材，可直接使用透明 PNG 或浏览器源。

## 测试

```powershell
py -3.11 -m unittest discover -s tests -p "test_*.py"
```

部分神经引擎测试使用 fake torch，不依赖真实显卡；真实 MuseTalk 推理需要按上文安装神经环境与权重。

## 合规提示

- 使用 AI 数字人直播/发布内容，请遵守所在平台规则及《人工智能生成合成内容标识办法》，按要求添加 AI 生成内容标识。
- 部分平台（如淘宝直播公域）要求使用其服务市场入驻的数字人服务；请先确认平台规则，不要使用本项目绕过平台审核或规避处罚。
- 本项目不附属于任何直播平台，也不对第三方模型权重、字体、驱动或平台规则的可用性作担保。

## 许可证

本项目代码采用 [MIT License](LICENSE)。内置演示形象为 AI 生成的演示素材；第三方组件与模型的版权归各自作者所有，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
