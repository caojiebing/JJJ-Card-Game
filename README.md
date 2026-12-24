# JJAdvisor · 出牌助手

针对 PC 微信「JJ斗地主」小程序窗口（窗口标题 `JJ斗地主`）的 Windows 桌面辅助工具。通过**屏幕截图识别**牌局，结合 DouZero 胜率模型给出**叫分 / 出牌建议**，并实时统计余牌、提示潜在炸弹。

工具只读取画面、不模拟点击、不修改游戏进程，也不注入任何游戏内存。

> 当前版本：V6.8（窗口标题「出牌助手 V6.8」）

## 功能

- **叫分建议**：叫分阶段根据 17 张手牌评估牌力，给出「建议叫 N 分 / 建议不叫」。
- **出牌建议**：识别手牌、左右两家出牌与地主位置后，用 DouZero WP 模型（纯 NumPy 推理，无需 PyTorch）计算最优动作，输出「出 …」「建议过牌」「要不起」。
- **记牌器**：逐轮跟踪已出牌，按 `王 2 A K Q J 10 9 8 7 6 5 4 3` 显示余牌；与游戏自带余牌条交叉校验，某点数余牌满 4 张（王满 2 张）时提示「可能有炸弹」。
- **局面识别**：自动判断地主（红帽/灰发特征）、回合状态（叫分 / 出牌 / 要不起 / 等待）、托管遮挡等异常状态。
- **手动试算**：在详情面板手动输入手牌与桌面牌，离线试算建议。
- **截图分析**：打开一张牌局截图（jpg/png/bmp）离线复盘。
- **本地采集与微调**（可选）：采集稳定牌面样本 → 人工复核 → CPU 微调识别模型，验证超过基线才启用。

## 工作原理

```
JJ斗地主窗口截图 (Win32 PrintWindow / 前台 ImageGrab)
        │
        ▼
牌面识别：模板匹配 (vision.read) + Darknet YOLO 检测 (jj_recognition)
地主 / 回合状态 / 余牌条 / 对手余牌 (vision.landlord / turn_state / counter)
        │
        ▼
多帧投票确认 (Vote) → 牌局状态机 (Advisor，含历史冲突恢复)
        │
        ▼
策略引擎 (engine.suggest)：
  合法动作生成 (upstream DouZero GameEnv)
  + 必胜收尾 / 保炸弹 / 顶地主单牌等规则修正
  + LSTM+MLP 胜率模型 NumPy 推理 (data/*.npz)
        │
        ▼
tkinter 置顶小窗：建议、余牌、出牌记录
```

## 环境要求

- Windows（依赖 `user32` / `gdi32` 截图接口）
- Python 3.9+（官方安装包自带 tkinter）
- 依赖库：`numpy`、`opencv-python`、`Pillow`
- Git 子模块 `upstream`（DouZero 规则与观测代码，运行时必需）

## 快速开始

```bat
git clone --recursive <仓库地址>
cd JJJ
pip install numpy opencv-python pillow
python advisor.py
```

已克隆但缺少子模块时：

```bat
git submodule update --init
```

然后：

1. 在 PC 微信中打开「JJ斗地主」小程序，窗口不要最小化；
2. 助手窗口自动置顶显示在屏幕右上角，识别到牌局后给出建议；
3. 游戏窗口需切到前台才能抓到完整画面（后台抓取失败时会提示「请将游戏切到前台」）。

## 使用说明

| 操作 | 说明 |
| --- | --- |
| `F8` / 「暂停」 | 暂停 / 恢复实时识别 |
| `F9` / 「详情」 | 展开 / 收起详情面板 |
| 地主下拉框 | 自动识别失败时可手动指定「我 / 左家 / 右家」 |
| 手牌 / 左家 / 右家输入框 + 「试算」 | 手动输入牌面离线计算（输入会自动暂停实时识别） |
| 「打开截图」 | 选择牌局截图做离线分析 |
| 「重置」 | 清空当前牌局状态 |
| 出牌记录表 | 点击某一行可查看该轮三家出牌 |
| 模型下拉框 | 切换「V6 微调 / 原模型 / 本次训练」识别模型 |

**牌面记法**：`3`–`9`、`T`=10、`J` `Q` `K` `A`、`2`、`X`=小王、`D`=大王（`10` 也可直接输入）。

**状态提示**：`等待发牌`、`识别中`、`等待确认地主`、`牌面不清，请核对`、`托管中，手牌被遮挡`、`等待打开 JJ斗地主` 等；余牌栏显示 `估算` / `简版 · 估算` 时表示与游戏计数未完全对齐，仅供参考。

## 本地采集与模型微调

1. 详情面板勾选「本地采集」：稳定且去重后的牌面样本自动保存到
   `%LOCALAPPDATA%\JJAdvisor\samples`（最多 250 条，仅保存牌桌区域，不含桌面与窗口标题）。
2. 「复核」：逐条确认样本标注是否正确。
3. 「训练」：CPU 微调 Darknet 模型分类通道（`train_jj.py`），在验证牌行上与 V6 基线对比；
   **只有超过基线**才会在本次运行启用新模型，否则保持不变。

## 打包发布

使用 PyInstaller 生成单文件 exe（需先安装 `pyinstaller`，且子模块 `upstream` 已就位）：

```bat
pyinstaller JJAdvisor-v6.8.spec
```

产物为 `dist\JJAdvisor-v6.8.exe`，`data/` 模型与许可文件已随包内置，目标机器无需 Python 环境。

## 目录结构

| 路径 | 说明 |
| --- | --- |
| `advisor.py` | 程序入口：tkinter 界面、实时扫描调度、牌局状态机 `Advisor`、多帧投票 `Vote` |
| `engine.py` | 策略引擎：DouZero 模型 NumPy 推理、叫分评估、`suggest` 出牌建议、规则修正 |
| `vision.py` | 窗口截图、模板法牌面识别、地主 / 回合状态判定 |
| `jj_recognition.py` | Darknet YOLO 牌面检测（改自 jjdouzeroAuto，见 `data/NOTICE.txt`） |
| `counter.py` | 记牌器：余牌条 / 对手余牌数字识别、余牌统计与炸弹提示 |
| `samples.py` | 本地样本采集（可选、去重、只存牌桌区域） |
| `review.py` | 样本复核界面 |
| `train_jj.py` | 识别模型 CPU 微调与验证 |
| `templates.py` / `prepare*.py` | 模板与训练数据准备脚本 |
| `verify*.py` / `replay61.py` | 开发验证脚本：识别、叫分、策略、记牌、录像回放等 |
| `data/` | 模型权重（`*.npz`、`cards*.weights`）、字形模板、许可文件 |
| `upstream/` | Git 子模块：DouZero_For_HappyDouDiZhu（规则 / 观测代码） |
| `JJAdvisor-*.spec` | 各版本 PyInstaller 打包配置 |

## 第三方代码与许可

- **DouZero**（[kwai/DouZero](https://github.com/kwai/DouZero)，Apache-2.0）：
  胜率模型与规则基础，经 [tianqiraf/DouZero_For_HappyDouDiZhu](https://github.com/tianqiraf/DouZero_For_HappyDouDiZhu)
  以子模块 `upstream` 引入，许可文本见 `upstream/LICENSE`。
- **jjdouzeroAuto**（[pumpkinjw/jjdouzeroAuto](https://github.com/pumpkinjw/jjdouzeroAuto)）：
  牌面检测模型与识别代码来源，`jj_recognition.py` 为其本地化改写；
  许可与改动说明见 `data/JJ-LICENSE.txt`、`data/Auto_JJ2-LICENSE.txt`、`data/NOTICE.txt`。
- `data/cards-v6.weights` 为本地微调产物，`data/*.npz` 为 NumPy 格式模型权重与字形模板。

## 免责声明

本项目仅供学习与研究计算机视觉、牌类游戏 AI 之用。请遵守游戏平台规则与相关法律法规，使用产生的一切后果由使用者自行承担。