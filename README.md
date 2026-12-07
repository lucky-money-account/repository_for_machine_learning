# 动手学深度学习（PyTorch）· 学习仓库

以《动手学深度学习》（Dive into Deep Learning，PyTorch 版）为主线，记录从 kNN、GAN、生成式模型到强化学习的学习路径。仓库用**分支**组织不同方向：`main` 是 D2L 的笔记、练习与工具函数，其余分支各自承载一个专题；此外还有一个把已学模型串起来的 **Journey 里程碑模块**。

## 快速入口

| 入口 | 地址 | 说明 |
| :--- | :--- | :--- |
| 个人主页 | <https://lucky-money-account.github.io/> | 项目与学习记录的总入口 |
| 生成式 AI 旅程树 | <https://lucky-money-account.github.io/journey.html> | 真实树交互页，点亮的果实可跳到对应分支 |
| 博客 | <https://lucky-money-account.github.io/blog/> | 长文笔记与阶段性总结 |
| 强化学习笔记 | <https://lucky-money-account.github.io/blog/post.html?p=rl-bellman> | 贝尔曼方程及其变种（`Reinforcement-Learning` 分支） |
| 分支索引 | 见下方[分支地图](#分支地图) | 10 个分支 + `main` 上的 Journey 模块 |

## 分支地图

| 分支 | 方向 | 内容 | 状态 |
| :--- | :--- | :--- | :---: |
| [`main`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/main) | D2L 主线 | `notes/` 笔记、`practice/` 练习（ch02–ch06、ch17）、`utils/` 工具函数，以及 `journey/` 里程碑模块 | 持续更新 |
| [`main/journey`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/main/journey) · [在线版](https://lucky-money-account.github.io/journey.html) | 生成式 AI 里程碑 | 交互树 `journey/index.html` + 说明 [`journey/README.md`](journey/README.md)，把已学模型串成路线 | 已上线 |
| [`kNN`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/kNN) | 机器学习起步 | kNN 手写数字 OCR：`digits.png` 92.56%、MNIST 97.71%，含多种预处理对照实验 | 已完成 |
| [`Neural-Network`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/Neural-Network) | 神经网络基础 | `神经骨架.md`：激活函数 / 优化器 / 损失函数 / 正则化 / 评价指标 | 已完成 |
| [`PBLF-Image-Processing`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/PBLF-Image-Processing) | 图像处理（课程） | Git 入门、视频逐帧处理、YOLOv8n 人物识别、图像分类延伸实验 | 已完成 |
| [`GAN-research`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/GAN-research) | GAN 母分支 | 系列索引与路线图；基线项目 DCGAN 动漫头像（100 维噪声 → 64×64） | 母分支 |
| [`GAN-dog-fid`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/GAN-dog-fid) | GAN 生成 + 评估 | DCGAN 狗图，自实现 FID / MiFID / KID / IS 评估系统，FID 从 433 降到 91.2 | 已完成 |
| [`GAN-CycleGAN`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/GAN-CycleGAN) | 非配对图像翻译 | CycleGAN 黑发 ⇄ 金发（CelebA，256×256），模型与数据流水线已跑通，正在调参 | 进行中 |
| [`VAE`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/VAE) | 生成模型 | 卷积 VAE（眼镜人脸）与 AE 对照、ELBO / 重参数化推导、潜空间属性编辑、分层 VAE（HVAE）笔记 | 已完成 |
| [`Diffusion`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/Diffusion) | 扩散模型 | DDPM → 类别条件 + CFG → SRNet 4× 上采样 → mini Latent Diffusion；另含 DiT 图文笔记 | 已完成 |
| [`Reinforcement-Learning`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/Reinforcement-Learning) | 强化学习 | 贝尔曼方程笔记；动态规划、蒙特卡洛、TD、SARSA / Q-learning 与 DQN 的后续实验 | 进行中 |

> `journey/` 是 `main` 上的模块而非独立分支；表中其余每行对应 GitHub 上的一个实际分支。分支链接均指向各分支根目录。

## 生成式 AI 学习路线

从 D2L 的基础（线性网络、MLP、CNN）出发，先用手写实现的 GAN 练习生成：DCGAN 动漫头像 → DCGAN 狗图并用 FID 量化每一步改进 → CycleGAN 非配对翻译。之后转入显式建模概率的生成模型：VAE（ELBO、重参数化、潜空间编辑）→ 分层 VAE 的思路 → Diffusion（DDPM、CFG、SRNet 4× 上采样、mini Latent Diffusion）→ DiT（把 U-Net 换成 Transformer）。

```
D2L 基础
  → GAN（DCGAN → FID 评估 → CycleGAN）
    → VAE / HVAE
      → Diffusion（DDPM → CFG → SRNet 4× → mini-LDM）
        → DiT（Diffusion Transformer）
```

这条路线在 [Journey](https://lucky-money-account.github.io/journey.html) 上是一棵树：已点亮的果实对应仓库里的分支与文件，未点亮的枝头是下一站。模块说明见 [`journey/README.md`](journey/README.md)。

## 仓库结构（main）

```
.
├── notes/                          # 笔记
│   ├── 知识点/                     # 章节知识点梳理（概念、公式、易错点）
│   ├── 学习心得/                   # 各章学习后的反思与总结
│   ├── 综合题实战笔记/             # 综合题完整解题过程（对话式整理）
│   └── 特定模块深入讲解/           # 公式推导 / 逐行精讲 PDF
├── practice/                       # 练习（Jupyter Notebook）
│   ├── ch02-预备知识/
│   ├── ch03-线性神经网络/
│   ├── ch04-多层感知机/
│   ├── ch05-深度学习计算/
│   ├── ch06-卷积神经网络/
│   └── ch17-生成对抗网络/
├── utils/                          # 自建工具函数
│   ├── preprocessing.py            # 通用数据预处理
│   ├── train.py                    # 训练流程封装
│   ├── visualization.py            # 可视化工具
│   └── README.md
├── journey/                        # 生成式 AI 里程碑模块
│   ├── README.md                   # 路线说明
│   └── index.html                  # 交互式树（在线版见上方入口）
└── README.md
```

## 分支约定

各分支**独立演进、没有共同历史**（root commit 不同）：每个学习方向可以自由试错、互不干扰，也不会互相拖累。新增专题时直接开一个孤儿分支即可。

GAN 系列遵循「**一项目一分支**」：`GAN-research` 是母分支，只维护系列索引、目录约定与已完成项目的基线，不放具体实验过程；每个项目从它切出独立分支，完成后按需合回。

```bash
git switch GAN-research
git switch -c GAN-<project-name>
```

> `practice/ch17-生成对抗网络/` 属于 D2L 课程练习，保留在 `main`；独立 GAN 项目见 `GAN-research` 系列。

## D2L 模块说明与学习进度

### notes/

| 目录 | 内容 |
| :--- | :--- |
| `知识点/` | ch02–ch05 与 ch17 的章节知识点：概念、关键公式、易错点 |
| `学习心得/` | ch02–ch05 每章学习后的反思总结，记录理解难点与收获 |
| `综合题实战笔记/` | 综合题完整解题过程，含思路推导与踩坑记录（成都房价回归） |
| `特定模块深入讲解/` | 3 份 PDF：softmax 回归公式推导、softmax 从零实现逐行精讲、成都房价完整流程与预处理分析 |

### practice/

按章节组织的练习 notebook，每章包含若干分节小练习（`exNN-*.ipynb`）与综合题（`综合题-*.ipynb`）。练习均在 Jupyter 中完成并保留运行结果。

### utils/

自建工具函数，供各章练习复用：

- `preprocessing.py` — 通用数据预处理函数
- `train.py` — 训练流程封装（设备选择、网络构建、损失、评估、训练循环）
- `visualization.py` — 可视化工具（loss 曲线、网格预测、3D 曲面、Animator 动画等）

### 学习进度

| 章节 | 主题 | 知识点 | 学习心得 | 练习 |
| :--: | :-- | :--: | :--: | :--: |
| ch02 | 预备知识（张量、广播、自动微分等） | ✅ | ✅ | ✅ |
| ch03 | 线性神经网络（线性回归、softmax） | ✅ | ✅ | ✅ |
| ch04 | 多层感知机（MLP、过拟合、正则化） | ✅ | ✅ | ✅ |
| ch05 | 深度学习计算（参数管理、模型保存） | ✅ | ✅ | ✅ |
| ch06 | 卷积神经网络（卷积、池化、LeNet） | — | — | ✅ |
| ch17 | 生成对抗网络 GAN（专题） | ✅ | — | ✅ |

> 已完成 ch02–ch06 的核心内容，并额外完成 ch17 生成对抗网络专题（含 DCGAN 拓展）。

## 环境说明

- Python 3.10
- PyTorch（CUDA 版，支持 GPU 训练）
- Jupyter Notebook
- 依赖：`torch`、`torchvision`、`d2l`、`matplotlib`、`numpy`、`pandas` 等

## 说明

- 本仓库仅包含学习相关的有效文件（笔记、练习、工具函数、Journey 页面），不包含数据集、模型权重与缓存文件；各分支 README 会说明数据来源与放置方式。
- 练习中的 `solutions/` 答案、`.ipynb_checkpoints/`、`__pycache__/` 等均已排除。
