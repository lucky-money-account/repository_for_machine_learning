# 生成式 AI 之旅 · Journey

Journey 是仓库里的**里程碑模块**：把一路学过的模型串成一棵树。每个「果实」是一个学完并真正写过代码的模型，对应仓库里的一个分支或文件；树枝之外还没点亮的部分，是接下来想走的方向。

它不替代笔记，而是一张地图 —— 从 D2L 的基础到扩散模型与 DiT，能一眼看到走过哪里、下一站在哪。

## 在线体验

- 真实树交互页：<https://lucky-money-account.github.io/journey.html> —— 果实可点击，直接跳到对应分支
- 交互树源码：[`journey/index.html`](./index.html)
- 真实树照片素材：[`journey/assets/tree.jpg`](./assets/tree.jpg)，来自 Pexels photo 36620792（Pexels License，免费使用）
- 模块说明：本文件 `journey/README.md`（与树上的点亮状态同步）

## 已点亮的三条主线

### 1. 基础：D2L 与神经网络骨架

- **D2L 主线**（[`main`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/main)）：[`notes/`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/main/notes) 的知识点与心得 + [`practice/`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/main/practice) 的手写练习，覆盖 ch02 预备知识 → ch03 线性网络 → ch04 MLP → ch05 深度学习计算 → ch06 CNN，另有 [ch17 GAN](https://github.com/lucky-money-account/repository_for_machine_learning/tree/main/practice/ch17-生成对抗网络) 专题；[`utils/`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/main/utils) 把反复用到的训练与可视化封装成工具。
- **神经网络骨架**（[`Neural-Network`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/Neural-Network)）：`神经骨架.md` 把激活函数、优化器、损失、正则化、评价指标串成一条线，是后面读任何生成模型代码的底子。
- **最早的动手实践**（[`kNN`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/kNN)）：kNN 手写数字 OCR，`digits.png` 92.56%、MNIST 97.71%，第一次体会预处理对结果的影响。
- **图像处理启蒙**（[`PBLF-Image-Processing`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/PBLF-Image-Processing)）：OpenCV 视频逐帧处理与 YOLOv8n 人物识别，建立「图像就是张量」的直觉。

### 2. GAN：从无条件生成到图像翻译

| 里程碑 | 关键收获 | 仓库位置 |
| :--- | :--- | :--- |
| **DCGAN 动漫头像** | 100 维噪声经转置卷积生成 64×64 头像；谱归一化 + 标签平滑稳定训练 | [`GAN/DCGAN-anime-faces`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/GAN-research/GAN/DCGAN-anime-faces) |
| **DCGAN 狗图 + FID** | 自实现 FID / MiFID / KID / IS / Precision-Recall 评估；按 FID 曲线而非 loss 判断训练，FID 433 → 91.2 | [`GAN/dog-fid`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/GAN-dog-fid/GAN/dog-fid)，迭代记录见 [PROGRESS.md](https://github.com/lucky-money-account/repository_for_machine_learning/blob/GAN-dog-fid/GAN/dog-fid/PROGRESS.md) |
| **CycleGAN 黑发 ⇄ 金发** | 非配对图像翻译：循环一致损失 + PatchGAN，InstanceNorm 适配 batch_size=1 | [`GAN/CycleGAN`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/GAN-CycleGAN/GAN/CycleGAN)，说明见 [README](https://github.com/lucky-money-account/repository_for_machine_learning/blob/GAN-CycleGAN/GAN/CycleGAN/README.md) |

GAN 系列遵循「一项目一分支」：母分支 [`GAN-research`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/GAN-research) 只放索引与基线，每个项目从它切出独立分支。

### 3. 生成式 AI：VAE → Diffusion → DiT

| 里程碑 | 关键收获 | 仓库位置 |
| :--- | :--- | :--- |
| **VAE** | 从 ELBO 推导到代码：μ / σ 编码、重参数化、高斯 KL 闭式解；用 μ 的方向做潜空间属性编辑（加 / 摘眼镜） | [`VAE`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/VAE)，介绍见 [VAE/README.md](https://github.com/lucky-money-account/repository_for_machine_learning/blob/VAE/VAE/README.md)，推导见 [VAE--从数学理论开始](https://github.com/lucky-money-account/repository_for_machine_learning/blob/VAE/VAE/VAE--从数学理论开始-修正.md) |
| **HVAE（分层 VAE）** | 多层潜变量与多层 ELBO：把每一层看成一组条件分布与 KL，也是「扩散 = 编码器固定的分层 VAE」的数学桥 | [VAE/分层VAE.md](https://github.com/lucky-money-account/repository_for_machine_learning/blob/VAE/VAE/分层VAE.md) |
| **Diffusion** | 无条件 DDPM → 类别条件 + CFG → SRNet 4× 上采样 → mini Latent Diffusion（VAE 潜空间 + 文本 Cross-Attn） | [`Diffusion`](https://github.com/lucky-money-account/repository_for_machine_learning/tree/Diffusion)，路线见 [Diffusion/README.md](https://github.com/lucky-money-account/repository_for_machine_learning/blob/Diffusion/Diffusion/README.md)，原理见 [diffusion.md](https://github.com/lucky-money-account/repository_for_machine_learning/blob/Diffusion/Diffusion/diffusion.md) |
| **DiT** | 把扩散主干从 U-Net 换成 Transformer：VAE 潜空间 + patchify + adaLN-Zero 条件注入，理解「概率模型」与「函数逼近器」可以分开 | [`Diffusion/DiT-学习笔记.md`](https://github.com/lucky-money-account/repository_for_machine_learning/blob/Diffusion/Diffusion/DiT-学习笔记.md)（图文结构笔记，含配图） |

> **HVAE** 的完整笔记已收录在 VAE 分支的 [`VAE/分层VAE.md`](https://github.com/lucky-money-account/repository_for_machine_learning/blob/VAE/VAE/分层VAE.md)；它与 VAE、Diffusion 在同一张图上，是理解 T 层扩散的桥。

## 还没点亮的枝头

- **VQ-VAE / VQ-GAN（离散潜空间）** —— 把连续潜变量换成码本里的离散 token，生成从「回归」变成「选择」；这是自回归图像生成和很多多模态系统的地基。
- **Transformer 从零 / 自回归图像生成（VAR、MaskGIT）** —— DiT 已经用上 Transformer，但目标仍是噪声预测；补上 token 生成，才能比较自回归与掩码生成两条路线的取舍。
- **DDIM / Flow Matching / Rectified Flow** —— 少步采样的本质是换一条从噪声到数据的路径；这几条线是现代快速采样的主干。
- **Consistency / LCM / 蒸馏加速** —— 一步或少步生成决定落地成本，也能反过来检验对扩散过程的理解。
- **Video DiT / 世界模型（Sora、Open-Sora、CogVideoX）** —— 时间维度进入注意力后，生成开始从「出图」走向「模拟世界」，是 DiT 最自然的延伸。
- **多模态条件（MMDiT、ControlNet、文本-图-视频）** —— 只靠一句文本不够可控；理解条件如何注入结构，才能做真正可用的生成系统。
- **3D 生成 / Diffusion Policy / 机器人** —— 生成模型不只出图：3D 资产、动作序列与策略学习是同一套概率建模换一个数据域，也是与具身智能的接口。
- **评估与 Scaling（FID / FVD、compute-optimal）** —— 做过 FID 曲线，就更容易理解「训练技巧」与「规模法则」如何共同决定最终效果。

## 写在最后

这棵树不是待办清单，而是对已经走过的路的复盘：从 kNN 的一次最近邻投票，到 VAE 的 ELBO、Diffusion 的噪声预测，再到 DiT 把图像变成 token 序列 —— 每一步都在回答同一个问题：怎样让机器学会一个分布。树还会继续长，新的果实会挂到现在这些枝头上；在那之前，先把已有的每一颗讲清楚。
