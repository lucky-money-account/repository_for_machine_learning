# Diffusion · 扩散模型（从零实现）

本分支 `Diffusion` 记录扩散模型（路线甲 · 站 E）的学习与实践：从无条件 DDPM 出发，逐步加入类别条件与无分类器引导（CFG）、SRNet 4× 上采样，最后搭出迷你 Latent Diffusion。

## 目录结构

```
Diffusion/
├── README.md                                   # 本目录说明
├── diffusion.md                                # 学习笔记：前向 / 反向、U-Net 拆解、CFG、工程技巧、走向 DiT
├── Diffusion_basic.py                          # 无条件 DDPM（CIFAR-10 32×32）
├── Classifier_free_guidance_diffusion.py       # 类别条件 + CFG 训练 + Cosine 调度
├── Diffusion_with_upsampler.py                 # DDPM 生成 32×32 → SRNet 4× 放大到 128×128
├── mini_stable_diffusion.py                    # 迷你 Latent Diffusion：VAE 潜空间 + 文本 Cross-Attn
├── Classifier-free Guidance explanation.ipynb  # CFG 采样与逐行讲解
├── codeblock_explanation.ipynb                 # 基础 DDPM 代码逐块解释（含图）
├── SampledImgs/                                # 32×32 / 128×128 生成效果样例
└── Mini_SD_Output/                             # 迷你 SD 的文生图输出样例
```

## 学习路线

```
无条件 DDPM（CIFAR-10 32×32）
  → 类别条件 + CFG（Classifier-free Guidance）
  → SRNet 4× 上采样（两阶段生成）
  → 迷你 Latent Diffusion（VAE 潜空间 + 文本 Cross-Attn）
```

## 说明

- 数据集（CIFAR-10，约 163MB）与训练权重（`*.pt` / `*.pth`，单个 20MB–930MB）体积过大，不随仓库提供。
- 运行环境：PyTorch（`d2l` conda 环境）+ Jupyter Notebook。
- 本分支为**孤儿分支**，与仓库 `main` 没有共同历史，互不影响。
- 各文件的详细说明见 [`Diffusion/README.md`](./Diffusion/README.md)，原理与代码对照见 [`Diffusion/diffusion.md`](./Diffusion/diffusion.md)。
