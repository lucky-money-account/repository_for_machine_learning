# Diffusion · 扩散模型（从零实现）

从「预测噪声」的直觉到 U-Net / CFG / Latent Diffusion 的工程落地。原理与代码对照见 [`diffusion.md`](./diffusion.md)。

## 内容

- `Diffusion_basic.py` —— 无条件 DDPM（CIFAR-10 32×32）：U-Net + ε 预测、训练循环、从纯噪声采样。
- `Classifier_free_guidance_diffusion.py` —— 类别条件版本：FiLM 注入条件、CFG 训练（10% 条件 dropout）、Cosine 噪声调度。
- `Diffusion_with_upsampler.py` —— 两阶段生成：DDPM 先出 32×32，再用 SRNet 4× 放大到 128×128。
- `mini_stable_diffusion.py` —— 迷你 Latent Diffusion：AE 压缩到 8×8 潜空间、文本 Cross-Attention、在潜空间去噪。
- `Classifier-free Guidance explanation.ipynb` —— CFG 采样与逐行讲解（`p_mean_variance` / `forward`）。
- `codeblock_explanation.ipynb` —— 基础 DDPM 代码逐块解释（约 1 MB，含图）。
- `diffusion.md` —— 学习笔记：前向 / 反向过程、U-Net 拆解、CFG、工程技巧（Cosine / EMA / 方差选择）、走向 DiT。
- `DiT-学习笔记.md` —— DiT 图文笔记：patchify、adaLN-Zero、条件注入、CFG，以及视频 DiT 的时空 token 与 factorized attention；配图在 `assets/dit/`。
- `SampledImgs/` —— 生成的 32×32 与 128×128（SR）效果样例。
- `Mini_SD_Output/` —— 迷你 SD 的文生图输出样例（cat / truck）。

## 说明

- 数据集（CIFAR-10，约 163MB）与训练权重（`*.pt` / `*.pth`）体积过大，不随仓库提供；样例图、笔记与代码随仓库提供。
- 运行环境：PyTorch（`d2l` conda 环境）+ Jupyter Notebook。

## 关键点

- 前向加噪**一步到位**：$x_t=\sqrt{\bar\alpha_t}\,x_0+\sqrt{1-\bar\alpha_t}\,\epsilon$，训练时不要写 for 循环。
- 反向采样 = 预测均值 + 加方差；最后一步（t=0）不加噪声，保证像素纯净。
- 条件注入不是拼在输入层，而是逐 ResBlock 注入：类别走 FiLM 加性，文本走 Cross-Attention。
- CFG 采样要跑两次网络；训练时必须做 condition dropout，否则无条件分支是瞎的。
- 本目录的 `.py` 只有 CFG 的**训练**，CFG 的**采样**在 `Classifier-free Guidance explanation.ipynb`。
