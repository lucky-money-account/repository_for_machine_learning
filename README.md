# VAE · 变分自编码器（从零实现）

本分支记录变分自编码器的学习与实践：从 AE 对照到卷积 VAE，再到 ELBO / 重参数化推导与潜空间属性编辑；另含分层 VAE（HVAE）的概念与实验笔记。

## 目录

- `VAE/README.md` —— 子目录说明与文件导览
- `VAE/VAE_basic.ipynb` —— 卷积 VAE（眼镜人脸数据集，256×256）
- `VAE/AE.ipynb` —— 普通自编码器（MNIST），作为 VAE 的对照
- `VAE/VAE--从数学理论开始-修正.md` —— ELBO / 重参数化 / 高斯 KL 闭式解推导
- `VAE/分层VAE.md` —— 分层 VAE：多层 ELBO 与「扩散 = 编码器固定的分层 VAE」的桥
- `VAE/test/` —— 潜空间属性编辑（加 / 摘眼镜）的输入与结果示例

## 说明

- 数据集（`Images/`，约 466MB）与训练权重（`model/VAEglasses.pth`，约 253MB）体积过大，不随仓库提供。
- 运行环境：PyTorch（`d2l` conda 环境）+ Jupyter Notebook。
- 文件级说明见 [`VAE/README.md`](./VAE/README.md)；与 Diffusion / DiT 的衔接见仓库 main 分支的 [`journey/README.md`](https://github.com/lucky-money-account/repository_for_machine_learning/blob/main/journey/README.md)。
