# DiT：把扩散模型的 U-Net 换成 Transformer

我最初对 DiT 的兴趣，来自一个很具体的困惑：扩散模型明明可以把任何东西当作输入，为什么主干网络几乎总是 U-Net？卷积的局部性、多尺度下采样和 skip connection 确实很适合图像，但它们也像是一种先验，规定了模型“应该怎样看”一张图。DiT 做的事情说起来很简单——把 U-Net 换成 Transformer——但真正让我觉得有意思的，是换掉之后，图像必须以另一种方式被“讲”给模型听。

CSDN 上那篇[《一文详解 DiT 模型》](https://blog.csdn.net/A1233242/article/details/149250857)把这件事拆得很清楚：DiT 并没有发明新的扩散过程，它沿用 DDPM 的加噪、去噪与噪声预测目标，只是把负责逼近噪声/分数函数的网络换成了 patch-based Transformer。这个视角很重要，因为一旦把“概率模型”和“函数逼近器”分开，很多看似复杂的设计就都有了解释。

## 把图像变成一句话

Transformer 只认识 token 序列，于是第一步不是设计网络，而是回答：一张图怎么变成序列？

DiT 借用 Latent Diffusion 的做法，先用预训练 VAE 把 256×256×3 的图像压到 32×32×4 的 latent。空间尺寸缩小了 8 倍，通道数变成 4，随后在这个潜空间里做扩散。接着是 patchify：把 32×32 的 latent 按 p×p 的不重叠小块切开，每一块线性投影成一个 d 维 token。如果 latent 的边长是 I、patch 的边长是 p，那么 token 数为

$$
T=(I/p)^2.
$$

p=2 时是 16×16=256 个 token；p=4 时是 8×8=64 个；p=8 时只剩 4×4=16 个。这个数字并不是无关紧要的细节，因为 self-attention 的成本大致随 token 数的平方增长，patch 减半会让序列长度变成四倍，主干的 Gflops 随之明显上涨。读 DiT 论文时我一开始只盯着“模型有多大”，后来才意识到 patch size 也是模型容量的一部分：它决定了模型在同样的 Transformer 宽度下能看到多细的纹理。

![图 1：DiT 的一次训练前向](assets/dit/fig01_pipeline.svg)

*图 1：一次训练前向。图像先经 VAE 变成 latent，patchify 后加上位置编码，再与时间步、类别（或文本）条件一起进入 DiT blocks；最终由 FinalLayer 输出与 latent 同形状的噪声预测。*

除了 patch，位置信息也必须补回来。DiT 给 token 加上固定的二维 sin-cos 位置编码，形状与 patch 网格对应；否则 Transformer 会把打乱顺序的 patch 当成同一张图。读到这里我才真正理解 ViT 与 DiT 的相似之处：它们都把图像变成“词的序列”，只不过 ViT 用 CLS token 做分类，DiT 用整个序列去预测噪声。官方实现里，`PatchEmbed` 负责切块与投影，`DiTBlock` 负责重复的 Transformer 计算，`FinalLayer` 把隐藏状态映射回每个 patch 对应的像素（latent）向量——一个完整的扩散主干被拆成了几段非常朴素的代码。

![图 2：patchify 与 token 数](assets/dit/fig02_tokenization.svg)

*图 2：patch 越小，token 越多。p 从 4 减到 2，序列长度从 64 变成 256，attention 成本随之放大约 16 倍。*

## 一个 Block 里，条件从哪里进来

如果只有图像 token，DiT 就是一个普通的 ViT。扩散模型真正需要的是“现在走到第几步”以及“要生成什么”。DiT 论文比较了三种把条件送进 Transformer 的方式，这个对比本身就是一篇很好的结构设计课。

最直接的是 in-context conditioning：把时间步和类别（或文本）的 embedding 当作额外的 token，拼在图像 token 序列前面，让 self-attention 自然地去混合它们，最后再把条件 token 去掉。这种做法几乎不改变 Transformer 模块，额外计算也可以忽略。另一种是 cross-attention：图像 token 作为 query，条件 token 作为 key 和 value，插入一个专门的多头交叉注意力层。它更“显式”，也是 Stable Diffusion 等文生图模型熟悉的写法，但论文里提到这类模块会带来大约 15% 的额外 Gflops。

DiT 最终选用的是第三种：adaLN-Zero。它没有再往序列里加 token，也没有加一个新的注意力层，而是让条件去调制每个 block 的 LayerNorm。具体来说，时间步嵌入和类别嵌入相加得到 c，再由一个小 MLP 从 c 生成六组参数——shift、scale 和 gate，分别作用于 self-attention 分支和 MLP 分支：

$$
\operatorname{adaLN}(h,c)=\gamma(c)\odot\frac{h-\mu}{\sigma}+\beta(c),
$$

$$
h\leftarrow h+g_{\mathrm{msa}}(c)\cdot\operatorname{MSA}\bigl(\operatorname{adaLN}(h,c)\bigr),
$$

$$
h\leftarrow h+g_{\mathrm{mlp}}(c)\cdot\operatorname{MLP}\bigl(\operatorname{adaLN}(h,c)\bigr).
$$

真正妙的是“Zero”：门控参数和 block 最后的输出层都被零初始化，于是训练一开始每个 block 都近似恒等映射，整个网络先学会“不改变输入”，再逐渐学会去噪。深层 Transformer 难训，很大程度上是因为残差分支一开始就在制造扰动；adaLN-Zero 用一次初始化把这件事按住了。它还有一个很实际的好处——条件在每个 block 里都被重新提醒一次，而不只是在输入层出现一下。

![图 3：一个 DiT Block 的数据流](assets/dit/fig03_block.svg)

*图 3：条件 c 只通过 adaLN 调制 LayerNorm，主干仍然是标准的 MSA 和 MLP；门控与输出零初始化让 block 在训练初期接近恒等映射。*

读三种方案的对比时，我最大的感受是：条件不是越早、越直接地拼进输入就越好。in-context 让条件变成了序列的一部分，优点是不改结构，缺点是条件与图像 token 混在一起，模型需要自己学会区分；cross-attention 把条件单独拎出来做查询，表达力强但更贵；adaLN-Zero 则把条件降维成一组调制参数，用极小的代价在每个 block 反复“提醒”主干。没有哪一种绝对优越，但 adaLN-Zero 在“效果、开销、训练稳定性”三者之间找到了一个很舒服的位置。

## 训练目标没有变，变的是函数逼近器

把主干换掉以后，扩散的数学几乎没有改动。前向过程仍然是一步加噪：

$$
z_t=\sqrt{\bar\alpha_t}\,z_0+\sqrt{1-\bar\alpha_t}\,\epsilon,
\qquad \epsilon\sim\mathcal N(0,I),
$$

训练目标仍然是让网络预测这一步加入的噪声：

$$
\mathcal L=\mathbb E_{z_0,\epsilon,t}\Bigl[\bigl\|\epsilon-\epsilon_\theta(z_t,t,c)\bigr\|^2\Bigr].
$$

DiT 论文里那句“DiT = DDPM + Transformer”说的就是这个意思：噪声 schedule、时间步采样、反向高斯、采样器都还是原来那一套，只是 $\epsilon_\theta$ 从 U-Net 变成了 Transformer。生成时从纯噪声出发，调用同一个网络 T 次，每一步都预测噪声、算均值、加一点方差，最后把 latent 交给 VAE decoder 还原成图像。官方代码把模型 `models.py` 与扩散 `gaussian_diffusion.py`、时间步重采样 `respace.py`、采样脚本 `sample.py` 分开，这种分层也让我第一次能清楚地区分“我在改网络”还是“我在改采样过程”。

条件生成时还多了一个熟悉的技巧：classifier-free guidance。训练时以一定概率把类别扔掉，让同一个网络同时学会有条件和无条件预测；采样时把两者按比例外推：

$$
\hat\epsilon_{\mathrm{cfg}}
=\epsilon_\theta(z_t,t,\varnothing)
+s\bigl(\epsilon_\theta(z_t,t,c)-\epsilon_\theta(z_t,t,\varnothing)\bigr).
$$

s 越大，条件的影响越强、图像越“贴题”，但多样性会下降，过大还会出现过饱和和色块。DiT 论文报告的最大模型 DiT-XL/2 在 ImageNet 256×256 上把 FID 做到了 2.27，并把“增加 Gflops 能持续改善生成质量”作为核心实验结论之一。这里有一个容易忽略的前提：DiT 的 scaling 不是单纯把参数堆大，而是同时改变 Transformer 的深度/宽度和 patch size；token 数、attention 成本与模型容量是一起变化的。只看参数量，很难解释它为什么在这个任务上比 U-Net 更“可扩展”。

## 走向视频：时间维上的 token

图像 DiT 解决的是“把二维 latent 变成序列”，视频则要把时间也塞进同一个序列。[《Video Generation with AI: Working with Diffusion Transformers and Multimodal Learning》](https://www.tenlong.com.tw/products/9798341653344)把这个问题放到了更完整的系统里：视频不是多张图简单堆叠，模型需要在帧与帧之间建立可学习的依赖，同时理解文本、首帧图像甚至音频这些不同模态的条件。

沿着 DiT 的思路，最自然的做法是把每一帧的 latent 也 patch 化，得到 $F\times T_s$ 个时空 token，其中 $F$ 是帧数、$T_s$ 是每帧的空间 token 数。如果直接对所有 token 做全时空 self-attention，复杂度会变成 $O((F\cdot T_s)^2)$，分辨率或时长稍微增加就会爆掉。于是很多视频 DiT 采用 factorized attention：先在每一帧内部做空间注意力，再在相同空间位置之间做时间注意力，复杂度大约是 $O(F\cdot T_s^2 + T_s\cdot F^2)$。这像是把三维的注意力拆成两个二维问题，用结构换效率。

![图 4：视频 DiT 的时空 token 与 factorized attention](assets/dit/fig04_video.svg)

*图 4：视频被拆成“帧 × 空间 patch”的时空 token；空间注意力负责帧内结构，时间注意力负责同一位置跨帧的一致性。*

除了注意力，视频生成还要处理一些图像里不存在的问题：时间位置编码怎么加、3D VAE 如何在时间维压缩、首帧条件如何保证画面从第一帧开始就对、文本条件用 cross-attention 还是调制、以及如何评价“运动是否自然”而不只是单帧是否清晰。这本书把这些工程选择放在同一个框架里讨论，让我意识到视频 DiT 并不是“图像 DiT 加一维”那么简单；它更像是在 token budget、时间一致性和多模态条件之间做系统设计。

## 一点个人的理解

这次学 DiT，最大的收获不是记住某个模块的名字，而是把“扩散模型”和“主干网络”这两层彻底分开了。以前看到 U-Net 里的 skip connection、下采样和 GroupNorm，会下意识觉得它们就是扩散模型的一部分；现在再看，它们只是某一种函数逼近器的实现细节。换掉 U-Net 之后，扩散的加噪、噪声预测、采样和 CFG 都还在原地，真正变化的是模型如何组织空间信息、如何注入条件、以及如何随着算力增长而扩展。

adaLN-Zero 大概是这次最让我意外的一处设计。它没有增加任何“看起来很厉害”的模块，只是把条件变成 LayerNorm 的调制参数，再用零初始化让每个 block 从恒等映射开始。可就是这两个小动作，让 Transformer 能稳定地堆深，并且让条件在每一层都被温和地提醒。相比之下，in-context 和 cross-attention 更像是“把条件塞给模型”，而 adaLN-Zero 是在“让模型自己决定每一步要怎么用条件”。

当然，我也还留着几个没完全想清楚的问题：文本条件用 cross-attention 和 adaLN 调制各自的边界在哪里；视频里 factorized attention 的时间位置编码应该如何设计；以及当 token 数、分辨率和时长一起变化时，怎样系统地评价一个视频 DiT 的“扩展性”。这些问题可能要在把官方实现真正跑起来、把生成结果逐帧看过去之后，才会有更具体的答案。至少现在，再看扩散模型的架构图时，我不会再把 U-Net 当成默认选项了。

