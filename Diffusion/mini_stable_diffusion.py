import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms

################################
#          Tokenizer           #
################################
# 1. 极简 Tokenizer
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
vocab = ["<pad>", "a", "photo", "of"] + class_names
word2idx = {w: i for i, w in enumerate(vocab)}
max_seq_len = 8  # 最大文本长度


def tokenize(label):
    """将标签转化为 token IDs"""
    text = f"a photo of a {class_names[label]}"
    tokens = [word2idx.get(w, 0) for w in text.split()]
    # 补齐到 max_seq_len
    tokens = tokens + [0] * (max_seq_len - len(tokens))
    return torch.tensor(tokens[:max_seq_len])


class TextEncoder(nn.Module):
    """极简 Transformer 文本编码器"""

    def __init__(self, vocab_size, dim=128, depth=2):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_seq_len, dim) * 0.02)

        # 使用 PyTorch 自带的 TransformerEncoderLayer
        encoder_layer = nn.TransformerEncoderLayer(d_model=dim, nhead=4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

    def forward(self, x):
        # x: [B, seq_len]
        x = self.embedding(x) + self.pos_embedding
        return self.transformer(x)  # 输出: [B, seq_len, 128]

##############################
#     VAE(actually AE)       #
##############################
#We use AE because of the industrial reliance on AE
class MiniVAE(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder: 32x32 -> 16x16 -> 8x8
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(32, 4, 3, stride=2, padding=1) # 输出 [B, 4, 8, 8] 的潜变量
        )
        # Decoder: 8x8 -> 16x16 -> 32x32
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(4, 32, 4, stride=2, padding=1), nn.SiLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Tanh() # 输出 [-1, 1]
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z)

##################################
#     Model with cross_attn      #
##################################
class CrossAttnBlock(nn.Module):
    """图像作为 Q，文本作为 K, V"""

    def __init__(self, in_channels, context_dim=128, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads

        self.norm = nn.GroupNorm(32, in_channels)  # 稳定训练

        # 图像侧 Q
        self.q_proj = nn.Conv2d(in_channels, in_channels, 1)
        # 文本侧 K, V
        self.k_proj = nn.Linear(context_dim, in_channels)
        self.v_proj = nn.Linear(context_dim, in_channels)

        self.out_proj = nn.Conv2d(in_channels, in_channels, 1)

    def forward(self, x, context):
        # x: [B, C, H, W] 图像特征 (比如 8x8)
        # context: [B, seq_len, context_dim] 文本特征
        B, C, H, W = x.shape

        h = self.norm(x)
        q = self.q_proj(h)  # [B, C, H, W]
        q = q.view(B, self.num_heads, self.head_dim, H * W).permute(0, 1, 3, 2)  # [B, heads, HW, head_dim]

        k = self.k_proj(context)  # [B, seq_len, C]
        k = k.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, heads, seq_len, head_dim]

        v = self.v_proj(context)
        v = v.view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)  # [B, heads, seq_len, head_dim]

        # Attention: [B, heads, HW, seq_len]
        attn = torch.matmul(q, k.transpose(-1, -2)) * (self.head_dim ** -0.5)
        attn = F.softmax(attn, dim=-1)

        out = torch.matmul(attn, v)  # [B, heads, HW, head_dim]
        out = out.permute(0, 1, 3, 2).reshape(B, C, H, W)
        out = self.out_proj(out)

        return x + out  # 残差连接

# 把 CrossAttn 插入到你原有的 ResBlock 里

class ResBlockWithCrossAttn(nn.Module):
    def __init__(self, in_ch, out_ch, tdim, context_dim=128, dropout=0.1):
        super().__init__()
        # 原有的 ResBlock 组件
        self.block1 = nn.Sequential(nn.GroupNorm(32, in_ch), nn.SiLU(), nn.Conv2d(in_ch, out_ch, 3, padding=1))
        self.temb_proj = nn.Sequential(nn.SiLU(), nn.Linear(tdim, out_ch))    #SiLU is Swish Function
        self.block2 = nn.Sequential(nn.GroupNorm(32, out_ch), nn.SiLU(), nn.Dropout(dropout),
                                    nn.Conv2d(out_ch, out_ch, 3, padding=1))

        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

        # 核心新增：交叉注意力
        self.cross_attn = CrossAttnBlock(out_ch, context_dim=context_dim)

    def forward(self, x, temb, context):
        h = self.block1(x)
        h += self.temb_proj(temb)[:, :, None, None]
        h = self.block2(h)
        h = h + self.shortcut(x)

        # 注入文本条件
        h = self.cross_attn(h, context)
        return h


######################################
#         main model                 #
######################################
import os
import math
from tqdm import tqdm
from torchvision.utils import save_image


class TimeEmbedding(nn.Module):
    """正弦/余弦时间步编码，和你在 U-Net 里写的一样"""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb


class MiniUNet(nn.Module):
    """
    完整的 U-Net 骨架，专门处理 VAE 压缩后的 4通道 8x8 潜变量。
    """

    def __init__(self, in_channels=4, base_dim=128):
        super().__init__()
        # 时间步编码
        self.time_embed = nn.Sequential(
            TimeEmbedding(base_dim),
            nn.Linear(base_dim, base_dim * 4),
            nn.SiLU(),
            nn.Linear(base_dim * 4, base_dim * 4)
        )
        self.conv_in = nn.Conv2d(in_channels, base_dim, 3, padding=1)

        # --- 下采样路径 ---
        # 8x8 -> 8x8 (通道 128)
        self.down1 = ResBlockWithCrossAttn(base_dim, base_dim, base_dim * 4)
        self.pool = nn.AvgPool2d(2)
        # 4x4 -> 4x4 (通道 256)
        self.down2 = ResBlockWithCrossAttn(base_dim, base_dim * 2, base_dim * 4)

        # --- 中间层 ---
        # 4x4 -> 4x4 (通道 256)
        self.mid = ResBlockWithCrossAttn(base_dim * 2, base_dim * 2, base_dim * 4)

        # --- 上采样路径 ---
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        # 4x4 -> 8x8 (通道 256 降回 128)
        self.up1 = ResBlockWithCrossAttn(base_dim * 2, base_dim, base_dim * 4)

        self.conv_out = nn.Conv2d(base_dim, in_channels, 3, padding=1)

    def forward(self, x, t, context):
        # x: [B, 4, 8, 8] 潜变量
        temb = self.time_embed(t)

        # 1. 下采样
        h = self.conv_in(x)  # [B, 128, 8, 8]
        h1 = self.down1(h, temb, context)  # [B, 128, 8, 8] (保留用于跳跃连接)

        h2_in = self.pool(h1)  # [B, 128, 4, 4]
        h2 = self.down2(h2_in, temb, context)  # [B, 256, 4, 4]

        # 2. 中间处理
        m = self.mid(h2, temb, context)  # [B, 256, 4, 4]

        # 3. 上采样
        u1_in = self.upsample(m)  # [B, 256, 8, 8] (尺寸放大)
        u1 = self.up1(u1_in, temb, context)  # [B, 128, 8, 8] (通道数降低，以匹配 h1)

        # 4. 跳跃连接 (此时 u1 和 h1 的尺寸都是 [B, 128, 8, 8])
        u1 = u1 + h1

        return self.conv_out(u1)  # [B, 4, 8, 8]


# ==========================================
# 发动机：扩散过程核心逻辑
# ==========================================
class Diffusion:
    def __init__(self, T=1000, device="cuda"):
        self.T = T
        self.device = device
        self.betas = torch.linspace(1e-4, 0.02, T).to(device)
        self.alphas = 1. - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)

    def q_sample(self, x_start, t, noise):
        """前向加噪 (用于训练)"""
        sqrt_alphas_cumprod_t = torch.sqrt(self.alphas_cumprod[t])[:, None, None, None]
        sqrt_one_minus_alphas_cumprod_t = torch.sqrt(1. - self.alphas_cumprod[t])[:, None, None, None]
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    @torch.no_grad()
    def p_sample_loop(self, model, shape, context):
        """反向去噪采样 (用于推理生成)"""
        img = torch.randn(shape, device=self.device)

        for i in tqdm(reversed(range(self.T)), desc="Sampling", total=self.T):
            t = torch.full((shape[0],), i, device=self.device, dtype=torch.long)
            pred_noise = model(img, t, context)

            alpha_t = self.alphas[t][:, None, None, None]
            alpha_cumprod_t = self.alphas_cumprod[t][:, None, None, None]
            beta_t = self.betas[t][:, None, None, None]

            mean = (1 / torch.sqrt(alpha_t)) * (img - ((1 - alpha_t) / torch.sqrt(1 - alpha_cumprod_t)) * pred_noise)

            if i > 0:
                noise = torch.randn_like(img)
                img = mean + torch.sqrt(beta_t) * noise
            else:
                img = mean
        return img


# ==========================================
# 总控室：数据准备、训练与推理
# ==========================================
# 用于把 CIFAR-10 的标签和文本 token 绑定
class CIFAR10WithText(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        img, label = self.dataset[idx]
        tokens = tokenize(label)
        return img, tokens
    #turn 'label' into 'tokens'

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"使用设备: {device}")
def train():
    os.makedirs("./Mini_SD_Output", exist_ok=True)

    # 1. 准备数据
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # 映射到 [-1, 1]
    ])
    train_dataset = CIFAR10WithText(datasets.CIFAR10(root='./CIFAR10', train=True, download=True, transform=transform))
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, drop_last=True)

    # 2. 实例化模型
    vae = MiniVAE().to(device)
    text_encoder = TextEncoder(len(vocab), dim=128).to(device)
    unet = MiniUNet(in_channels=4, base_dim=128).to(device)
    diffusion = Diffusion(T=1000, device=device)

    # ==========================================
    # 阶段一：训练 VAE
    # ==========================================
    print("\n=== 阶段 1: 训练 VAE (学习图像压缩与还原) ===")
    optim_vae = torch.optim.AdamW(vae.parameters(), lr=1e-3)
    epochs_vae = 15  # 可以自己调大

    for epoch in range(epochs_vae):
        total_loss = 0
        for imgs, _ in tqdm(train_loader, desc=f"VAE Epoch {epoch + 1}/{epochs_vae}"):
            imgs = imgs.to(device)
            optim_vae.zero_grad()

            # 前向：压缩再还原
            latents = vae.encode(imgs)
            recons = vae.decode(latents)

            loss = F.mse_loss(recons, imgs)
            loss.backward()
            optim_vae.step()
            total_loss += loss.item()
        print(f"VAE Epoch {epoch + 1} 平均 Loss: {total_loss / len(train_loader):.4f}")

    # 冻结 VAE，后续不再更新它的参数
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False

    # ==========================================
    # 阶段二：训练 U-Net 与 TextEncoder
    # ==========================================
    print("\n=== 阶段 2: 训练 U-Net + TextEncoder (潜空间扩散) ===")
    # 将需要训练的 U-Net 和 TextEncoder 参数打包
    params_to_train = list(unet.parameters()) + list(text_encoder.parameters())
    optim_unet = torch.optim.AdamW(params_to_train, lr=2e-4)
    epochs_unet = 45  # 可以自己调大

    for epoch in range(epochs_unet):
        total_loss = 0
        for imgs, tokens in tqdm(train_loader, desc=f"UNet Epoch {epoch + 1}/{epochs_unet}"):
            imgs = imgs.to(device)
            tokens = tokens.to(device)

            # 1. 图像压入潜空间 (注意乘上一个缩放常数，这是 SD 的标准操作)
            with torch.no_grad():
                latents = vae.encode(imgs) * 0.18215

                # 2. 文本编码获取 context
            context = text_encoder(tokens)

            # 3. 随机时间步，加噪
            t = torch.randint(0, diffusion.T, (imgs.shape[0],), device=device).long()
            noise = torch.randn_like(latents)
            noisy_latents = diffusion.q_sample(latents, t, noise)

            # 4. U-Net 预测噪声
            pred_noise = unet(noisy_latents, t, context)
            loss = F.mse_loss(pred_noise, noise)

            # 5. 反向传播
            optim_unet.zero_grad()
            loss.backward()
            optim_unet.step()
            total_loss += loss.item()

        print(f"UNet Epoch {epoch + 1} 平均 Loss: {total_loss / len(train_loader):.4f}")

        # 每隔 5 轮保存一次模型
        if (epoch + 1) % 5 == 0:
            torch.save({
                'vae': vae.state_dict(),
                'unet': unet.state_dict(),
                'text_encoder': text_encoder.state_dict()
            }, "./Mini_SD_Output/mini_sd_model.pth")

    return vae, unet, text_encoder, diffusion
# ==========================================
# 阶段三：推理生成 (Text-to-Image)
# ==========================================
def eval(vae, unet, diffusion, text_encoder):
    print("\n=== 阶段 3: 文本生成图像推理测试 ===")
    unet.eval()
    text_encoder.eval()

    with torch.no_grad():
        # 试试把 "cat" 换成 "truck" 或 "dog" 看看效果
        target_class = "truck"
        target_label = class_names.index(target_class)
        tokens = tokenize(target_label).unsqueeze(0).to(device)
        print(f"正在生成文本：'a photo of a {target_class}'")

        # 获取文本特征，并复制 8 份用于并行生成 (现在这里的 text_encoder 是真的 text_encoder 了)
        context = text_encoder(tokens).repeat(8, 1, 1)

        # 纯噪声起步，在潜空间去噪
        latents = diffusion.p_sample_loop(unet, shape=(8, 4, 8, 8), context=context)

        # VAE 解码还原成像素图 (这里的 vae 也是真的 vae 了)
        imgs = vae.decode(latents / 0.18215)

        # 将 [-1, 1] 映射回 [0, 1] 并保存
        imgs = (imgs * 0.5 + 0.5).clamp(0, 1)
        save_image(imgs, f"./Mini_SD_Output/generated_{target_class}.png", nrow=4)
        print(f"生成完毕！请去 ./Mini_SD_Output/generated_{target_class}.png 查看结果。")


if __name__ == "__main__":
    # 1. 先跑训练，把返回的四个模型按顺序接住
    vae, unet, text_encoder, diffusion = train()

    # 2. 把接住的四个模型按正确顺序传给 eval 函数
    eval(vae, unet, diffusion, text_encoder)