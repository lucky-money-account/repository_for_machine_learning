import math
import os
import torch
import torch.optim as optim
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import CIFAR10
from tqdm import tqdm

# ==========================================
# 1. 基础工具函数
# ==========================================
class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)

def extract(v, t, x_shape):
    """从预先算好的系数表 v 中，按时间步 t 提取系数并重塑形状以便广播"""
    device = t.device
    out = torch.gather(v, index=t, dim=0).float().to(device)
    return out.view([t.shape[0]] + [1] * (len(x_shape) - 1))

# ==========================================
# 2. 时间步与条件编码模块
# ==========================================
class TimeEmbedding(nn.Module):
    def __init__(self, T, d_model, dim):
        assert d_model % 2 == 0
        super().__init__()
        emb = torch.arange(0, d_model, step=2) / d_model * math.log(10000)
        emb = torch.exp(-emb)
        pos = torch.arange(T).float()
        emb = pos[:, None] * emb[None, :]
        emb = torch.stack([torch.sin(emb), torch.cos(emb)], dim=-1)
        emb = emb.view(T, d_model)

        self.timembedding = nn.Sequential(
            nn.Embedding.from_pretrained(emb, freeze=False),
            nn.Linear(d_model, dim),
            Swish(),
            nn.Linear(dim, dim),
        )

    def forward(self, t):
        return self.timembedding(t)

class ConditionalEmbedding(nn.Module):
    def __init__(self, num_labels, d_model, dim):
        assert d_model % 2 == 0
        super().__init__()
        # 0 留给无条件生成，因此字典大小为 num_labels + 1
        self.condEmbedding = nn.Sequential(
            nn.Embedding(num_embeddings=num_labels + 1, embedding_dim=d_model, padding_idx=0),
            nn.Linear(d_model, dim),
            Swish(),
            nn.Linear(dim, dim),
        )

    def forward(self, labels):
        return self.condEmbedding(labels)

# ==========================================
# 3. 网络核心组件 (ResBlock, Attn, Up/Down)
# ==========================================
class DownSample(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.c1 = nn.Conv2d(in_ch, in_ch, 3, stride=2, padding=1)
        self.c2 = nn.Conv2d(in_ch, in_ch, 5, stride=2, padding=2)

    def forward(self, x, temb, cemb):
        return self.c1(x) + self.c2(x)

class UpSample(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.c = nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=1, padding=1)
        self.t = nn.ConvTranspose2d(in_ch, in_ch, kernel_size=5, stride=2, padding=2, output_padding=1)

    def forward(self, x, temb, cemb):
        x = self.t(x)
        return self.c(x)

class AttnBlock(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.group_norm = nn.GroupNorm(32, in_ch)
        self.proj_q = nn.Conv2d(in_ch, in_ch, 1)
        self.proj_k = nn.Conv2d(in_ch, in_ch, 1)
        self.proj_v = nn.Conv2d(in_ch, in_ch, 1)
        self.proj = nn.Conv2d(in_ch, in_ch, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.group_norm(x)
        q = self.proj_q(h).permute(0, 2, 3, 1).view(B, H * W, C)
        k = self.proj_k(h).view(B, C, H * W)
        v = self.proj_v(h).permute(0, 2, 3, 1).view(B, H * W, C)

        w = torch.bmm(q, k) * (int(C) ** (-0.5))
        w = F.softmax(w, dim=-1)
        h = torch.bmm(w, v).view(B, H, W, C).permute(0, 3, 1, 2)
        h = self.proj(h)
        return x + h

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, tdim, dropout, attn=False):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.GroupNorm(32, in_ch), Swish(), nn.Conv2d(in_ch, out_ch, 3, padding=1)
        )
        self.temb_proj = nn.Sequential(Swish(), nn.Linear(tdim, out_ch))
        self.cond_proj = nn.Sequential(Swish(), nn.Linear(tdim, out_ch))
        self.block2 = nn.Sequential(
            nn.GroupNorm(32, out_ch), Swish(), nn.Dropout(dropout), nn.Conv2d(out_ch, out_ch, 3, padding=1)
        )
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.attn = AttnBlock(out_ch) if attn else nn.Identity()

    def forward(self, x, temb, cemb):
        h = self.block1(x)
        h += self.temb_proj(temb)[:, :, None, None]
        h += self.cond_proj(cemb)[:, :, None, None]
        h = self.block2(h)
        h = h + self.shortcut(x)
        return self.attn(h)

# ==========================================
# 4. 组装 U-Net
# ==========================================
class UNet(nn.Module):
    def __init__(self, T, num_labels, ch, ch_mult, num_res_blocks, dropout):
        super().__init__()
        tdim = ch * 4
        self.time_embedding = TimeEmbedding(T, ch, tdim)
        self.cond_embedding = ConditionalEmbedding(num_labels, ch, tdim)
        self.head = nn.Conv2d(3, ch, kernel_size=3, padding=1)

        self.downblocks = nn.ModuleList()
        chs = [ch]
        now_ch = ch
        for i, mult in enumerate(ch_mult):
            out_ch = ch * mult
            for _ in range(num_res_blocks):
                self.downblocks.append(ResBlock(now_ch, out_ch, tdim, dropout, attn=False))
                now_ch = out_ch
                chs.append(now_ch)
            if i != len(ch_mult) - 1:
                self.downblocks.append(DownSample(now_ch))
                chs.append(now_ch)

        self.middleblocks = nn.ModuleList([
            ResBlock(now_ch, now_ch, tdim, dropout, attn=True),
            ResBlock(now_ch, now_ch, tdim, dropout, attn=False),
        ])

        self.upblocks = nn.ModuleList()
        for i, mult in reversed(list(enumerate(ch_mult))):
            out_ch = ch * mult
            for _ in range(num_res_blocks + 1):
                self.upblocks.append(ResBlock(chs.pop() + now_ch, out_ch, tdim, dropout, attn=False))
                now_ch = out_ch
            if i != 0:
                self.upblocks.append(UpSample(now_ch))

        self.tail = nn.Sequential(
            nn.GroupNorm(32, now_ch), Swish(), nn.Conv2d(now_ch, 3, 3, padding=1)
        )

    def forward(self, x, t, labels):
        temb = self.time_embedding(t)
        cemb = self.cond_embedding(labels)

        h = self.head(x)
        hs = [h]
        for layer in self.downblocks:
            h = layer(h, temb, cemb)
            hs.append(h)
        for layer in self.middleblocks:
            h = layer(h, temb, cemb)
        for layer in self.upblocks:
            if isinstance(layer, ResBlock):
                h = torch.cat([h, hs.pop()], dim=1)
            h = layer(h, temb, cemb)
        return self.tail(h)

# ==========================================
# 5. 扩散过程 (Trainer) - 已修改为余弦调度 (Cosine Schedule)
# ==========================================
class GaussianDiffusionTrainer(nn.Module):
    def __init__(self, model, T):
        super().__init__()
        self.model = model
        self.T = T

        # 🔥 核心修改：余弦噪声调度器 (Cosine Noise Schedule)
        s = 0.008
        steps = T + 1
        x = torch.linspace(0, T, steps)
        alphas_bar = torch.cos(((x / T) + s) / (1 + s) * math.pi * 0.5) ** 2
        alphas_bar = alphas_bar / alphas_bar[0] # 归一化，确保 t=0 时 alphas_bar=1
        betas = 1.0 - (alphas_bar[1:] / alphas_bar[:-1])
        betas = torch.clamp(betas, 0.0001, 0.9999)

        self.register_buffer('betas', betas.double())
        alphas = 1. - self.betas
        alphas_bar = torch.cumprod(alphas, dim=0)

        self.register_buffer('sqrt_alphas_bar', torch.sqrt(alphas_bar))
        self.register_buffer('sqrt_one_minus_alphas_bar', torch.sqrt(1. - alphas_bar))

    def forward(self, x_0, labels):
        t = torch.randint(self.T, size=(x_0.shape[0],), device=x_0.device)
        noise = torch.randn_like(x_0)
        x_t = (
            extract(self.sqrt_alphas_bar, t, x_0.shape) * x_0 +
            extract(self.sqrt_one_minus_alphas_bar, t, x_0.shape) * noise
        )
        loss = F.mse_loss(self.model(x_t, t, labels), noise, reduction='none')
        return loss

# ==========================================
# 6. 学习率 Warmup 调度器
# ==========================================
class GradualWarmupScheduler(optim.lr_scheduler._LRScheduler):
    def __init__(self, optimizer, multiplier, warm_epoch, after_scheduler=None):
        self.multiplier = multiplier
        self.total_epoch = warm_epoch
        self.after_scheduler = after_scheduler
        self.finished = False
        super().__init__(optimizer)

    def get_lr(self):
        if self.last_epoch > self.total_epoch:
            if self.after_scheduler:
                if not self.finished:
                    self.after_scheduler.base_lrs = [base_lr * self.multiplier for base_lr in self.base_lrs]
                    self.finished = True
                return self.after_scheduler.get_last_lr()
            return [base_lr * self.multiplier for base_lr in self.base_lrs]

        if self.multiplier == 1.0:
            return [base_lr * (float(self.last_epoch) / self.total_epoch) for base_lr in self.base_lrs]
        else:
            return [base_lr * ((self.multiplier - 1.) * self.last_epoch / self.total_epoch + 1.) for base_lr in self.base_lrs]

    def step(self, epoch=None):
        if self.finished and self.after_scheduler:
            if epoch is None:
                self.after_scheduler.step()
            else:
                self.after_scheduler.step(epoch - self.total_epoch)
        else:
            return super(GradualWarmupScheduler, self).step(epoch)

# ==========================================
# 7. 训练主函数 (适配 Kaggle 环境)
# ==========================================
def train(modelConfig):
    device = torch.device(modelConfig["device"])
    print(f"🚀 设备: {device}")
    os.makedirs(modelConfig["save_weight_dir"], exist_ok=True)

    # 1. 数据集加载
    dataset = CIFAR10(
        root=modelConfig["dataset_path"], train=True, download=False,
        transform=transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]))
    dataloader = DataLoader(
        dataset, batch_size=modelConfig["batch_size"], shuffle=True,
        num_workers=2, drop_last=True, pin_memory=True)

    # 2. 模型初始化
    net_model = UNet(
        T=modelConfig["T"], num_labels=10, ch=modelConfig["channel"],
        ch_mult=modelConfig["channel_mult"], num_res_blocks=modelConfig["num_res_blocks"],
        dropout=modelConfig["dropout"]
    ).to(device)

    if modelConfig["training_load_weight"] is not None:
        ckpt_path = os.path.join(modelConfig["save_weight_dir"], modelConfig["training_load_weight"])
        if os.path.exists(ckpt_path):
            net_model.load_state_dict(torch.load(ckpt_path, map_location=device))
            print(f"✅ 成功加载断点: {ckpt_path}")
        else:
            print(f"⚠️ 没找到权重文件 {ckpt_path}，将从零训练")

    # 3. 优化器与调度器
    optimizer = torch.optim.AdamW(net_model.parameters(), lr=modelConfig["lr"], weight_decay=1e-4)
    cosineScheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer, T_max=modelConfig["epoch"], eta_min=0, last_epoch=-1)
    warmUpScheduler = GradualWarmupScheduler(
        optimizer=optimizer, multiplier=modelConfig["multiplier"],
        warm_epoch=modelConfig["epoch"] // 10, after_scheduler=cosineScheduler)

    # 4. 扩散过程实例化
    trainer = GaussianDiffusionTrainer(net_model, T=modelConfig["T"]).to(device)

    # 5. AMP 混合精度 Scaler
    scaler = torch.cuda.amp.GradScaler()

    # 6. 开始训练
    print("🏃‍♂️ 开始训练...")
    for e in range(modelConfig["epoch"]):
        net_model.train()
        loss_sum = 0.0

        with tqdm(dataloader, dynamic_ncols=True) as tqdmDataLoader:
            for images, labels in tqdmDataLoader:
                optimizer.zero_grad()

                x_0 = images.to(device)
                labels = labels.to(device) + 1  # 真实标签 1~10

                # 🔥 CFG 核心：10% 概率标签变 0 (无条件)
                drop_mask = torch.rand(labels.shape, device=device) < 0.1
                labels = torch.where(drop_mask, torch.zeros_like(labels), labels)

                with torch.cuda.amp.autocast():
                    loss = trainer(x_0, labels).sum() / 1000.

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(net_model.parameters(), modelConfig["grad_clip"])
                scaler.step(optimizer)
                scaler.update()

                loss_sum += loss.item()
                tqdmDataLoader.set_postfix({
                    "epoch": e,
                    "loss": f"{loss.item():.4f}",
                    "lr": f"{optimizer.param_groups[0]['lr']:.6f}"
                })

        warmUpScheduler.step()

        # 💾 自覆盖保存 (永远只占一个文件的空间)
        latest_path = os.path.join(modelConfig["save_weight_dir"], "latest_ckpt.pt")
        torch.save(net_model.state_dict(), latest_path)
        print(f"💾 Epoch {e} 完成 | 平均Loss: {loss_sum/len(dataloader):.4f} | 已覆盖保存。\n")


# ==========================================
# 8. 运行入口
# ==========================================
if __name__ == '__main__':
    modelConfig = {
        "device": "cuda" if torch.cuda.is_available() else "cpu",

        "dataset_path": "/kaggle/input",
        "save_weight_dir": "/kaggle/working/Checkpoints/",

        "batch_size": 32,          # 如果 T4 显存爆了(OOM)，改成 32
        "T": 1000,
        "channel": 128,
        "channel_mult": [1, 2, 2, 2],
        "num_res_blocks": 2,
        "dropout": 0.1,
        "epoch": 100,              # Kaggle 跑 100 轮效果会很好
        "lr": 2e-4,
        "grad_clip": 1.0,
        "multiplier": 1.0,

        # 如果是从头开始，填 None；如果是从上次断点续训，填 "latest_ckpt.pt"
        "training_load_weight": None
    }

    train(modelConfig)