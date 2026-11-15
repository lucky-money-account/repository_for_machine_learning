import os
import math
from typing import Dict
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import _LRScheduler
from tqdm import tqdm
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from torchvision.datasets import CIFAR10
from torchvision.utils import save_image


# ==========================================
# 0. 辅助函数与学习率调度器
# ==========================================
def extract(v, t, x_shape):
    """从v这一序列中按照索引t取出需要的数，然后reshape到输入数据x的维度"""
    device = t.device
    out = torch.gather(v, index=t, dim=0).float().to(device)
    return out.view([t.shape[0]] + [1] * (len(x_shape) - 1))


class GradualWarmupScheduler(_LRScheduler):
    """逐步预热学习率调度器"""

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
                return self.after_scheduler.get_lr()
            return [base_lr * self.multiplier for base_lr in self.base_lrs]
        if self.multiplier == 1.0:
            return [base_lr * (float(self.last_epoch) / self.total_epoch) for base_lr in self.base_lrs]
        else:
            return [base_lr * ((self.multiplier - 1.) * self.last_epoch / self.total_epoch + 1.) for base_lr in
                    self.base_lrs]

    def step(self, epoch=None):
        if self.finished and self.after_scheduler:
            if epoch is None:
                self.after_scheduler.step(None)
            else:
                self.after_scheduler.step(epoch - self.total_epoch)
        else:
            return super(GradualWarmupScheduler, self).step(epoch)


# ==========================================
# 1. Diffusion 大管家 (Trainer & Sampler)
# ==========================================
class GaussianDiffusionTrainer(nn.Module):
    def __init__(self, model, beta_1, beta_T, T):
        super().__init__()
        self.model = model
        self.T = T
        self.register_buffer('betas', torch.linspace(beta_1, beta_T, T).double())
        alphas = 1. - self.betas
        alphas_bar = torch.cumprod(alphas, dim=0)
        self.register_buffer('sqrt_alphas_bar', torch.sqrt(alphas_bar))
        self.register_buffer('sqrt_one_minus_alphas_bar', torch.sqrt(1. - alphas_bar))

    def forward(self, x_0):
        t = torch.randint(self.T, size=(x_0.shape[0],), device=x_0.device)
        noise = torch.randn_like(x_0)
        x_t = (extract(self.sqrt_alphas_bar, t, x_0.shape) * x_0 +
               extract(self.sqrt_one_minus_alphas_bar, t, x_0.shape) * noise)
        loss = F.mse_loss(self.model(x_t, t), noise, reduction='none')
        return loss


class GaussianDiffusionSampler(nn.Module):
    def __init__(self, model, beta_1, beta_T, T):
        super().__init__()
        self.model = model
        self.T = T
        self.register_buffer('betas', torch.linspace(beta_1, beta_T, T).double())
        alphas = 1. - self.betas
        alphas_bar = torch.cumprod(alphas, dim=0)
        alphas_bar_prev = F.pad(alphas_bar, [1, 0], value=1)[:T]

        self.register_buffer('coeff1', torch.sqrt(1. / alphas))
        self.register_buffer('coeff2', self.coeff1 * (1. - alphas) / torch.sqrt(1. - alphas_bar))
        self.register_buffer('posterior_var', self.betas * (1. - alphas_bar_prev) / (1. - alphas_bar))

    def predict_xt_prev_mean_from_eps(self, x_t, t, eps):
        assert x_t.shape == eps.shape
        return (extract(self.coeff1, t, x_t.shape) * x_t -
                extract(self.coeff2, t, x_t.shape) * eps)

    def p_mean_variance(self, x_t, t):
        var = torch.cat([self.posterior_var[1:2], self.betas[1:]])
        var = extract(var, t, x_t.shape)
        eps = self.model(x_t, t)
        xt_prev_mean = self.predict_xt_prev_mean_from_eps(x_t, t, eps=eps)
        return xt_prev_mean, var

    def forward(self, x_T):
        x_t = x_T
        for time_step in reversed(range(self.T)):
            t = x_t.new_ones([x_T.shape[0], ], dtype=torch.long) * time_step
            mean, var = self.p_mean_variance(x_t=x_t, t=t)
            if time_step > 0:
                noise = torch.randn_like(x_t)
            else:
                noise = 0
            x_t = mean + torch.sqrt(var) * noise
            assert torch.isnan(x_t).int().sum() == 0, "nan in tensor."
        x_0 = x_t
        return torch.clip(x_0, -1, 1)


# ==========================================
# 2. 网络架构 (U-Net 与 深层 SRNet)
# ==========================================
class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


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
            nn.Embedding.from_pretrained(emb),
            nn.Linear(d_model, dim),
            Swish(),
            nn.Linear(dim, dim),
        )
        self.initialize()

    def initialize(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, t):
        return self.timembedding(t)


class DownSample(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.main = nn.Conv2d(in_ch, in_ch, 3, stride=2, padding=1)
        self.initialize()

    def initialize(self):
        nn.init.xavier_uniform_(self.main.weight)
        nn.init.zeros_(self.main.bias)

    def forward(self, x, temb):
        return self.main(x)


class UpSample(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.main = nn.Conv2d(in_ch, in_ch, 3, stride=1, padding=1)
        self.initialize()

    def initialize(self):
        nn.init.xavier_uniform_(self.main.weight)
        nn.init.zeros_(self.main.bias)

    def forward(self, x, temb):
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.main(x)


class AttnBlock(nn.Module):
    def __init__(self, in_ch):
        super().__init__()
        self.group_norm = nn.GroupNorm(32, in_ch)
        self.proj_q = nn.Conv2d(in_ch, in_ch, 1, stride=1, padding=0)
        self.proj_k = nn.Conv2d(in_ch, in_ch, 1, stride=1, padding=0)
        self.proj_v = nn.Conv2d(in_ch, in_ch, 1, stride=1, padding=0)
        self.proj = nn.Conv2d(in_ch, in_ch, 1, stride=1, padding=0)
        self.initialize()

    def initialize(self):
        for module in [self.proj_q, self.proj_k, self.proj_v, self.proj]:
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.proj.weight, gain=1e-5)

    def forward(self, x):
        B, C, H, W = x.shape
        h = self.group_norm(x)
        q = self.proj_q(h)
        k = self.proj_k(h)
        v = self.proj_v(h)
        q = q.permute(0, 2, 3, 1).view(B, H * W, C)
        k = k.view(B, C, H * W)
        w = torch.bmm(q, k) * (int(C) ** (-0.5))
        w = F.softmax(w, dim=-1)
        v = v.permute(0, 2, 3, 1).view(B, H * W, C)
        h = torch.bmm(w, v)
        h = h.view(B, H, W, C).permute(0, 3, 1, 2)
        h = self.proj(h)
        return x + h


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, tdim, dropout, attn=False):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.GroupNorm(32, in_ch),
            Swish(),
            nn.Conv2d(in_ch, out_ch, 3, stride=1, padding=1),
        )
        self.temb_proj = nn.Sequential(
            Swish(),
            nn.Linear(tdim, out_ch),
        )
        self.block2 = nn.Sequential(
            nn.GroupNorm(32, out_ch),
            Swish(),
            nn.Dropout(dropout),
            nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1),
        )
        if in_ch != out_ch:
            self.shortcut = nn.Conv2d(in_ch, out_ch, 1, stride=1, padding=0)
        else:
            self.shortcut = nn.Identity()
        if attn:
            self.attn = AttnBlock(out_ch)
        else:
            self.attn = nn.Identity()
        self.initialize()

    def initialize(self):
        for module in self.modules():
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.block2[-1].weight, gain=1e-5)

    def forward(self, x, temb):
        h = self.block1(x)
        h += self.temb_proj(temb)[:, :, None, None]
        h = self.block2(h)
        h = h + self.shortcut(x)
        h = self.attn(h)
        return h


class UNet(nn.Module):
    def __init__(self, T, ch, ch_mult, attn, num_res_blocks, dropout):
        super().__init__()
        assert all([i < len(ch_mult) for i in attn]), 'attn index out of bound'
        tdim = ch * 4
        self.time_embedding = TimeEmbedding(T, ch, tdim)
        self.head = nn.Conv2d(3, ch, kernel_size=3, stride=1, padding=1)

        self.downblocks = nn.ModuleList()
        chs = [ch]
        now_ch = ch
        for i, mult in enumerate(ch_mult):
            out_ch = ch * mult
            for _ in range(num_res_blocks):
                self.downblocks.append(ResBlock(
                    in_ch=now_ch, out_ch=out_ch, tdim=tdim,
                    dropout=dropout, attn=(i in attn)))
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
                self.upblocks.append(ResBlock(
                    in_ch=chs.pop() + now_ch, out_ch=out_ch, tdim=tdim,
                    dropout=dropout, attn=(i in attn)))
                now_ch = out_ch
            if i != 0:
                self.upblocks.append(UpSample(now_ch))
        assert len(chs) == 0

        self.tail = nn.Sequential(
            nn.GroupNorm(32, now_ch),
            Swish(),
            nn.Conv2d(now_ch, 3, 3, stride=1, padding=1)
        )
        self.initialize()

    def initialize(self):
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        nn.init.xavier_uniform_(self.tail[-1].weight, gain=1e-5)
        nn.init.zeros_(self.tail[-1].bias)

    def forward(self, x, t):
        temb = self.time_embedding(t)
        h = self.head(x)
        hs = [h]
        for layer in self.downblocks:
            h = layer(h, temb)
            hs.append(h)
        for layer in self.middleblocks:
            h = layer(h, temb)
        for layer in self.upblocks:
            if isinstance(layer, ResBlock):
                h = torch.cat([h, hs.pop()], dim=1)
            h = layer(h, temb)
        h = self.tail(h)
        assert len(hs) == 0
        return h


# ==========================================
# 新增：深层超分网络架构
# ==========================================
class SRResBlock(nn.Module):
    """专门用于超分的残差块"""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.act = nn.SiLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.act(out)
        out = self.conv2(out)
        return out + residual


class SRNet(nn.Module):
    """深度超分网络：先提取特征，再放大，最后用残差块修复细节"""

    def __init__(self, in_ch=3, out_ch=3, scale=4, num_blocks=4):
        super().__init__()
        self.head = nn.Sequential(
            nn.Conv2d(in_ch, 64, kernel_size=3, padding=1),
            nn.SiLU()
        )
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=scale, mode='bicubic', align_corners=False),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.SiLU()
        )
        blocks = []
        for _ in range(num_blocks):
            blocks.append(SRResBlock(64))
        self.body = nn.Sequential(*blocks)
        self.tail = nn.Conv2d(64, out_ch, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.head(x)
        x = self.up(x)
        x = self.body(x)
        x = self.tail(x)
        return x


# ==========================================
# 3. 训练与评估函数
# ==========================================
def train(modelConfig: Dict):
    device = torch.device(modelConfig["device"])
    dataset = CIFAR10(
        root='./CIFAR10', train=True, download=True,
        transform=transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ]))
    dataloader = DataLoader(
        dataset, batch_size=modelConfig["batch_size"], shuffle=True, num_workers=4, drop_last=True, pin_memory=True)

    net_model = UNet(T=modelConfig["T"], ch=modelConfig["channel"], ch_mult=modelConfig["channel_mult"],
                     attn=modelConfig["attn"],
                     num_res_blocks=modelConfig["num_res_blocks"], dropout=modelConfig["dropout"]).to(device)

    if modelConfig["training_load_weight"] is not None and os.path.exists(
            os.path.join(modelConfig["save_weight_dir"], modelConfig["training_load_weight"])):
        net_model.load_state_dict(
            torch.load(os.path.join(modelConfig["save_weight_dir"], modelConfig["training_load_weight"]),
                       map_location=device))
        print("model load weight done.")

    optimizer = torch.optim.AdamW(net_model.parameters(), lr=modelConfig["lr"], weight_decay=1e-4)
    cosineScheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer, T_max=modelConfig["epoch"], eta_min=0, last_epoch=-1)
    warmUpScheduler = GradualWarmupScheduler(
        optimizer=optimizer, multiplier=modelConfig["multiplier"], warm_epoch=modelConfig["epoch"] // 10,
        after_scheduler=cosineScheduler)

    trainer = GaussianDiffusionTrainer(
        net_model, modelConfig["beta_1"], modelConfig["beta_T"], modelConfig["T"]).to(device)

    for e in range(modelConfig["epoch"]):
        roundary_loss = 0.0
        with tqdm(dataloader, dynamic_ncols=True) as tqdmDataLoader:
            for images, labels in tqdmDataLoader:
                optimizer.zero_grad()
                x_0 = images.to(device)
                loss = trainer(x_0).sum() / 1000.
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net_model.parameters(), modelConfig["grad_clip"])
                optimizer.step()
                tqdmDataLoader.set_postfix(ordered_dict={
                    "epoch": e,
                    "loss: ": loss.item(),
                    "img shape: ": x_0.shape,
                    "LR": optimizer.state_dict()['param_groups'][0]["lr"]
                })
                roundary_loss += loss.item()
        warmUpScheduler.step()
        print(f'epoch {e + 1}, loss: {roundary_loss / len(dataloader)}')
        torch.save(net_model.state_dict(), os.path.join(modelConfig["save_weight_dir"], 'latest_ckpt.pt'))


def generate_sr_data(modelConfig: Dict):
    device = torch.device(modelConfig["device"])
    os.makedirs(modelConfig["sr_data_dir"], exist_ok=True)

    model = UNet(T=modelConfig["T"], ch=modelConfig["channel"], ch_mult=modelConfig["channel_mult"],
                 attn=modelConfig["attn"], num_res_blocks=modelConfig["num_res_blocks"], dropout=0.).to(device)
    ckpt = torch.load(os.path.join(modelConfig["save_weight_dir"], modelConfig["test_load_weight"]),
                      map_location=device)
    model.load_state_dict(ckpt)
    model.eval()

    sampler = GaussianDiffusionSampler(model, modelConfig["beta_1"], modelConfig["beta_T"], modelConfig["T"]).to(device)
    dataset = CIFAR10(root='./CIFAR10', train=True, download=True, transform=transforms.ToTensor())

    low_res_list, high_res_list = [], []
    num_samples = modelConfig["sr_num_samples"]

    print(f"开始生成 {num_samples} 张 SR 配对数据...")
    # 开启 AMP 加速
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        for i in tqdm(range(0, num_samples, modelConfig["batch_size"])):
            batch_size = min(modelConfig["batch_size"], num_samples - i)

            noisyImage = torch.randn(size=[batch_size, 3, 32, 32], device=device)
            sampledImgs = sampler(noisyImage)
            sampledImgs = (sampledImgs * 0.5 + 0.5).clamp(0, 1)
            # 注意：AMP 下转为 CPU 时最好 cast 回 float32
            low_res_list.append(sampledImgs.float().cpu())

            real_imgs, _ = zip(*[dataset[(i + j) % len(dataset)] for j in range(batch_size)])
            real_imgs = torch.stack(real_imgs).to(device)
            high_res_imgs = F.interpolate(real_imgs, scale_factor=4, mode='bicubic', align_corners=False)
            high_res_list.append(high_res_imgs.float().cpu())

    torch.save(torch.cat(low_res_list), os.path.join(modelConfig["sr_data_dir"], "low_res.pt"))
    torch.save(torch.cat(high_res_list), os.path.join(modelConfig["sr_data_dir"], "high_res.pt"))
    print("SR 数据生成完毕！保存在:", modelConfig["sr_data_dir"])


def train_sr(modelConfig: Dict):
    device = torch.device(modelConfig["device"])
    lr_path = os.path.join(modelConfig["sr_data_dir"], "low_res.pt")
    hr_path = os.path.join(modelConfig["sr_data_dir"], "high_res.pt")

    if not os.path.exists(lr_path) or not os.path.exists(hr_path):
        print("找不到数据，请先运行 generate_sr_data 模式！")
        return

    lr_data = torch.load(lr_path)
    hr_data = torch.load(hr_path)

    dataloader = DataLoader(TensorDataset(lr_data, hr_data), batch_size=modelConfig["sr_batch_size"], shuffle=True)

    sr_net = SRNet(num_blocks=modelConfig["sr_num_blocks"]).to(device)

    # 1. 初始化优化器（使用你设定的 sr_lr）
    optimizer = torch.optim.AdamW(sr_net.parameters(), lr=modelConfig["sr_lr"], weight_decay=1e-4)

    # 2. 引入余弦退火 + 预热机制 (利用已有代码)
    cosineScheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer, T_max=modelConfig["sr_epochs"], eta_min=1e-6)  # 最小学习率设为1e-6，不要完全降到0

    # 预热 epoch 数设为总 epoch 的 10% (比如 75 个 epoch，前 7 个 epoch 用来预热)
    warm_epoch = max(1, modelConfig["sr_epochs"] // 10)
    warmUpScheduler = GradualWarmupScheduler(
        optimizer=optimizer, multiplier=1.0, warm_epoch=warm_epoch, after_scheduler=cosineScheduler)

    criterion = nn.L1Loss()

    print(
        f"开始训练深层 SRNet (Blocks={modelConfig['sr_num_blocks']})，总 Epoch: {modelConfig['sr_epochs']}，Warmup: {warm_epoch}...",
        flush=True)

    for epoch in range(modelConfig["sr_epochs"]):
        loss_sum = 0
        # leave=False 让进度条跑完自动消失，保持终端清爽
        with tqdm(dataloader, dynamic_ncols=True, leave=False) as tqdmDataLoader:
            for lr_imgs, hr_imgs in tqdmDataLoader:
                lr_imgs, hr_imgs = lr_imgs.to(device), hr_imgs.to(device)

                optimizer.zero_grad()
                preds = sr_net(lr_imgs)
                loss = criterion(preds, hr_imgs)
                loss.backward()
                optimizer.step()

                loss_sum += loss.item()

                # 在进度条上显示当前的 Loss 和 实时的 LR
                current_lr = optimizer.param_groups[0]["lr"]
                tqdmDataLoader.set_postfix(ordered_dict={
                    "loss": f"{loss.item():.4f}",
                    "lr": f"{current_lr:.2e}"
                })

        # 关键：每个 epoch 结束后，调用调度器步进一次
        warmUpScheduler.step()

        avg_loss = loss_sum / len(dataloader)
        # flush=True 防止被下一个进度条插队
        print(
            f"SR Epoch {epoch + 1}/{modelConfig['sr_epochs']}, Avg Loss: {avg_loss:.4f}, LR: {optimizer.param_groups[0]['lr']:.2e}",
            flush=True)

    torch.save(sr_net.state_dict(), os.path.join(modelConfig["save_weight_dir"], "sr_net.pt"))
    print("SRNet 训练完成并保存至:", os.path.join(modelConfig["save_weight_dir"], "sr_net.pt"), flush=True)


def eval_with_sr(modelConfig: Dict):
    with torch.no_grad(), torch.autocast(device_type='cuda', dtype=torch.float16):
        device = torch.device(modelConfig["device"])

        # 1. 加载 DDPM
        model = UNet(T=modelConfig["T"], ch=modelConfig["channel"], ch_mult=modelConfig["channel_mult"],
                     attn=modelConfig["attn"], num_res_blocks=modelConfig["num_res_blocks"], dropout=0.).to(device)
        ckpt = torch.load(os.path.join(modelConfig["save_weight_dir"], modelConfig["test_load_weight"]),
                          map_location=device)
        model.load_state_dict(ckpt)
        model.eval()
        sampler = GaussianDiffusionSampler(model, modelConfig["beta_1"], modelConfig["beta_T"], modelConfig["T"]).to(
            device)

        # 2. 加载 SRNet
        sr_net = SRNet(num_blocks=modelConfig["sr_num_blocks"]).to(device)
        sr_ckpt = torch.load(os.path.join(modelConfig["save_weight_dir"], "sr_net.pt"), map_location=device)
        sr_net.load_state_dict(sr_ckpt)
        sr_net.eval()

        # 3. 生成 32x32 图像
        print("开始生成 32x32 图像...")
        noisyImage = torch.randn(size=[modelConfig["eval_batch_size"], 3, 32, 32], device=device)
        sampledImgs = sampler(noisyImage)
        sampledImgs = (sampledImgs * 0.5 + 0.5).clamp(0, 1)
        save_image(sampledImgs, os.path.join(modelConfig["sampled_dir"], "Generated_32x32_Grid.png"),
                   nrow=modelConfig["nrow"])

        # 4. 超分放大
        print("开始超分放大...")
        high_res_imgs = []
        for i in range(0, len(sampledImgs), 16):
            batch = sampledImgs[i:i + 16]
            out = sr_net(batch)
            high_res_imgs.append(out)
        high_res_imgs = torch.cat(high_res_imgs).clamp(0, 1)

        # 5. 高质量单张保存 (绕过网页预览压缩)
        print("保存超分图像...")
        save_image(high_res_imgs, os.path.join(modelConfig["sampled_dir"], "Generated_128x128_SR_Grid.png"),
                   nrow=modelConfig["nrow"])

        single_img_dir = os.path.join(modelConfig["sampled_dir"], "Singles")
        os.makedirs(single_img_dir, exist_ok=True)

        for idx, img_tensor in enumerate(high_res_imgs):
            img_np = img_tensor.float().cpu().permute(1, 2, 0).numpy()
            img_np = (img_np * 255).round().astype(np.uint8)
            img_pil = Image.fromarray(img_np)
            img_pil.save(os.path.join(single_img_dir, f"SR_single_{idx:02d}.png"), format="PNG")

        print(f"超分生成完毕！高清单张图已保存至: {single_img_dir}")


# ==========================================
# 4. 主程序入口
# ==========================================
if __name__ == '__main__':
    modelConfig = {
        "device": "cuda" if torch.cuda.is_available() else "cpu",

        # --- 基础生成配置 ---
        "batch_size": 32,  # U-Net 训练用
        "eval_batch_size": 16,  # 推理生成用（防 OOM）
        "T": 1000,
        "channel": 128,
        "channel_mult": [1, 2, 2, 2],
        "attn": [1],
        "num_res_blocks": 2,
        "dropout": 0.1,
        "epoch": 200,
        "lr": 2e-5,
        "grad_clip": 1.0,
        "multiplier": 1.0,
        "beta_1": 1e-4,
        "beta_T": 0.02,

        # --- 路径配置 ---
        "save_weight_dir": "./Checkpoints/",
        "sampled_dir": "./SampledImgs/",
        "sr_data_dir": "./SR_Data/",

        "training_load_weight": "latest_ckpt.pt",
        "test_load_weight": "latest_ckpt.pt",
        "nrow": 8,

        # --- 超分配置 ---
        "sr_num_samples": 5000,  # 生成多少张配对数据（减少以提速）
        "sr_batch_size": 16,  # 训练 SRNet 用（深层网络降 batch 防 OOM）
        "sr_num_blocks": 8,  # 新增：SRNet 中残差块的数量
        "sr_epochs": 75,
        "sr_lr": 2e-5
    }

    os.makedirs(modelConfig["save_weight_dir"], exist_ok=True)
    os.makedirs(modelConfig["sampled_dir"], exist_ok=True)
    os.makedirs(modelConfig["sr_data_dir"], exist_ok=True)

    # 模式选择："train", "generate_sr_data", "train_sr", "eval_with_sr"
    mode = ("eval_with_sr")

    if mode == "train":
        print("开始训练扩散模型...")
        train(modelConfig)
    elif mode == "generate_sr_data":
        print("准备超分数据集...")
        generate_sr_data(modelConfig)
    elif mode == "train_sr":
        print("开始训练超分网络...")
        train_sr(modelConfig)
    elif mode == "eval_with_sr":
        print("执行联合推理...")
        weight_path = os.path.join(modelConfig["save_weight_dir"], modelConfig["test_load_weight"])
        sr_weight_path = os.path.join(modelConfig["save_weight_dir"], "sr_net.pt")
        if os.path.exists(weight_path) and os.path.exists(sr_weight_path):
            eval_with_sr(modelConfig)
        else:
            print("缺少权重文件！请确认 latest_ckpt.pt 和 sr_net.pt 都在 Checkpoints 目录下。")