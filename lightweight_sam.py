"""
lightweight_sam.py - 轻量级 SAM 模型复现
=========================================
本文件实现了一个简化的 Segment Anything Model (SAM)，包含三个核心模块：
1. 图像编码器 (LightweightImageEncoder)：使用 ResNet-18 提取图像特征。
2. 提示编码器 (PromptEncoder)：将用户提供的点、框或掩码提示编码为特征向量。
3. 掩码解码器 (MaskDecoder)：融合图像特征和提示特征，生成分割掩码。
4. 集成模型 (LightweightSAM)：将上述三个模块串联成完整的前向推理流程。

最后附有示例代码，展示如何使用模型对单张图片进行推理并保存结果。
"""

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
import torchvision.transforms as T
import matplotlib.pyplot as plt

# =============================================================================
# 1. 图像编码器 (Image Encoder)
# 作用：将输入图像 (B,3,H,W) 编码为特征图 (B,256, H/16, W/16)
# 使用预训练的 ResNet-18，取其前四个 stage，输出 1/16 分辨率的特征图。
# 最后通过 1x1 卷积投影到指定的输出通道数（默认 256）。
# =============================================================================
class LightweightImageEncoder(nn.Module):
    def __init__(self, out_channels=256):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        # 取前四个 stage（conv1, layer1, layer2, layer3）
        self.stage1 = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        )  # 输出 64通道, 1/4 尺寸
        self.stage2 = backbone.layer1   # 64通道, 1/4
        self.stage3 = backbone.layer2   # 128通道, 1/8
        self.stage4 = backbone.layer3   # 256通道, 1/16
        # 投影到指定输出通道
        self.proj = nn.Conv2d(256, out_channels, kernel_size=1)

    def forward(self, x):
        """
        输入: x (B,3,H,W) 归一化到 ImageNet 均值和标准差
        输出: feat (B,out_channels, H/16, W/16)
        """
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)   # (B,256, H/16, W/16)
        feat = self.proj(x)  # (B,out_channels, H/16, W/16)
        return feat


# =============================================================================
# 2. 位置编码辅助类 (PositionalEncoding)
# 作用：为 2D 归一化坐标生成正弦位置编码，用于提示编码器。
# 输入坐标范围 [0,1]，输出维度为 d_model*2 的编码向量。
# =============================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model

    def forward(self, coords):
        """
        coords: (B, N, 2) 归一化坐标
        返回: (B, N, d_model*2)
        """
        B, N, _ = coords.shape
        # 频率
        freqs = torch.arange(self.d_model, device=coords.device) / self.d_model
        freqs = 10000 ** freqs  # (d_model,)
        # 编码
        x_enc = coords[..., 0:1] * freqs  # (B,N,d_model)
        y_enc = coords[..., 1:2] * freqs
        pos = torch.cat([torch.sin(x_enc), torch.cos(y_enc)], dim=-1)  # (B,N,2*d_model)
        return pos


# =============================================================================
# 3. 提示编码器 (Prompt Encoder)
# 作用：将用户提供的点、框或掩码提示编码为特征向量。
# - 点提示：使用位置编码 + 线性变换
# - 框提示：将框的左上角和右下角视为两个点，编码后取平均
# - 掩码提示：通过卷积下采样后全局平均池化
# - 无提示时：返回可学习的 no-object 嵌入（但本实现中要求至少有一种提示）
# =============================================================================
class PromptEncoder(nn.Module):
    def __init__(self, embed_dim=256):
        super().__init__()
        self.embed_dim = embed_dim
        # 点提示编码：位置编码 + 线性变换
        self.pe_layer = PositionalEncoding(embed_dim // 2)
        self.point_linear = nn.Linear(embed_dim, embed_dim)
        # 掩码提示编码：卷积降维
        self.mask_conv = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, embed_dim, kernel_size=1),
        )

    def forward(self, points=None, boxes=None, masks=None):
        """
        输入:
            points: (B, N, 2) 或 None,坐标归一化到 [0,1]
            boxes:  (B, 4) 或 None,格式 (x1,y1,x2,y2)
            masks:  (B,1,H,W) 或 None,粗糙掩码
        输出:
            prompt_feat: (B, embed_dim) 或 (B, N, embed_dim)
        """
        if points is not None:
            B, N, _ = points.shape
            pe = self.pe_layer(points)          # (B,N,embed_dim)
            point_feat = self.point_linear(pe)  # (B,N,embed_dim)
            return point_feat
        elif boxes is not None:
            B = boxes.shape[0]
            pts = torch.stack([
                boxes[:, :2],  # (x1,y1)
                boxes[:, 2:]   # (x2,y2)
            ], dim=1)  # (B,2,2)
            pe = self.pe_layer(pts)            # (B,2,embed_dim)
            box_feat = self.point_linear(pe)   # (B,2,embed_dim)
            return box_feat.mean(dim=1)        # (B,embed_dim)
        elif masks is not None:
            mask_feat = self.mask_conv(masks)   # (B,embed_dim, H/4, W/4)
            return mask_feat.mean(dim=[2,3])    # (B,embed_dim)
        else:
            raise ValueError("At least one type of prompt (points, boxes, masks) must be provided.")


# =============================================================================
# 4. 掩码解码器 (Mask Decoder)
# 作用：融合图像特征和提示特征，生成分割掩码 logits。
# 流程：
#   1. 将图像特征图展平为序列，作为 Transformer 解码器的 memory。
#   2. 将提示特征与可学习的 query token 拼接作为解码器的 tgt。
#   3. 经过 Transformer 解码层后，取出 query token 对应的输出。
#   4. 用该输出调制图像特征图（通过 sigmoid 门控）。
#   5. 通过上采样 CNN 将特征图恢复到原始分辨率（256x256）。
# =============================================================================
class MaskDecoder(nn.Module):
    def __init__(self, embed_dim=256, num_heads=8, num_layers=2):
        super().__init__()
        # Transformer 解码层
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=1024,
            dropout=0.1, activation='gelu', batch_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        # 上采样 CNN：从 64x64 到 256x256
        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(embed_dim, embed_dim//2, kernel_size=2, stride=2),
            nn.GELU(),
            nn.Conv2d(embed_dim//2, embed_dim//2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(embed_dim//2, embed_dim//4, kernel_size=2, stride=2),
            nn.GELU(),
            nn.Conv2d(embed_dim//4, 1, kernel_size=1),  # 单通道掩码 logits
        )
        # 可学习的 query token
        self.query_token = nn.Parameter(torch.randn(1, 1, embed_dim))

    def forward(self, image_feat, prompt_feat):
        """
        输入:
            image_feat: (B, embed_dim, Hf, Wf)  特征图 (Hf=Wf=64)
            prompt_feat: (B, embed_dim) 或 (B, N, embed_dim)
        输出:
            mask_logits: (B, 1, H_out, W_out)  原始 logits (H_out=W_out=256)
        """
        B, C, Hf, Wf = image_feat.shape
        # 将特征图展平为序列
        image_seq = image_feat.flatten(2).permute(0,2,1)  # (B, Hf*Wf, C)
        # 扩展 prompt 到序列长度
        if prompt_feat.dim() == 2:
            prompt_seq = prompt_feat.unsqueeze(1)  # (B,1,C)
        else:
            prompt_seq = prompt_feat                # (B,N,C)
        # 拼接 query token 和 prompt
        query = self.query_token.expand(B, -1, -1)  # (B,1,C)
        tgt = torch.cat([query, prompt_seq], dim=1) # (B, 1+N, C)
        # Transformer 解码
        decoded = self.transformer_decoder(tgt, image_seq)  # (B, 1+N, C)
        # 取出 query token 对应的输出
        query_out = decoded[:, 0, :]  # (B, C)
        # 调制图像特征图
        modulated = image_feat * query_out.view(B, C, 1, 1).sigmoid()
        # 上采样到原始分辨率
        mask_logits = self.upsample(modulated)  # (B,1,256,256)
        return mask_logits


# =============================================================================
# 5. 集成模型 (LightweightSAM)
# 作用：将图像编码器、提示编码器、掩码解码器串联成完整的前向推理流程。
# 如果未提供任何提示，默认使用图像中心点作为提示。
# =============================================================================
class LightweightSAM(nn.Module):
    def __init__(self, image_encoder, prompt_encoder, mask_decoder):
        super().__init__()
        self.image_encoder = image_encoder
        self.prompt_encoder = prompt_encoder
        self.mask_decoder = mask_decoder

    def forward(self, image, points=None, boxes=None, masks=None):
        """
        输入:
            image: (B,3,H,W) 归一化图像
            points, boxes, masks: 提示（可选，至少提供一个）
        输出:
            mask_logits: (B,1,256,256)
        """
        # 如果没有任何提示，默认使用图像中心点
        if points is None and boxes is None and masks is None:
            B = image.shape[0]
            points = torch.tensor([[[0.5, 0.5]]], device=image.device).repeat(B, 1, 1)
        # 1. 图像编码
        feat = self.image_encoder(image)  # (B,C,h,w)
        # 2. 提示编码
        prompt_feat = self.prompt_encoder(points, boxes, masks)
        # 3. 掩码解码
        mask_logits = self.mask_decoder(feat, prompt_feat)
        return mask_logits


# =============================================================================
# 6. 示例代码 (Example)
# 作用：演示如何加载模型、预处理图片、进行推理并保存结果。
# 运行方式：在终端执行 python lightweight_sam.py
# 要求：当前目录下存在 test.jpg 图片。
# =============================================================================
if __name__ == "__main__":
    # 初始化模型
    image_encoder = LightweightImageEncoder(out_channels=256)
    prompt_encoder = PromptEncoder(embed_dim=256)
    mask_decoder = MaskDecoder(embed_dim=256)
    model = LightweightSAM(image_encoder, prompt_encoder, mask_decoder)
    model.eval()  # 设置为评估模式

    # 加载图片并预处理（调整为 512x512，归一化到 ImageNet 统计）
    img = Image.open("test.jpg").convert("RGB")
    transform = T.Compose([
        T.Resize((512, 512)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    input_img = transform(img).unsqueeze(0)  # (1,3,512,512)

    # 提供点提示（图像中心点）
    points = torch.tensor([[[0.5, 0.5]]])  # (1,1,2)

    # 推理
    with torch.no_grad():
        mask_logits = model(input_img, points=points)
        mask = torch.sigmoid(mask_logits) > 0.5  # 二值化掩码

    # 可视化并保存结果
    plt.imshow(mask[0,0].numpy(), cmap='gray')
    plt.title("Predicted Mask (center point prompt)")
    plt.axis('off')
    plt.savefig('output_mask.png', bbox_inches='tight')
    print("掩码已保存为 output_mask.png")

    # 可选：显示原图与掩码叠加
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img)
    axes[0].set_title("Original Image")
    axes[0].axis('off')
    axes[1].imshow(img)
    axes[1].imshow(mask[0,0].numpy(), alpha=0.5, cmap='jet')
    axes[1].set_title("Overlay Mask")
    axes[1].axis('off')
    plt.tight_layout()
    plt.savefig('output_overlay.png', bbox_inches='tight')
    print("叠加图已保存为 output_overlay.png")