import torch
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ========== 一劳永逸的中文字体配置 ==========
font_path = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
font_prop = font_manager.FontProperties(fname=font_path)
plt.rcParams['font.sans-serif'] = [font_prop.get_name()]
plt.rcParams['axes.unicode_minus'] = False
# ===========================================

import cv2
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# 1. 检查设备
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# 2. 加载模型
sam_checkpoint = "checkpoints/sam_vit_b_01ec64.pth"
model_type = "vit_b"
sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
sam.to(device=device)
mask_generator = SamAutomaticMaskGenerator(sam)

# 3. 读取图片
image = cv2.imread("test.jpg")
if image is None:
    print("错误：未找到 test.jpg")
    exit()
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 4. 生成掩码
masks = mask_generator.generate(image)
print(f"生成了 {len(masks)} 个掩码")

# 5. 可视化
overlay = image.copy().astype(float)
for i, m in enumerate(masks[:5]):
    color = (torch.rand(3) * 255).numpy()
    overlay[m["segmentation"]] = 0.4 * overlay[m["segmentation"]] + 0.6 * color

plt.figure(figsize=(10, 10))
plt.imshow(overlay.astype("uint8"))
plt.axis("off")
plt.title(f"SAM-ViT-B 自动分割: {len(masks)} 个掩码")
plt.show()