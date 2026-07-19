"""
lightweight_sam_v3.py  — 交互式 Lightweight SAM(带图像自适应缩放)
功能：
  - 自动缩放图片以适应屏幕(宽度固定 1000px)
  - 鼠标坐标自动映射回原始图像尺寸
  - 支持点（左键前景/右键背景）、框（拖拽）、掩码涂鸦三种提示
  - 按 s 运行分割，显示最佳掩码
  - 优化:输入图像最长边限制为1024,防止内存爆炸
"""
import cv2
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from torchvision.models import resnet18, ResNet18_Weights
from segment_anything import sam_model_registry

# ============================================================
# 1. 模型定义（同 v2，略作整理）
# ============================================================
class LightweightSAM(nn.Module):
    def __init__(self, checkpoint_path="checkpoints/sam_vit_b_01ec64.pth"):
        super().__init__()
        backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.image_encoder = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool,
            backbone.layer1, backbone.layer2, backbone.layer3,
        )
        self.adapter = nn.Sequential(
            nn.Conv2d(256, 256, 1),
            nn.Upsample(size=(64, 64), mode="bilinear", align_corners=False),
        )
        sam = sam_model_registry["vit_b"](checkpoint=checkpoint_path)
        self.prompt_encoder = sam.prompt_encoder
        self.mask_decoder = sam.mask_decoder

        print("=" * 40)
        print("诊断：权重加载后参数统计")
        print("-" * 40)
        # 检查提示编码器
        pe_params = list(self.prompt_encoder.parameters())
        if len(pe_params) > 0:
            w = pe_params[0]
            print(f"提示编码器首个权重: shape={w.shape}, mean={w.mean().item():.6f}, std={w.std().item():.6f}")
        else:
            print("警告：提示编码器没有参数！")
        # 检查掩码解码器
        md_params = list(self.mask_decoder.parameters())
        if len(md_params) > 0:
            w = md_params[0]
            print(f"掩码解码器首个权重: shape={w.shape}, mean={w.mean().item():.6f}, std={w.std().item():.6f}")
        else:
            print("警告：掩码解码器没有参数！")
        # 检查图像编码器
        ie_params = list(self.image_encoder.parameters())
        if len(ie_params) > 0:
            w = ie_params[0]
            print(f"图像编码器首个权重: shape={w.shape}, mean={w.mean().item():.6f}, std={w.std().item():.6f}")
        else:
            print("警告：图像编码器没有参数！")
        print("=" * 40)

        for p in self.prompt_encoder.parameters(): p.requires_grad = False
        for p in self.mask_decoder.parameters(): p.requires_grad = False

    @torch.no_grad()
    def forward(self, img_np, points=None, boxes=None, mask_hint=None):
        """返回 (best_mask, best_iou, probs)"""
        # 图像预处理
        img = torch.tensor(img_np.transpose(2,0,1)[None], dtype=torch.float32) / 255.0
        img = torch.nn.functional.interpolate(img, size=(512,512), mode="bilinear", align_corners=False)
        mean = torch.tensor([0.485,0.456,0.406])[:,None,None]
        std  = torch.tensor([0.229,0.224,0.225])[:,None,None]
        img = (img - mean) / std
        if torch.cuda.is_available(): img = img.cuda()

        feat = self.adapter(self.image_encoder(img))  # 1×256×64×64

        # 构建提示
        sp_emb, de_emb = None, None
        if points and len(points)>0:
            coords = torch.tensor([[(p[0]/img_np.shape[1], p[1]/img_np.shape[0]) for p in points]], dtype=torch.float32)
            labels = torch.tensor([[p[2] for p in points]], dtype=torch.long)
            sp_emb, de_emb = self.prompt_encoder(points=(coords,labels), boxes=None, masks=None)
        if boxes and len(boxes)>0:
            bx = torch.tensor(boxes, dtype=torch.float32)
            bx[:,[0,2]] /= img_np.shape[1]; bx[:,[1,3]] /= img_np.shape[0]
            sp_emb, de_emb = self.prompt_encoder(points=None, boxes=bx.unsqueeze(0), masks=None)
        if mask_hint is not None:
            m = torch.tensor(mask_hint, dtype=torch.float32)[None,None,:,:]
            sp_emb, de_emb = self.prompt_encoder(points=None, boxes=None, masks=m)

        low_res, iou = self.mask_decoder(
            image_embeddings=feat,
            image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sp_emb,
            dense_prompt_embeddings=de_emb,
            multimask_output=True,
        )
        H, W = img_np.shape[:2]
        mask_up = torch.nn.functional.interpolate(low_res, size=(H,W), mode="bilinear", align_corners=False)
        mask_up = mask_up[0].cpu()
        probs = torch.sigmoid(mask_up).numpy()
        best_idx = int(iou[0].argmax())
        best_mask = (probs[best_idx] > 0.5).astype(np.uint8)
        return best_mask, float(iou[0][best_idx]), probs

# ============================================================
# 2. 交互类（带自适应缩放 + 尺寸限制）
# ============================================================
class InteractiveSAM:
    def __init__(self, img_path, checkpoint="checkpoints/sam_vit_b_01ec64.pth"):
        # 读取原始图像
        self.img_orig = cv2.imread(img_path)
        self.img_orig = cv2.cvtColor(self.img_orig, cv2.COLOR_BGR2RGB)
        
        # ===== 新增：限制最长边为1024，防止内存爆炸 =====
        MAX_DIM = 1024
        h, w = self.img_orig.shape[:2]
        scale = min(MAX_DIM / h, MAX_DIM / w)
        if scale < 1.0:
            new_w = int(w * scale)
            new_h = int(h * scale)
            self.img_orig = cv2.resize(self.img_orig, (new_w, new_h), interpolation=cv2.INTER_AREA)
        # ==================================================

        self.h_orig, self.w_orig = self.img_orig.shape[:2]

        # 计算缩放比例（固定显示宽度 1000px）
        self.display_width = 1000
        self.scale = self.display_width / self.w_orig
        self.display_height = int(self.h_orig * self.scale)
        # 缓存缩放后的显示图像
        self.img_display = cv2.resize(self.img_orig, (self.display_width, self.display_height))

        # 模型
        self.model = LightweightSAM(checkpoint)
        if torch.cuda.is_available(): self.model = self.model.cuda()

        # 状态
        self.mode = "point"
        self.points = []       # 原始图像坐标 (x_orig, y_orig, label)
        self.boxes = []        # 原始图像坐标 (x1,y1,x2,y2)
        self.drawing_box = None
        self.mask_hint = None  # 原始图像尺寸的掩码
        self._redraw()

    # ---------- 坐标转换 ----------
    def _to_orig(self, x_disp, y_disp):
        """显示坐标 -> 原始坐标"""
        return int(x_disp / self.scale), int(y_disp / self.scale)

    # ---------- 重绘 ----------
    def _redraw(self):
        vis = self.img_display.copy()
        # 画点（需将原始坐标转回显示坐标）
        for (x_orig, y_orig, label) in self.points:
            x_disp = int(x_orig * self.scale)
            y_disp = int(y_orig * self.scale)
            color = (0, 255, 0) if label == 1 else (0, 0, 255)
            cv2.circle(vis, (x_disp, y_disp), max(1, int(5*self.scale)), color, -1)
        # 画框
        for (x1,y1,x2,y2) in self.boxes:
            x1d, y1d = int(x1*self.scale), int(y1*self.scale)
            x2d, y2d = int(x2*self.scale), int(y2*self.scale)
            cv2.rectangle(vis, (x1d,y1d), (x2d,y2d), (255,0,0), 2)
        # 画掩码涂鸦（显示坐标）
        if self.mask_hint is not None:
            mask_resized = cv2.resize(self.mask_hint.astype(np.uint8)*255,
                                      (self.display_width, self.display_height))
            vis[mask_resized > 0] = (0, 200, 0)
        # 模式文字
        cv2.putText(vis, f"mode={self.mode} | p=point b=box m=mask r=reset s=run q=quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
        cv2.imshow("SAM", vis)

    # ---------- 鼠标回调 ----------
    def on_mouse(self, event, x_disp, y_disp, flags, param):
        # 将显示坐标转为原始坐标
        x_orig, y_orig = self._to_orig(x_disp, y_disp)

        if self.mode == "point":
            if event == cv2.EVENT_LBUTTONDOWN:
                self.points.append((x_orig, y_orig, 1))
                self._redraw()
            elif event == cv2.EVENT_RBUTTONDOWN:
                self.points.append((x_orig, y_orig, 0))
                self._redraw()

        elif self.mode == "box":
            if event == cv2.EVENT_LBUTTONDOWN:
                self.drawing_box = [x_orig, y_orig, x_orig, y_orig]
            elif event == cv2.EVENT_MOUSEMOVE and self.drawing_box is not None:
                self.drawing_box[2] = x_orig
                self.drawing_box[3] = y_orig
                # 临时预览
                vis = self.img_display.copy()
                x1d,y1d = int(self.drawing_box[0]*self.scale), int(self.drawing_box[1]*self.scale)
                x2d,y2d = int(self.drawing_box[2]*self.scale), int(self.drawing_box[3]*self.scale)
                cv2.rectangle(vis, (x1d,y1d), (x2d,y2d), (255,0,0), 2)
                cv2.imshow("SAM", vis)
            elif event == cv2.EVENT_LBUTTONUP and self.drawing_box is not None:
                self.boxes.append(tuple(self.drawing_box))
                self.drawing_box = None
                self._redraw()

        elif self.mode == "mask":
            if event == cv2.EVENT_LBUTTONDOWN:
                if self.mask_hint is None:
                    self.mask_hint = np.zeros((self.h_orig, self.w_orig), dtype=np.uint8)
            if flags & cv2.EVENT_FLAG_LBUTTON:
                # 在原始图像尺寸上画圆（半径也要缩放）
                r = max(1, int(15 / self.scale))
                cv2.circle(self.mask_hint, (x_orig, y_orig), r, 1, -1)
                self._redraw()
                # 实时显示涂鸦
                vis = self.img_display.copy()
                mask_resized = cv2.resize(self.mask_hint.astype(np.uint8)*255,
                                          (self.display_width, self.display_height))
                vis[mask_resized > 0] = (0, 220, 0)
                cv2.imshow("SAM", vis)

    # ---------- 运行推理 ----------
    def run(self):
        with torch.no_grad():
            mask, iou, probs = self.model(
                self.img_orig,
                points=self.points if self.points else None,
                boxes=self.boxes if self.boxes else None,
                mask_hint=self.mask_hint,
            )
        overlay = self.img_orig.copy().astype(np.float32)  # 转为浮点防止溢出
        idx = mask == 1
        # 构造新颜色值：R 通道 +60，G/B 保持不变
        new_r = np.clip(overlay[idx, 0] + 60, 0, 255)
        new_g = overlay[idx, 1]
        new_b = overlay[idx, 2]
        overlay[idx] = np.stack([new_r, new_g, new_b], axis=-1)
        overlay = overlay.astype(np.uint8)  # 转回 uint8

        plt.figure(figsize=(14,4))
        plt.subplot(1,3,1); plt.imshow(self.img_orig); plt.title("Original"); plt.axis("off")
        plt.subplot(1,3,2); plt.imshow(probs[0], cmap="viridis", vmin=0, vmax=1)
        plt.title(f"Candidate 0 IoU={iou:.3f}"); plt.axis("off")
        plt.subplot(1,3,3); plt.imshow(overlay); plt.title("Best Mask"); plt.axis("off")
        plt.tight_layout(); plt.show()
        print(f"[✓] Best mask IoU = {iou:.4f}")
        # 关闭所有 plt 窗口，防止堆积
        plt.close('all')
        # 清理 GPU 缓存（可选）
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # ---------- 主循环 ----------
    def loop(self):
        cv2.namedWindow("SAM")
        cv2.setMouseCallback("SAM", self.on_mouse)
        print("""
======== SAM Interactive (自适应缩放 + 内存优化) ========
p : 点模式（左键前景 / 右键背景）
b : 框模式（拖拽画框）
m : 掩码涂鸦模式（左键涂抹）
r : 重置所有提示
s : 运行分割
q : 退出
=============================================""")
        while True:
            k = cv2.waitKey(20) & 0xFF
            if k == ord("q"): break
            elif k == ord("p"): self.mode = "point"; self._redraw()
            elif k == ord("b"): self.mode = "box"; self._redraw()
            elif k == ord("m"): self.mode = "mask"; self._redraw()
            elif k == ord("r"):
                self.points = []; self.boxes = []; self.drawing_box = None; self.mask_hint = None
                self._redraw()
            elif k == ord("s"):
                if not self.points and not self.boxes and self.mask_hint is None:
                    print("[!] 没有任何提示，先 p/b/m 添加提示")
                    continue
                self.run()
        cv2.destroyAllWindows()

# ============================================================
# 3. 入口
# ============================================================
if __name__ == "__main__":
    import sys
    img_path = sys.argv[1] if len(sys.argv) > 1 else "test.jpg"
    app = InteractiveSAM(img_path)
    app.loop()