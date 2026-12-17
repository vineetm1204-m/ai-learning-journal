import torch
import torch.nn as nn
import torchvision
import time
import os

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 1
IMG_SIZE = 416
NUM_CLASSES = 20  # VOC classes
NUM_BATCHES = 10  # Timing iterations
WARMUP = 3

# ------------------------------------------------------------
# 1. Minimal YOLOv1-style Architecture (One-Stage)
# ------------------------------------------------------------
class MinimalYOLOv1(nn.Module):
    """
    Simplified YOLOv1 architecture for demonstration.
    Grid: SxS, B boxes per cell, C classes.
    Output: (Batch, S, S, B*5 + C) -> (x, y, w, h, conf) * B + class_probs
    """
    def __init__(self, S=7, B=2, C=20):
        super().__init__()
        self.S, self.B, self.C = S, B, C
        # Backbone: Tiny Darknet-19 style
        self.backbone = nn.Sequential(
            self._conv_block(3, 64), nn.MaxPool2d(2, 2),
            self._conv_block(64, 128), nn.MaxPool2d(2, 2),
            self._conv_block(128, 256), self._conv_block(256, 256), self._conv_block(256, 512), nn.MaxPool2d(2, 2),
            self._conv_block(512, 512), self._conv_block(512, 512), self._conv_block(512, 1024), nn.MaxPool2d(2, 2),
            self._conv_block(1024, 1024), self._conv_block(1024, 1024),
        )
        # Head: Fully connected layers (original YOLO) or Conv (modern)
        # Using Conv for spatial preservation & speed
        self.head = nn.Sequential(
            nn.Conv2d(1024, 1024, 3, padding=1), nn.LeakyReLU(0.1),
            nn.Conv2d(1024, B * 5 + C, 1) # 1x1 conv to prediction tensor
        )

    def _conv_block(self, in_c, out_c):
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.LeakyReLU(0.1)
        )

    def forward(self, x):
        # x: (B, 3, 448, 448) -> Backbone -> (B, 1024, 7, 7) assuming 448 input
        # For 416 input: 416/32 = 13. We adjust S=13.
        feat = self.backbone(x)
        pred = self.head(feat) # (B, B*5+C, S, S)
        # Permute to (B, S, S, B*5+C) for standard YOLO loss format
        pred = pred.permute(0, 2, 3, 1)
        return pred

# ------------------------------------------------------------
# 2. R-CNN Family Representative: Faster R-CNN (Two-Stage)
# ------------------------------------------------------------
def get_faster_rcnn(num_classes):
    # Load pretrained on COCO, swap head for NUM_CLASSES
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(in_features, num_classes)
    return model

# ------------------------------------------------------------
# 3. Experiment Runner
# ------------------------------------------------------------
def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def run_inference(model, dummy_input, name, is_rcnn=False):
    model.eval()
    model.to(DEVICE)
    dummy_input = dummy_input.to(DEVICE)
    
    # Warmup
    with torch.no_grad():
        for _ in range(WARMUP):
            _ = model(dummy_input)
    
    # Timed
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    with torch.no_grad():
        for _ in range(NUM_BATCHES):
            _ = model(dummy_input)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    end = time.time()
    
    avg_time = (end - start) / NUM_BATCHES * 1000 # ms
    fps = 1000 / avg_time if avg_time > 0 else 0
    
    # Output Structure Inspection
    with torch.no_grad():
        out = model(dummy_input)
    
    print(f"\n{'='*20} {name} {'='*20}")
    print(f"Device: {DEVICE} | Params: {count_params(model)/1e6:.2f}M")
    print(f"Avg Inference Time: {avg_time:.2f} ms | FPS: {fps:.2f}")
    
    if is_rcnn:
        # FasterRCNN returns List[Dict{'boxes', 'labels', 'scores'}]
        print(f"Output Type: List[Dict] (Length: {len(out)})")
        if len(out) > 0:
            print(f"  Boxes shape: {out[0]['boxes'].shape}") # [N, 4]
            print(f"  Labels shape: {out[0]['labels'].shape}") # [N]
            print(f"  Scores shape: {out[0]['scores'].shape}") # [N]
            print("  Mechanism: Region Proposal Network (RPN) -> RoI Align -> Classification/Regression Heads")
    else:
        # YOLO returns Tensor (B, S, S, B*5+C)
        print(f"Output Type: Tensor {out.shape}")
        print(f"  Grid Size (S): {out.shape[1]} | Channels: {out.shape[3]} (B*5 + C)")
        print("  Mechanism: Single Forward Pass -> Dense Grid Prediction (No RoI Pooling)")

    return avg_time

# ------------------------------------------------------------
# Main Execution
# ------------------------------------------------------------
if __name__ == "__main__":
    print(f"--- Day 144: Object Detection Overview (YOLO vs R-CNN) ---")
    print(f"Running on: {DEVICE.upper()}")

    # Input: YOLOv1 originally 448, FasterRCNN expects 800ish but handles any.
    # We use 416x416 (common YOLOv3+ size) for fair tensor comparison.
    # Note: Torchvision FasterRCNN resizes internally via GeneralizedRCNNTransform.
    dummy_img = torch.randn(BATCH_SIZE, 3, IMG_SIZE, IMG_SIZE)

    # 1. YOLO (One-Stage) - Adjust S for 416 input (416/32=13)
    print("\n[1/2] Initializing Minimal YOLOv1 (One-Stage)...")
    yolo_model = MinimalYOLOv1(S=13, B=2, C=NUM_CLASSES)
    yolo_time = run_inference(yolo_model, dummy_img, "YOLOv1 (Minimal)")

    # 2. Faster R-CNN (Two-Stage)
    print("\n[2/2] Initializing Faster R-CNN ResNet50 FPN (Two-Stage)...")
    rcnn_model = get_faster_rcnn(NUM_CLASSES + 1) # +1 for background
    rcnn_time = run_inference(rcnn_model, dummy_img, "Faster R-CNN", is_rcnn=True)

    # Summary
    print(f"\n{'='*60}")
    print("COMPARISON SUMMARY")
    print(f"{'='*60}")
    print(f"{'Model':<25} | {'Type':<12} | {'Params (M)':<12} | {'Latency (ms)':<14} | {'Key Characteristic'}")
    print(f"{'-'*25}-|-{'-'*12}-|-{'-'*12}-|-{'-'*14}-|-{'-'*40}")
    print(f"{'YOLOv1 (Minimal)':<25} | {'One-Stage':<12} | {count_params(yolo_model)/1e6:<12.2f} | {yolo_time:<14.2f} | Dense grid regression, Fast, Global context")
    print(f"{'Faster R-CNN (R50)':<25} | {'Two-Stage':<12} | {count_params(rcnn_model)/1e6:<12.2f} | {rcnn_time:<14.2f} | Region Proposals + RoI Align, Accurate, Slower")
    print(f"\nNote: YOLO predicts (x,y,w,h,conf) for B boxes + C classes per grid cell simultaneously.")
    print(f"      R-CNN separates 'Where' (RPN) from 'What' (RoI Head).")
    print(f"      Modern YOLO (v5/v8+) uses Anchor-Free / Decoupled Heads but retains One-Stage paradigm.")