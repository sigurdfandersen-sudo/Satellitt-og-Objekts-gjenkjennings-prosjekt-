"""
Qwen-sporets totrinnsdetektor — bygd fra bunnen av i PyTorch.

Inspirert av Faster R-CNN, men all kode er egen:
  - Backbone: eget konvolusjonsnettverk (ingen ferdig delnettverk).
  - Trinn 1 (RPN): egen ankergenerering + objectness-/boks-forslag.
  - RoI Align: egen bilineærutting av egenskaper per foreslått område.
  - Trinn 2: egen klassifisering (skip/bakgrunn) og boksregressjon.
  - NMS: egen overlappende-filtrering.

Ingen importer av ferdige detektorer, delnettverk eller treningssystemer.
Kun nn.Conv2d, tensorer, automatisk derivasjon og optimerere fra PyTorch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- backbone

class Backbone(nn.Module):
    """Eget konvolusjonsnettverk: 3x800x800 -> 256x50x50 (stride 16)."""

    def __init__(self):
        super().__init__()
        self.b1 = nn.Conv2d(3, 16, 3, padding=1)
        self.b2 = nn.Conv2d(16, 32, 3, padding=1)
        self.b3 = nn.Conv2d(32, 64, 3, padding=1)
        self.b4 = nn.Conv2d(64, 128, 3, padding=1)
        self.b5 = nn.Conv2d(128, 256, 3, padding=1)

    def forward(self, x):
        x = F.relu(self.b1(x))          # 800x800
        x = F.relu(self.b2(x))          # 800x800
        x = F.max_pool2d(x, 2)          # 400x400
        x = F.relu(self.b3(x))          # 400x400
        x = F.max_pool2d(x, 2)          # 200x200
        x = F.relu(self.b4(x))          # 200x200
        x = F.max_pool2d(x, 2)          # 100x100
        x = F.relu(self.b5(x))          # 100x100
        x = F.max_pool2d(x, 2)          # 50x50  (stride 16)
        return x


# ---------------------------------------------------------------- ankere og RPN

def generate_anchors(h_feat, w_feat, stride, scales):
    """Ankere som [x1, y1, x2, y2] i bildepiksler.

    Rekkefølge: posisjonsmajor, skår-minor — lokasjon 0 har anker for alle
    skårer først, så lokasjon 1 osvv. Dette matcher reshapingen av obj/reg.
    Returnerer tensor (h*w*len(scales), 4).
    """
    cy = (torch.arange(h_feat, dtype=torch.float32) + 0.5) * stride
    cx = (torch.arange(w_feat, dtype=torch.float32) + 0.5) * stride
    grid_y, grid_x = torch.meshgrid(cy, cx, indexing="ij")
    centers = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=1)  # (N,2)
    N = centers.shape[0]
    # Gjenta hver lokasjon len(scales) ganger, med skårene som den indre dimensjonen.
    rep_centers = centers.repeat_interleave(len(scales), dim=0)  # (N*A, 2)
    rep_sides = torch.tensor([s for _ in range(N) for s in scales],
                             dtype=torch.float32)                 # (N*A,)
    half = rep_sides / 2.0
    x1 = rep_centers[:, 0] - half
    y1 = rep_centers[:, 1] - half
    x2 = rep_centers[:, 0] + half
    y2 = rep_centers[:, 1] + half
    return torch.stack([x1, y1, x2, y2], dim=1)


def box_iou(boxes_a, boxes_b):
    """IoU mellom to sett [x1,y1,x2,y2], returnerer (Na, Nb)."""
    boxes_a = boxes_a.to(boxes_b.device)
    a1 = boxes_a[:, 0:1]
    a2 = boxes_a[:, 2:3]
    b1 = boxes_b[:, 0].view(1, -1)
    b2 = boxes_b[:, 2].view(1, -1)
    inter_x1 = torch.max(a1, b1)
    inter_y1 = torch.max(boxes_a[:, 1:2], boxes_b[:, 1].view(1, -1))
    inter_x2 = torch.min(a2, b2)
    inter_y2 = torch.min(boxes_a[:, 3:4], boxes_b[:, 3].view(1, -1))
    inter_w = (inter_x2 - inter_x1).clamp(min=0)
    inter_h = (inter_y2 - inter_y1).clamp(min=0)
    inter = inter_w * inter_h
    area_a = (a2 - a1) * (boxes_a[:, 3:4] - boxes_a[:, 1:2])
    area_b = (b2 - b1) * (boxes_b[:, 3].view(1, -1) - boxes_b[:, 1].view(1, -1))
    return inter / (area_a + area_b - inter + 1e-9)


class RPN(nn.Module):
    """Trinn 1: foreslår områder fra ankere på egenskapskartet."""

    def __init__(self, in_ch, n_scales, stride):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, in_ch, 3, padding=1)
        self.obj_head = nn.Conv2d(in_ch, 2 * n_scales, 1)   # 2 klasser per anker
        self.reg_head = nn.Conv2d(in_ch, 4 * n_scales, 1)   # dx, dy, dw, dh
        self.n_scales = n_scales
        self.stride = stride

    def forward(self, feat):
        B, C, H, W = feat.shape
        x = F.relu(self.conv(feat))
        # obj_head: (B, 2*n_scales, H, W) -> (B, H*W*n_scales, 2)
        # Rekkefølge: posisjonsmajor, skår-minor, sist [bakgrunn, skip] (matcher ankere).
        obj = (self.obj_head(x)
               .view(B, 2, self.n_scales, H, W)
               .permute(0, 3, 4, 2, 1)
               .reshape(B, H * W * self.n_scales, 2))
        # reg_head: (B, 4*n_scales, H, W) -> (B, H*W*n_scales, 4)
        reg = (self.reg_head(x)
               .view(B, 4, self.n_scales, H, W)
               .permute(0, 3, 4, 2, 1)
               .reshape(B, H * W * self.n_scales, 4))
        return obj, reg  # obj: (B, N*A, 2), reg: (B, N*A, 4)


def decode_anchors(anchors, deltas, img_w, img_h):
    """Anvend regressjons-deltas på ankere -> forslagsbokser i piksler.

    anchors: (N,4) [x1,y1,x2,y2]; deltas: (N,4) dx, dy, dw, dh.
    Hver anker er kvadratisk, så ankersiden er bare x2 - x1.
    """
    cx = (anchors[:, 0] + anchors[:, 2]) / 2
    cy = (anchors[:, 1] + anchors[:, 3]) / 2
    side = (anchors[:, 2] - anchors[:, 0]).clamp(min=1e-6)
    dx, dy, dw, dh = deltas.unbind(1)
    ncx = cx + dx * side
    ncy = cy + dy * side
    nw = side * torch.exp(dw.clamp(max=3.0))
    nh = side * torch.exp(dh.clamp(max=3.0))
    x1 = (ncx - nw / 2).clamp(min=0, max=img_w)
    y1 = (ncy - nh / 2).clamp(min=0, max=img_h)
    x2 = (ncx + nw / 2).clamp(min=0, max=img_w)
    y2 = (ncy + nh / 2).clamp(min=0, max=img_h)
    return torch.stack([x1, y1, x2, y2], dim=1)


# ---------------------------------------------------------------- RoI Align (egen)

def roi_align(feat, proposals, output_size, stride):
    """Bilineær uttaking av fast størrelse per forslagsboks. Egen implementasjon.

    feat: (C,H,W) egenskapskart; proposals: (R,4) [x1,y1,x2,y2] i bildepiksler.
    Returnerer (C,R,output_size,output_size).
    """
    C, H, W = feat.shape
    R = proposals.shape[0]
    out = output_size
    if R == 0:
        return feat.new_zeros((C, 0, out, out))

    idx = torch.arange(out, dtype=feat.dtype, device=feat.device)
    lo = idx / out                      # bin-kant 0..1
    hi = (idx + 1) / out
    sample = (lo + hi) / 2              # bin-senter

    x1 = proposals[:, 0].view(R, 1, 1)
    y1 = proposals[:, 1].view(R, 1, 1)
    w = (proposals[:, 2] - proposals[:, 0]).view(R, 1, 1).clamp(min=1e-6)
    h = (proposals[:, 3] - proposals[:, 1]).view(R, 1, 1).clamp(min=1e-6)

    px = x1 + w * sample.view(1, 1, out)   # (R,1,out)
    py = y1 + h * sample.view(1, out, 1)   # (R,out,1)
    px = px.expand(R, out, out)
    py = py.expand(R, out, out)

    fx = (px / stride).clamp(min=0, max=W - 1.0)
    fy = (py / stride).clamp(min=0, max=H - 1.0)

    x0 = fx.floor().long()
    y0 = fy.floor().long()
    x1i = (x0 + 1).clamp(max=W - 1)
    y1i = (y0 + 1).clamp(max=H - 1)
    wx = fx - x0.to(fx.dtype)
    wy = fy - y0.to(fy.dtype)

    flat = feat.view(C, H * W)
    def gather(yy, xx):
        pos = (yy * W + xx).view(1, -1).expand(C, -1)
        return torch.gather(flat, 1, pos).view(C, R, out, out)

    f00 = gather(y0, x0)
    f01 = gather(y0, x1i)
    f10 = gather(y1i, x0)
    f11 = gather(y1i, x1i)

    wxv = wx.view(1, R, out, out)
    wyv = wy.view(1, R, out, out)
    return (f00 * (1 - wxv) * (1 - wyv)
            + f01 * wxv * (1 - wyv)
            + f10 * (1 - wxv) * wyv
            + f11 * wxv * wyv)


def nms(boxes, scores, iou_thr):
    """Selvlaget NMS: beholder beste boks, fjerner de med høy IoU med den."""
    if boxes.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    kept = []
    while order.numel() > 0:
        best = order[0]
        kept.append(best)
        if order.numel() == 1:
            break
        ious = box_iou(boxes[best].view(1, -1), boxes[order[1:]])[0]
        order = order[1:][ious <= iou_thr]
    return torch.stack(kept)


# ---------------------------------------------------------------- hel modell

class QwenRCNN(nn.Module):
    """Totrinnsdetektor: backbone -> RPN -> RoI Align -> cls + boksreg."""

    def __init__(self, scales=(8, 16, 32), roi_out=7, nms_pre=300, nms_post=100):
        super().__init__()
        self.backbone = Backbone()
        self.rpn = RPN(256, len(scales), stride=16)
        self.scales = list(scales)
        self.roi_out = roi_out
        self.nms_pre = nms_pre
        self.nms_post = nms_post
        self.stride = 16
        # Trinn 2-hoder på flattenede RoI-egenskaper.
        # roi_align gir (C=256, R, s, s) -> flat (R, C*s*s).
        self.head_fc = nn.Linear(256 * roi_out * roi_out, 256)
        self.cls_head = nn.Linear(256, 2)   # 0=bakgrunn, 1=skip
        self.reg_head = nn.Linear(256, 4)

    def forward(self, images):
        """Gir forslag + tall for treningen; prediksjon lages i predict()."""
        B, _, H, W = images.shape
        feat = self.backbone(images)                      # (B,256,50,50)
        obj, reg = self.rpn(feat)                         # (B, N*A, 2/4)
        return {"feat": feat, "obj": obj, "reg": reg,
                "img_h": H, "img_w": W}

    @torch.no_grad()
    def propose(self, images):
        """Trinn 1 alene: objectness + dekodet forslagsbokser per bilde."""
        out = self.forward(images)
        feat = out["feat"]
        B, C, Hf, Wf = feat.shape
        proposals_per_img = []
        scores_per_img = []
        for b in range(B):
            anchors = generate_anchors(Hf, Wf, self.stride, self.scales).to(feat.device)
            obj_b = out["obj"][b]                          # (N*A, 2)
            reg_b = out["reg"][b]                          # (N*A, 4)
            boxes = decode_anchors(anchors, reg_b,
                                   out["img_w"], out["img_h"])
            scores = torch.softmax(obj_b, dim=1)[:, 1]     # sjanse for 'skip'
            # Toppre før NMS, deretter NMS, deretter øvre grense.
            k = min(self.nms_pre, scores.numel())
            top = scores.topk(k).indices
            kept = nms(boxes[top], scores[top], 0.6)
            sel = top[kept][: self.nms_post]
            proposals_per_img.append(boxes[sel])
            scores_per_img.append(scores[sel])
        return proposals_per_img, scores_per_img

    def head(self, feat, proposals):
        """Trinn 2: RoI Align + klassifisering + boksjustering."""
        roi = roi_align(feat, proposals, self.roi_out, self.stride)  # (C,R,s,s)
        flat = roi.permute(1, 0, 2, 3).reshape(-1, 256 * self.roi_out * self.roi_out)  # (R, C*s*s)
        h = F.relu(self.head_fc(flat))
        cls = self.cls_head(h)                                       # (R,2)
        reg = self.reg_head(h)                                       # (R,4)
        return cls, reg, proposals

    @torch.no_grad()
    def predict(self, image):
        """Én prediksjon: bilde tensor (3,H,W) -> list av funn.

        Farg(er): [x_min, y_min, bredde, høyde] i opprinelig bildepiksler.
        Returnerer (detections, all_boxes, all_scores).
        """
        self.eval()
        img = image.unsqueeze(0)                      # (1,3,H,W)
        out = self.forward(img)
        feat = out["feat"][0]
        proposals, scores = self.propose(img)
        proposals = proposals[0]
        scores = scores[0]
        if proposals.shape[0] == 0:
            return [], [], []
        cls, reg, boxes = self.head(feat, proposals)
        # Refiner bokser med trinn 2 (senter/dimensjon-delta relativt til forslaget).
        cx = (boxes[:, 0] + boxes[:, 2]) / 2
        cy = (boxes[:, 1] + boxes[:, 3]) / 2
        w = (boxes[:, 2] - boxes[:, 0]).clamp(min=1e-6)
        h = (boxes[:, 3] - boxes[:, 1]).clamp(min=1e-6)
        ncx = cx + reg[:, 0] * w
        ncy = cy + reg[:, 1] * h
        nw = w * torch.exp(reg[:, 2].clamp(max=2.0))
        nh = h * torch.exp(reg[:, 3].clamp(max=2.0))
        H, W = img.shape[-2], img.shape[-1]
        x1 = (ncx - nw / 2).clamp(0, W)
        y1 = (ncy - nh / 2).clamp(0, H)
        x2 = (ncx + nw / 2).clamp(0, W)
        y2 = (ncy + nh / 2).clamp(0, H)
        ref_box = torch.stack([x1, y1, x2, y2], dim=1)
        ship_score = torch.softmax(cls, dim=1)[:, 1]
        keep = nms(ref_box, ship_score, 0.5)
        boxes_out = ref_box[keep]
        scores_out = ship_score[keep]
        dets = []
        for box, sc in zip(boxes_out.tolist(), scores_out.tolist()):
            dets.append({
                "score": round(float(sc), 4),
                "bbox": [round(box[0], 2), round(box[1], 2),
                         round(box[2] - box[0], 2), round(box[3] - box[1], 2)],
            })
        return dets, boxes_out, scores_out