"""
Trenings- og prediksjonslogg for Qwen-sporet (trinn 2 og 3).

Bruk:
  python verify_qwen.py --project-root <hovedmappe> [--smoke]

--smoke: én bilde, én batch, ett optimizer-steg og én prediksjon.
Uten --smoke: bare dataprover (ingen modellkjøring).

Ingen pakker installeres, ingen trening utover ett steg, ingen filer skrives
til datasettet eller til andre spor.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
from PIL import Image

from qwen_rcnn.data import HRSSIDataset
from qwen_rcnn.model import (QwenRCNN, box_iou, generate_anchors,
                             decode_anchors, roi_align, nms)

IMG_SIZE = 800


def collate(batch, device):
    """Tensor fra PIL-bilder + bokslister (bokser som tensors på device)."""
    imgs = torch.stack([torch.from_numpy(
        __import__("numpy").asarray(s["image"], dtype="float32")
    ).permute(2, 0, 1) / 255.0 for s in batch]).to(device)
    boxes = [[torch.tensor(b, dtype=torch.float32, device=device) for b in s["boxes"]]
             for s in batch]
    return imgs, boxes


def _xywh_to_x1y1x2y2(gt_boxes, device):
    """COCO-format [x, y, w, h] -> [x1, y1, x2, y2] for box_iou."""
    out = []
    for b in gt_boxes:
        t = b if torch.is_tensor(b) else torch.tensor(b, dtype=torch.float32)
        out.append(torch.tensor([t[0], t[1], t[0] + t[2], t[1] + t[3]],
                                dtype=torch.float32, device=device))
    return out


def assign_labels(anchors, gt_boxes, iou_thr=0.7, low=0.3):
    """Koble forslag til fasit: matched > 0.7 IoU (skip), 0.3-0.7 (bagrunn),
    ellers ignoreres forslaget i RPN-tapet. Returnerer label, reg-delta-mål,
    og indeks for de som deltar."""
    N = anchors.shape[0]
    labels = torch.full((N,), -1, dtype=torch.long, device=anchors.device)
    targets = torch.zeros((N, 4), device=anchors.device)
    if gt_boxes:
        gt = torch.stack([tb for tb in gt_boxes], dim=0)  # list av tensors -> (M,4)
        ious = box_iou(anchors, gt)  # (N, M)
        best_iou, best = ious.max(dim=1)  # max gir (verdier, indekser)
        matched = best_iou >= iou_thr
        labels[matched] = 1
        labels[(~matched) & (best_iou >= low)] = 0
        # Delta-mål for matched: ny senter/bredde/høyde relativ til anker.
        acx = (anchors[:, 0] + anchors[:, 2]) / 2
        acy = (anchors[:, 1] + anchors[:, 3]) / 2
        asid = (anchors[:, 2] - anchors[:, 0]).clamp(min=1e-6)  # ankerside
        gt = gt[best[matched]]
        gxc = (gt[:, 0] + gt[:, 2]) / 2
        gyc = (gt[:, 1] + gt[:, 3]) / 2
        gw = (gt[:, 2] - gt[:, 0]).clamp(min=1e-6)
        gh = (gt[:, 3] - gt[:, 1]).clamp(min=1e-6)
        targets[matched, 0] = (gxc - acx[matched]) / asid[matched]
        targets[matched, 1] = (gyc - acy[matched]) / asid[matched]
        targets[matched, 2] = torch.log(gw / asid[matched]).clamp(max=3.0)
        targets[matched, 3] = torch.log(gh / asid[matched]).clamp(max=3.0)
    return labels, targets


def rpn_loss(obj, reg, labels, targets):
    """Objekthets-kryssentropi på deltakende ankere + glatt L1 på matched."""
    pos = labels >= 0
    if pos.sum() == 0:
        return obj.new_zeros(()), obj.new_zeros(())
    cls_loss = F.cross_entropy(obj[pos], labels[pos])
    matched = labels == 1
    if matched.sum() == 0:
        reg_loss = obj.new_zeros(())
    else:
        reg_loss = F.smooth_l1_loss(reg[matched], targets[matched])
    return cls_loss, reg_loss


def head_loss(cls, reg, proposals, gt_boxes, pos_iou_thr=0.5, neg_iou_thr=0.3):
    """Klassifiserings- og boksregressjonstap for trinn 2."""
    R = cls.shape[0]
    device = cls.device
    if R == 0 or not gt_boxes:
        return cls.new_zeros(()), cls.new_zeros(())
    gt = torch.stack([tb for tb in gt_boxes], dim=0)  # list av tensors -> (M,4)
    ious = box_iou(proposals, gt)
    best_iou, best = ious.max(dim=1)  # max gir (verdier, indekser)
    pos = best_iou >= pos_iou_thr
    neg = (best_iou < neg_iou_thr) & (best_iou >= 0.0)
    labels = torch.zeros(R, dtype=torch.long, device=device)
    labels[pos] = 1
    labels[neg] = 0
    # Boksregresjon bare på positive (som i standard totrinnsdeteksjon).
    cx = (proposals[:, 0] + proposals[:, 2]) / 2
    cy = (proposals[:, 1] + proposals[:, 3]) / 2
    w = (proposals[:, 2] - proposals[:, 0]).clamp(min=1e-6)
    h = (proposals[:, 3] - proposals[:, 1]).clamp(min=1e-6)
    if pos.sum() > 0:
        g = gt[best[pos]]
        t = torch.zeros((int(pos.sum()), 4), device=device)
        t[:, 0] = ((g[:, 0] + g[:, 2]) / 2 - cx[pos]) / w[pos]
        t[:, 1] = ((g[:, 1] + g[:, 3]) / 2 - cy[pos]) / h[pos]
        t[:, 2] = torch.log((g[:, 2] - g[:, 0]) / w[pos]).clamp(max=2.0)
        t[:, 3] = torch.log((g[:, 3] - g[:, 1]) / h[pos]).clamp(max=2.0)
        reg_target, reg_mask = t, torch.ones(pos.sum(), dtype=torch.bool)
    else:
        reg_target = cls.new_zeros((0, 4))
        reg_mask = torch.zeros(0, dtype=torch.bool)
    cls_loss = F.cross_entropy(cls, labels)
    if reg_mask.sum() == 0:
        reg_loss = cls.new_zeros(())
    else:
        reg_loss = F.smooth_l1_loss(reg[reg_mask], reg_target)
    return cls_loss, reg_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", required=True)
    ap.add_argument("--smoke", action="store_true",
                    help="kjør én batch, ett optimizer-steg og én prediksjon")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    root = args.project_root
    device = torch.device(args.device)

    # --- Trinn 1: dataprover -------------------------------------------------
    ds_train = HRSSIDataset(root, split="train")
    ds_val = HRSSIDataset(root, split="val")
    print(f"[data] treningsoppføringer: {len(ds_train)}")
    print(f"[data] valideringsoppføringer: {len(ds_val)}")
    print(f"[data] første: {ds_train.first_sample_summary()}")

    batch = [ds_train[0], ds_train[1]]  # to små oppføringer
    imgs, boxes = collate(batch, device)
    print(f"[batch] former: imgs={tuple(imgs.shape)}, "
          f"gt-bokser per bilde={[len(b) for b in boxes]}")

    if not args.smoke:
        print("[OK] Bare datakontrollert. Bruk --smoke for modellkjøring.")
        return 0

    # --- Trinn 2: modell, tap, ett optimizer-steg ---------------------------
    model = QwenRCNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[modell] parametere: {n_params:,} (nyinitialisert)")
    print(f"[modell] device: {device}")

    # Én foroverpassering
    out = model(imgs)
    print(f"[fremover] feat={tuple(out['feat'].shape)}, "
          f"obj={tuple(out['obj'].shape)}, reg={tuple(out['reg'].shape)}")
    assert torch.isfinite(out["feat"]).all(), "feat har NaN/Inf"
    assert torch.isfinite(out["obj"]).all(), "obj har NaN/Inf"
    assert torch.isfinite(out["reg"]).all(), "reg har NaN/Inf"
    print("[fremover] alle utdata endelige (ingen NaN/Inf)")

    # Sett opp RPN-mål per bilde, summert over batchen.
    Hf, Wf = out["feat"].shape[-2:]
    anchors = generate_anchors(Hf, Wf, 16, [8, 16, 32]).to(device)
    total_cls, total_reg = torch.zeros((), device=device), torch.zeros((), device=device)
    for b in range(imgs.shape[0]):
        obj_b = out["obj"][b]   # (7500, 2) — samme ankerkanal for alle bilder
        reg_b = out["reg"][b]   # (7500, 4)
        gt_xyxy = _xywh_to_x1y1x2y2(boxes[b], device)  # COCO xywh -> x1y1x2y2
        labels, targets = assign_labels(anchors, gt_xyxy)
        labels = labels.to(device)
        targets = targets.to(device)
        c, r = rpn_loss(obj_b, reg_b, labels, targets)
        total_cls = total_cls + c
        total_reg = total_reg + r
    rpn_loss_total = (total_cls + 0.1 * total_reg) / imgs.shape[0]
    print(f"[loss] RPN: cls={total_cls.item()/imgs.shape[0]:.4f} "
          f"reg={total_reg.item()/imgs.shape[0]:.4f} "
          f"total={rpn_loss_total.item():.4f}")
    assert torch.isfinite(rpn_loss_total), "RPN-tap ikke endelig"

    # Trinn 2-tap: foreslå områder med obj-heads softmax + NMS, koble til fasit.
    proposals_list, scores_list = model.propose(imgs)
    h_cls_total, h_reg_total = torch.zeros((), device=device), torch.zeros((), device=device)
    n_pos_total = 0
    for b in range(imgs.shape[0]):
        feat_b = out["feat"][b]
        prop_b = proposals_list[b]
        if prop_b.shape[0] == 0:
            continue
        cls_b, reg_b, boxes_b = model.head(feat_b, prop_b)
        gt_xyxy = _xywh_to_x1y1x2y2(boxes[b], device)
        c, r = head_loss(cls_b, reg_b, prop_b, gt_xyxy)
        h_cls_total = h_cls_total + c
        h_reg_total = h_reg_total + r
    head_total = (h_cls_total + h_reg_total) / imgs.shape[0]
    print(f"[loss] hode: cls={h_cls_total.item()/imgs.shape[0]:.4f} "
          f"reg={h_reg_total.item()/imgs.shape[0]:.4f} "
          f"total={head_total.item():.4f}")
    assert torch.isfinite(head_total), "Hode-tap ikke endelig"

    loss = rpn_loss_total + head_total
    print(f"[loss] samlet: {loss.item():.4f}")

    opt = torch.optim.SGD(model.parameters(), lr=1e-5, momentum=0.9)
    t0 = time.time()
    opt.zero_grad()
    loss.backward()
    grad_ok = all(p.grad is not None and torch.isfinite(p.grad).all()
                  for p in model.parameters() if p.grad is not None)
    print(f"[optimizer]-gradient finite: {grad_ok}")
    opt.step()
    print(f"[optimizer] ett steg på batch på 2 bilder, tid: {time.time()-t0:.2f}s")

    # --- Trinn 3: én prediksjon og eksportformat ----------------------------
    sample = ds_val[0]
    img = sample["image"]
    arr = torch.from_numpy(__import__("numpy").asarray(img, dtype="float32"))
    tensor = arr.permute(2, 0, 1) / 255.0
    dets, all_boxes, all_scores = model.predict(tensor.to(device))
    export = {
        "image_id": sample["image_id"],
        "file_name": sample["file_name"],
        "image_size": [img.width, img.height],
        "class": "ship",
        "processed": True,
        "detections": [{"score": d["score"], "bbox": d["bbox"]} for d in dets],
    }
    print("[prediksjon] eksportert JSON-post:")
    print(json.dumps(export, indent=2, ensure_ascii=False))
    assert export["image_id"] == sample["image_id"]
    for d in export["detections"]:
        x, y, w, h = d["bbox"]
        assert 0 <= x and 0 <= y and x + w <= img.width and y + h <= img.height, \
            f"Boks utenfor bilde: {d['bbox']}"
        assert w > 0 and h > 0
    print("[prediksjon] alle bokser innenfor bildestørrelsen, format riktige")
    print(f"[prediksjon] antall funn: {len(export['detections'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())