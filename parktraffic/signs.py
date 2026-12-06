"""Traffic sign recognition.

A compact CNN classifier over the 43 GTSRB sign classes, applied to
sign crops. Sign regions are proposed by red-rim colour segmentation
(the border colour of prohibitory and warning signs) and, for stop
signs, by the COCO class of the main detector. The classifier is the
evaluated component: it is trained and tested on the GTSRB splits.
"""
from __future__ import annotations

GTSRB_LABELS = [
    "Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60",
    "Speed limit 70", "Speed limit 80", "End of speed limit 80",
    "Speed limit 100", "Speed limit 120", "No passing",
    "No passing for vehicles over 3.5t", "Right-of-way at intersection",
    "Priority road", "Yield", "Stop", "No vehicles",
    "Vehicles over 3.5t prohibited", "No entry", "General caution",
    "Dangerous curve left", "Dangerous curve right", "Double curve",
    "Bumpy road", "Slippery road", "Road narrows", "Road work",
    "Traffic signals", "Pedestrians", "Children crossing", "Bicycles crossing",
    "Beware of ice/snow", "Wild animals crossing", "End of all limits",
    "Turn right ahead", "Turn left ahead", "Ahead only", "Go straight or right",
    "Go straight or left", "Keep right", "Keep left", "Roundabout mandatory",
    "End of no passing", "End of no passing for vehicles over 3.5t",
]
UNCERTAIN_THRESHOLD = 0.60


def label_for(class_id):
    if 0 <= int(class_id) < len(GTSRB_LABELS):
        return GTSRB_LABELS[int(class_id)]
    return "Unknown sign"


def propose_sign_regions(frame, min_area=400, max_area=60000):
    """Red-rim sign proposals via HSV colour segmentation.
    Returns a list of boxes [x1, y1, x2, y2]."""
    import cv2
    import numpy as np
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array((0, 90, 80)), np.array((10, 255, 255)))
    mask2 = cv2.inRange(hsv, np.array((160, 90, 80)), np.array((180, 255, 255)))
    mask = cv2.bitwise_or(mask1, mask2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_area <= area <= max_area):
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        if h == 0 or not (0.6 <= w / h <= 1.6):
            continue
        boxes.append([x, y, x + w, y + h])
    return boxes


def _build_net(num_classes=43):
    import torch

    class SignNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.features = torch.nn.Sequential(
                torch.nn.Conv2d(3, 32, 3, padding=1), torch.nn.ReLU(),
                torch.nn.MaxPool2d(2),
                torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.ReLU(),
                torch.nn.MaxPool2d(2),
                torch.nn.Conv2d(64, 128, 3, padding=1), torch.nn.ReLU(),
                torch.nn.MaxPool2d(2),
            )
            self.head = torch.nn.Sequential(
                torch.nn.Flatten(),
                torch.nn.Linear(128 * 4 * 4, 256), torch.nn.ReLU(),
                torch.nn.Dropout(0.3),
                torch.nn.Linear(256, num_classes),
            )

        def forward(self, x):
            return self.head(self.features(x))

    return SignNet()


class SignClassifier:
    """CNN classifier for 32x32 sign crops (GTSRB classes)."""

    def __init__(self, weights_path=None, device="cpu"):
        import torch
        self.device = device
        self.model = _build_net()
        self.trained = False
        if weights_path:
            from pathlib import Path
            if Path(weights_path).exists():
                self.model.load_state_dict(torch.load(weights_path, map_location=device))
                self.trained = True
        self.model.eval()

    def _probs(self, crop_bgr):
        import cv2
        import numpy as np
        import torch
        img = cv2.resize(crop_bgr, (32, 32))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.tensor(img.transpose(2, 0, 1))[None]
        with torch.no_grad():
            return torch.softmax(self.model(x), dim=1)[0]

    def predict(self, crop_bgr):
        """Returns {class_id, label, confidence, uncertain}."""
        probs = self._probs(crop_bgr)
        conf, cls = float(probs.max()), int(probs.argmax())
        return {"class_id": cls, "label": label_for(cls),
                "confidence": round(conf, 3),
                "uncertain": conf < UNCERTAIN_THRESHOLD}

    def predict_topk(self, crop_bgr, k=3):
        """Returns the top-k predictions, best first, each
        {class_id, label, confidence, uncertain}."""
        import torch
        probs = self._probs(crop_bgr)
        top = torch.topk(probs, min(k, int(probs.numel())))
        return [{"class_id": int(i), "label": label_for(int(i)),
                 "confidence": round(float(p), 3),
                 "uncertain": float(p) < UNCERTAIN_THRESHOLD}
                for p, i in zip(top.values, top.indices)]
