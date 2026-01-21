import os
import cv2
import torch
import numpy as np
import folder_paths

from ultralytics import YOLO
from segment_anything import sam_model_registry, SamPredictor

# ---------------------------------------------------------
# Register custom model folders with ComfyUI
# ---------------------------------------------------------
folder_paths.add_model_folder_path(
    "yolos",
    os.path.join(folder_paths.models_dir, "yolos")
)

folder_paths.add_model_folder_path(
    "sams",
    os.path.join(folder_paths.models_dir, "sams")
)


class LogoMaskNode:
    """
    Detect logos using YOLO and generate precise masks using SAM.
    Masks are returned in top-to-bottom order (higher in image first).
    """

    # ---- Model caches (dict keyed by model name) ----
    _yolo_models = {}
    _sam_predictor = None

    def __init__(self):
        # Load SAM only once
        if LogoMaskNode._sam_predictor is None:
            sam_path = folder_paths.get_full_path("sams", "sam_vit_h_4b8939.pth")
            if sam_path is None:
                raise FileNotFoundError(
                    "sam_vit_h_4b8939.pth not found.\n"
                    "Expected: models/sams/sam_vit_h_4b8939.pth"
                )

            sam = sam_model_registry["vit_h"](checkpoint=sam_path)
            sam.to("cuda")
            sam.eval()
            LogoMaskNode._sam_predictor = SamPredictor(sam)

        self.sam = LogoMaskNode._sam_predictor

    # ---------------------------------------------------------
    # ComfyUI interface
    # ---------------------------------------------------------
    @classmethod
    def INPUT_TYPES(cls):
        yolo_models = folder_paths.get_filename_list("yolos")
        if not yolo_models:
            yolo_models = ["No models found"]

        return {
            "required": {
                "image": ("IMAGE",),
                "yolo_model": (yolo_models, {"default": yolo_models[0]}),
            }
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "INT")
    RETURN_NAMES = ("masked_logos", "logo_masks", "logo_count")
    FUNCTION = "mask_logos"
    CATEGORY = "image/segmentation"

    # ---------------------------------------------------------
    # Main logic
    # ---------------------------------------------------------
    def mask_logos(self, image, yolo_model):
        """
        image: [B, H, W, 3] float32 in [0,1]
        yolo_model: selected YOLO model filename
        """
        device = image.device
        batch_size = image.shape[0]

        # ---- Load YOLO model if not cached ----
        if yolo_model not in LogoMaskNode._yolo_models:
            yolo_path = folder_paths.get_full_path("yolos", yolo_model)
            if yolo_path is None:
                raise FileNotFoundError(
                    f"{yolo_model} not found.\n"
                    f"Expected: models/yolos/{yolo_model}"
                )
            print(f"Loading YOLO model: {yolo_model}")
            LogoMaskNode._yolo_models[yolo_model] = YOLO(yolo_path)

        yolo = LogoMaskNode._yolo_models[yolo_model]

        masked_images = []
        mask_images = []

        for b in range(batch_size):
            # ---- Convert to numpy BGR for YOLO ----
            rgb = (image[b].cpu().numpy() * 255).astype(np.uint8)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            # ---- YOLO detection ----
            results = yolo(bgr, verbose=False)[0]
            if results.boxes is None or len(results.boxes) == 0:
                continue

            boxes = results.boxes.xyxy.cpu().numpy()
            # Sort boxes by top edge (y1) for top-to-bottom order
            boxes = sorted(boxes, key=lambda b: b[1])

            # ---- Prepare SAM ----
            self.sam.set_image(rgb)

            for box in boxes:
                x1, y1, x2, y2 = map(int, box.tolist())
                sam_box = np.array([x1, y1, x2, y2])

                masks, _, _ = self.sam.predict(
                    box=sam_box,
                    multimask_output=False
                )
                mask = masks[0].astype(np.uint8)

                # ---- Masked image ----
                masked = cv2.bitwise_and(bgr, bgr, mask=mask)
                masked = cv2.cvtColor(masked, cv2.COLOR_BGR2RGB)
                masked_tensor = torch.from_numpy(masked).float() / 255.0
                masked_images.append(masked_tensor)

                # ---- Mask image (3 channels) ----
                mask_3ch = np.repeat(mask[:, :, None], 3, axis=2)
                mask_tensor = torch.from_numpy(mask_3ch).float()
                mask_images.append(mask_tensor)

        # ---- Handle case: no logos ----
        if len(masked_images) == 0:
            empty = torch.zeros_like(image[:1])
            return empty, empty, 0

        masked_batch = torch.stack(masked_images).to(device)
        mask_batch = torch.stack(mask_images).to(device)

        return masked_batch, mask_batch, masked_batch.shape[0]


# ---------------------------------------------------------
# Node registration
# ---------------------------------------------------------
NODE_CLASS_MAPPINGS = {
    "LogoMask": LogoMaskNode
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LogoMask": "YOLO + SAM Logo Mask"
}
