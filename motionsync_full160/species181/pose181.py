"""SuperAnimal keypoint vocabulary in official DeepLabCut channel order."""

_PARTS = {
    "QUADRUPED": "nose upper_jaw lower_jaw mouth_end_right mouth_end_left right_eye right_earbase right_earend right_antler_base right_antler_end left_eye left_earbase left_earend left_antler_base left_antler_end neck_base neck_end throat_base throat_end back_base back_end back_middle tail_base tail_end front_left_thai front_left_knee front_left_paw front_right_thai front_right_knee front_right_paw back_left_paw back_left_thai back_right_thai back_left_knee back_right_knee back_right_paw belly_bottom body_middle_right body_middle_left",
    "AVIAN": "back bill belly breast crown forehead left_eye left_leg left_wing_tip left_wrist nape right_eye right_leg right_wing_tip right_wrist tail_tip throat neck tail_left tail_right upper_spine upper_half_spine lower_half_spine right_foot left_foot left_half_chest right_half_chest chin left_tibia right_tibia lower_spine upper_half_neck lower_half_neck left_chest right_chest upper_neck left_wing_shoulder left_wing_elbow right_wing_shoulder right_wing_elbow upper_cere lower_cere",
}


def names(species):
    return _PARTS[species].split()

# Public Hugging Face repositories and SHA256 of their ResNet50 GN checkpoints.
_MODELS = {
    "QUADRUPED": (
        "mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped",
        "superanimal_quadruped_resnet_50.pt",
        "ffb3386f84996ad2fc8e642239e70e9a1e558c49cc3e7e14c19ed4024d549a3d",
    ),
    "AVIAN": (
        "DeepLabCut/DeepLabCutModelZoo-SuperAnimal-Bird",
        "superanimal_bird_resnet_50.pt",
        "5638eefbe88222430d13b48a189655a3d6bb0d7f891099de9a60c4310f77d613",
    ),
}


def load(species):
    """Build the top-down SuperAnimal predictor in motion/env. No network access."""
    import hashlib
    from pathlib import Path

    import cv2
    import numpy as np
    import timm
    import torch

    repo, filename, digest = _MODELS[species]
    path = Path.home() / ".motionsync" / "models" / "R181" / filename
    if not path.is_file():
        raise FileNotFoundError(f"Download https://huggingface.co/{repo}/resolve/main/{filename} to {path}")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Invalid SHA-256 for {path}")
    weights = torch.load(path, map_location="cpu", weights_only=True)["model"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    k = len(names(species))

    # DeepLabCut 3 modelzoo/model_configs/resnet_50.yaml. GroupNorm backbone,
    # two unpadded stride-2 heads, raw MSE heatmaps (no sigmoid), paired offsets.
    backbone = timm.create_model("resnet50_gn", output_stride=16, pretrained=False, num_classes=0)
    heat = torch.nn.ConvTranspose2d(2048, k, 3, stride=2)
    offset = torch.nn.ConvTranspose2d(2048, 2*k, 3, stride=2)
    for module, prefix in (
        (backbone, "backbone.model."),
        (heat, "heads.bodypart.heatmap_head.deconv_layers.0."),
        (offset, "heads.bodypart.locref_head.deconv_layers.0."),
    ):
        module.load_state_dict({x.removeprefix(prefix): v for x, v in weights.items() if x.startswith(prefix)})
        module.eval().to(device=device, dtype=dtype)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device)
    std = torch.tensor([0.229, 0.224, 0.225], device=device)
    channels = torch.arange(k, device=device)

    side = 320 if species == "AVIAN" else 256

    @torch.inference_mode()
    def predict(bgr, box):
        """Return K x 3 float32 rows in original image coordinates and confidence."""
        x1, y1, x2, y2 = map(float, box)
        if not np.isfinite([x1, y1, x2, y2]).all() or x2 <= x1 or y2 <= y1:
            raise ValueError(f"Invalid animal box {box}")
        span = max(x2-x1, y2-y1) * 1.25
        origin = np.array([(x1+x2-span)/2, (y1+y2-span)/2], dtype=np.float32)
        ratio = span / side
        transform = np.array([[ratio, 0, origin[0]], [0, ratio, origin[1]]], np.float32)
        patch = cv2.warpAffine(bgr, transform, (side, side), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)
        rgb = torch.from_numpy(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)).to(device)
        inp = ((rgb.float()/255 - mean)/std).permute(2, 0, 1).unsqueeze(0).to(dtype)
        feats = backbone.forward_features(inp)
        scores = heat(feats)[0]
        confidence, idx = scores.flatten(1).max(1)
        xy = torch.stack((idx % scores.size(-1), idx // scores.size(-1)), dim=1)
        delta = offset(feats).reshape(k, 2, -1)[channels, :, idx]
        coords = (xy.float() + 0.5)*8 + delta.float()*7.2801
        result = torch.cat((coords, confidence[:, None].clamp(0, 1)), dim=1).cpu().numpy()
        result[:, :2] = result[:, :2]*ratio + origin
        h, w = bgr.shape[:2]
        invalid = ((result[:, :2] < 0) | (result[:, :2] >= (w, h))).any(axis=1)
        result[invalid, 2] = 0
        return result

    return predict
