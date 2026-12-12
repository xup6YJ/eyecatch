"""把 easy_ViTPose 的 vitpose-h-ap10k.pth (官方 ViTPose++-H 抽出的 AP-10K 專家+head)
轉成 HF transformers VitPoseForPoseEstimation (classic deconv decoder) 格式。"""
import os, torch
from huggingface_hub import hf_hub_download
from transformers import VitPoseConfig, VitPoseForPoseEstimation, VitPoseImageProcessor

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models", "vitpose-h-ap10k-hf")
src = torch.load(hf_hub_download("JunkyByte/easy_ViTPose", "torch/ap10k/vitpose-h-ap10k.pth"),
                 map_location="cpu", weights_only=True)["state_dict"]

cfg = VitPoseConfig.from_pretrained("usyd-community/vitpose-plus-huge")
cfg.backbone_config.num_experts = 1
cfg.use_simple_decoder = False
AP10K = ["L_Eye", "R_Eye", "Nose", "Neck", "Root_of_tail", "L_Shoulder", "L_Elbow", "L_F_Paw",
         "R_Shoulder", "R_Elbow", "R_F_Paw", "L_Hip", "L_Knee", "L_B_Paw", "R_Hip", "R_Knee", "R_B_Paw"]
cfg.id2label = dict(enumerate(AP10K)); cfg.label2id = {v: k for k, v in cfg.id2label.items()}

dst = {}
m = {"backbone.pos_embed": "backbone.embeddings.position_embeddings",
     "backbone.patch_embed.proj.weight": "backbone.embeddings.patch_embeddings.projection.weight",
     "backbone.patch_embed.proj.bias": "backbone.embeddings.patch_embeddings.projection.bias",
     "backbone.last_norm.weight": "backbone.layernorm.weight",
     "backbone.last_norm.bias": "backbone.layernorm.bias",
     "keypoint_head.final_layer.weight": "head.conv.weight",
     "keypoint_head.final_layer.bias": "head.conv.bias"}
head = {"deconv_layers.0.": "deconv1.", "deconv_layers.1.": "batchnorm1.",
        "deconv_layers.3.": "deconv2.", "deconv_layers.4.": "batchnorm2."}
blk = {"norm1.": "layernorm_before.", "norm2.": "layernorm_after.",
       "attn.proj.": "attention.output.dense.", "mlp.fc1.": "mlp.fc1.", "mlp.fc2.": "mlp.fc2."}
for k, v in src.items():
    if k in m:
        dst[m[k]] = v
    elif k.startswith("keypoint_head.deconv_layers."):
        s = k[len("keypoint_head."):]
        for a, b in head.items():
            if s.startswith(a): dst["head." + b + s[len(a):]] = v
    elif k.startswith("backbone.blocks."):
        i, rest = k.split(".")[2], ".".join(k.split(".")[3:])
        pre = f"backbone.encoder.layer.{i}."
        if rest.startswith("attn.qkv."):
            t = rest.split(".")[-1]
            for name, part in zip(("query", "key", "value"), v.chunk(3, 0)):
                dst[pre + f"attention.attention.{name}.{t}"] = part.clone()
        else:
            for a, b in blk.items():
                if rest.startswith(a): dst[pre + b + rest[len(a):]] = v
    else:
        raise KeyError(k)

model = VitPoseForPoseEstimation(cfg).eval()
missing, unexpected = model.load_state_dict(dst, strict=True), None
print("loaded strict OK, params:", sum(p.numel() for p in model.parameters()) / 1e6, "M")
model.save_pretrained(OUT)
VitPoseImageProcessor.from_pretrained("usyd-community/vitpose-plus-huge").save_pretrained(OUT)
print("saved ->", os.path.abspath(OUT))
