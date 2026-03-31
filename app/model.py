import torch
import torch.nn as nn
from torchvision.models import vit_b_16
from huggingface_hub import hf_hub_download

# ===== CONFIG =====
REPO_ID = "vrkforever/vit-colon-cancermodel"
FILENAME = "vit_model_weights.pth"  # change if different
NUM_CLASSES = 2
CLASS_NAMES = ["Class 0", "Class 1"]

def load_model():
    # Download weights from Hugging Face
    weights_path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME
    )

    # Load model
    model = vit_b_16(pretrained=False)
    model.heads.head = nn.Linear(model.heads.head.in_features, NUM_CLASSES)

    state_dict = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state_dict)
    model.eval()

    return model

# Load once
model = load_model()