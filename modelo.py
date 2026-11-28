"""Funciones mínimas para cargar el modelo y predecir (versión ligera para la web)."""
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

DEVICE = torch.device("cpu")


def build_model(arch):
    if arch == "resnet18":
        m = models.resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 1)
    elif arch == "mobilenet_v2":
        m = models.mobilenet_v2(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 1)
    else:
        raise ValueError(f"Arquitectura desconocida: {arch}")
    return m


def load_model(path):
    ckpt = torch.load(path, map_location=DEVICE)
    model = build_model(ckpt["arch"])
    model.load_state_dict(ckpt["state_dict"])  # si los pesos vienen en fp16, se convierten a fp32 al cargar
    return model.to(DEVICE).eval(), ckpt


@torch.no_grad()
def predict_image(img: Image.Image, model, ckpt):
    size = ckpt.get("img_size", 224)
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(ckpt["mean"], ckpt["std"]),
    ])
    prob = torch.sigmoid(model(tf(img.convert("RGB")).unsqueeze(0).to(DEVICE))).item()
    return {"prob_falsificado": prob,
            "falsificado": prob >= ckpt["threshold"],
            "umbral": ckpt["threshold"]}
