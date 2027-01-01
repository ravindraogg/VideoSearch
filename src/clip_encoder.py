import torch
from transformers import CLIPModel, CLIPProcessor


MODEL = "openai/clip-vit-base-patch32"


class Encoder:
    def __init__(self, model=MODEL, revision=None):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        self.model = CLIPModel.from_pretrained(model, revision=revision).eval().to(self.device)
        self.revision = self.model.config._commit_hash or revision
        self.processor = CLIPProcessor.from_pretrained(model, revision=self.revision, use_fast=False)

    @torch.inference_mode()
    def encode(self, *, images=None, text=None):
        if images is not None:
            inputs = self.processor(images=images, return_tensors="pt")
            features = self.model.get_image_features(**inputs.to(self.device))
        else:
            inputs = self.processor(text=text, return_tensors="pt", padding=True, truncation=True)
            features = self.model.get_text_features(**inputs.to(self.device))
        return torch.nn.functional.normalize(features.float(), dim=-1).cpu().numpy()
