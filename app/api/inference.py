import json
from pathlib import Path
from PIL import Image

import torch
from app.training.model import WhatdogResNet18
from app.transforms import build_eval_transform
from abc import ABC, abstractmethod
import onnxruntime as ort

class Inference(ABC):
    def __init__(self, class_names_path: Path) -> None:
        self.class_names = json.loads(class_names_path.read_text(encoding="utf-8"))
        self.evaluation_transform = build_eval_transform()

    @abstractmethod
    def _run_logits(self, image_tensor: torch.Tensor) -> torch.Tensor:
        """return raw class scores"""

    def predict(self, image: Image.Image, top_k: int = 3) -> list[dict]:
        image_tensor = self.evaluation_transform(image.convert("RGB")).unsqueeze(0)

        logits = self._run_logits(image_tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

        result_count = min(top_k, len(self.class_names))
        scores, indices = torch.topk(input=probabilities, k=result_count)

        return [
            {
                "label": self.class_names[class_index],
                "confidence": confidence
            }
            for confidence, class_index in zip(scores.tolist(), indices.tolist())
        ]

class PyTorchInference(Inference):
    def __init__(self, checkpoint_path: Path, class_names_path: Path) -> None:
        super().__init__(class_names_path=class_names_path)

        self.model = WhatdogResNet18.load_from_checkpoint(checkpoint_path, weights=None, map_location="cpu")
        self.model.eval()

        # Ensure model uses same number of classes as stored class names
        if self.model.hparams.num_classes != len(self.class_names):
            raise ValueError(
                f"The loaded model's num_classes ({self.model.hparams.num_classes}) does not match the checkpoint at {class_names_path} ({len(self.class_names)})"
            )

    def _run_logits(self, image_tensor: torch.Tensor) -> torch.Tensor:
        logits = self.model(image_tensor)
        return logits

class ONNXInference(Inference):
    def __init__(self, onnx_file_path: Path, class_names_path: Path) -> None:
        super().__init__(class_names_path=class_names_path)

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        self.session = ort.InferenceSession(onnx_file_path, providers=providers)

    def _run_logits(self, image_tensor: torch.Tensor) -> torch.Tensor:
        (logits,) = self.session.run(["predictions"], {"images": image_tensor.numpy()})
        return torch.from_numpy(logits)