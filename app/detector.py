"""Photo in, verdict out. Uses the same processing steps as training."""
import json
from dataclasses import dataclass, field

import numpy as np
import torch
from facenet_pytorch import MTCNN
from PIL import Image, ImageOps

from src.config import ROOT, load_config
from src.data.detect_faces import largest_face
from src.data.standardise import as_saved_crop, colourfulness, letterbox, square_crop_box, standardise
from src.models.predictors import load_predictor

FAKE, REAL, UNSURE, NO_FACE = "Likely FAKE", "Likely REAL", "Not sure", "No face found"


@dataclass
class Result:
    verdict: str
    fake_probability: float | None = None
    confidence: float | None = None          # confidence in the verdict itself
    face: Image.Image | None = None          # the crop the model saw
    warnings: list[str] = field(default_factory=list)


def decide(fake_probability, unsure_between):
    """Turn a probability into a headline and the confidence in that headline."""
    low, high = unsure_between
    if fake_probability >= high:
        return FAKE, fake_probability
    if fake_probability <= low:
        return REAL, 1 - fake_probability
    return UNSURE, max(fake_probability, 1 - fake_probability)


class Detector:
    def __init__(self):
        self.site, self.faces = load_config("website"), load_config("faces")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.finder = MTCNN(keep_all=True, device=self.device, post_process=False, min_face_size=30)
        self.model = load_predictor(self.site["model"], self.device)
        temperatures = json.loads((ROOT / "checkpoints" / "temperatures.json").read_text())
        self.temperature = temperatures[self.site["model"]]

    def fake_probability(self, crops):
        """Calibrated probability of 'fake' for a list of face crops."""
        p = np.clip(self.model(crops), 1e-7, 1 - 1e-7)
        return 1 / (1 + np.exp(-np.log(p / (1 - p)) / self.temperature))

    @torch.inference_mode()
    def find_face(self, image):
        canvas, scale = letterbox(image, self.faces["detector_canvas"])
        boxes, scores = self.finder.detect(canvas)
        face, _, count = largest_face(boxes, scores, self.faces["min_confidence"])
        return (None if face is None else face / scale), count

    def zoom(self, image, face):
        """Cut a large photo down to the face's surroundings, to keep its detail."""
        if max(image.size) <= self.site["max_side"]:
            return image
        width, height = image.size
        x1, y1, x2, y2 = face
        half = self.site["context"] * max(x2 - x1, y2 - y1) / 2
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        area = image.crop((int(max(cx - half, 0)), int(max(cy - half, 0)),
                           int(min(cx + half, width)), int(min(cy + half, height))))
        area.thumbnail((self.site["max_side"],) * 2, Image.BICUBIC)
        return area

    def analyse(self, photo):
        image = ImageOps.exif_transpose(photo).convert("RGB")    # respect phone rotation
        face, count = self.find_face(image)
        if face is None:
            return Result(NO_FACE, warnings=["Try a photo with one clear, front-facing face."])
        original_side = max(face[2] - face[0], face[3] - face[1]) * self.faces["crop_scale"]
        image = standardise(zoomed := self.zoom(image, face), zoomed.size, False, self.faces)
        face, _ = self.find_face(image)
        if face is None:
            return Result(NO_FACE, warnings=["The face was too unclear to analyse."])
        size = (self.faces["output_size"],) * 2
        crop = image.crop(square_crop_box(face, image.size, self.faces["crop_scale"])).resize(size, Image.BICUBIC)
        crop = as_saved_crop(crop, self.faces)
        probability = float(self.fake_probability([crop])[0])
        verdict, confidence = decide(probability, self.site["unsure_between"])
        return Result(verdict, probability, confidence, crop, self.warnings(image, original_side, count))

    def warnings(self, image, side, count):
        notes = []
        if side < self.site["small_face"]:
            notes.append(f"The face is small (about {side:.0f} pixels). In our tests many face swaps "
                         "were missed at this size.")
        if count > 1:
            notes.append(f"{count} faces found. Only the largest one was checked.")
        if colourfulness(image) < self.faces["min_colourfulness"]:
            notes.append("This looks like a black-and-white photo. The model was not trained or tested on those.")
        return notes
