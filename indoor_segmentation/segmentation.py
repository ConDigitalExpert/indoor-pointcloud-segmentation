"""2D semantic segmentation: OneFormer (ADE20K) + Grounding DINO/SAM for MEP."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image

from .class_mapping import (
    MEP_PROMPT_TO_LABEL,
    map_ade20k_labels,
)
from .config import PipelineConfig


class OneFormerSegmentor:
    """ADE20K semantic segmentation via OneFormer (HuggingFace)."""

    def __init__(self, cfg: PipelineConfig):
        from transformers import (
            OneFormerForUniversalSegmentation,
            OneFormerProcessor,
        )

        self.processor = OneFormerProcessor.from_pretrained(cfg.seg_model_name)
        self.model = OneFormerForUniversalSegmentation.from_pretrained(
            cfg.seg_model_name
        )
        self.device = cfg.seg_device
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def segment_batch(self, images: List[np.ndarray]) -> List[np.ndarray]:
        """Segment a batch of RGB images.

        Parameters
        ----------
        images : list of [H, W, 3] uint8 arrays

        Returns
        -------
        list of [H, W] uint8 arrays – user label IDs (0-21)
        """
        pil_images = [Image.fromarray(img) for img in images]
        inputs = self.processor(
            pil_images,
            ["semantic"] * len(pil_images),
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.model(**inputs)

        target_sizes = [(img.shape[0], img.shape[1]) for img in images]
        results = self.processor.post_process_semantic_segmentation(
            outputs, target_sizes=target_sizes
        )

        user_labels = []
        for seg_map in results:
            ade_labels = seg_map.cpu().numpy().astype(np.int32)
            user_labels.append(map_ade20k_labels(ade_labels))

        return user_labels


class MEPDetector:
    """Detect MEP elements using Grounding DINO + SAM.

    Grounding DINO detects bounding boxes from text prompts.
    SAM refines boxes into pixel-level masks.
    The detected regions override the base OneFormer labels.
    """

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self._gdino = None
        self._sam_predictor = None
        self._gdino_processor = None

    def _load_models(self):
        if self._gdino is not None:
            return

        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self._gdino_processor = AutoProcessor.from_pretrained(self.cfg.gdino_model)
        self._gdino = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.cfg.gdino_model
        )
        self._gdino.to(self.cfg.seg_device)
        self._gdino.eval()

        # SAM
        from transformers import SamModel, SamProcessor

        self._sam_processor = SamProcessor.from_pretrained(self.cfg.sam_checkpoint)
        self._sam_model = SamModel.from_pretrained(self.cfg.sam_checkpoint)
        self._sam_model.to(self.cfg.seg_device)
        self._sam_model.eval()

    @torch.no_grad()
    def detect(
        self, image: np.ndarray, base_labels: np.ndarray
    ) -> np.ndarray:
        """Detect MEP elements and override labels in-place.

        Parameters
        ----------
        image : [H, W, 3] uint8
        base_labels : [H, W] uint8 – labels from OneFormer

        Returns
        -------
        [H, W] uint8 – updated labels with MEP classes filled in
        """
        self._load_models()
        labels = base_labels.copy()

        pil_image = Image.fromarray(image)

        # Build the text prompt (Grounding DINO format: "prompt1 . prompt2 . ...")
        text_prompt = " . ".join(self.cfg.mep_prompts) + " ."

        inputs = self._gdino_processor(
            images=pil_image, text=text_prompt, return_tensors="pt"
        )
        inputs = {k: v.to(self.cfg.seg_device) for k, v in inputs.items()}

        outputs = self._gdino(**inputs)

        results = self._gdino_processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            box_threshold=self.cfg.mep_box_threshold,
            text_threshold=self.cfg.mep_text_threshold,
            target_sizes=[pil_image.size[::-1]],
        )[0]

        if len(results["boxes"]) == 0:
            return labels

        boxes = results["boxes"].cpu().numpy()  # [K, 4] xyxy
        detected_labels = results["labels"]  # list of str

        # Use SAM to refine each box into a mask
        for box, det_label in zip(boxes, detected_labels):
            user_label_id = self._match_prompt_to_label(det_label)
            if user_label_id is None:
                continue

            mask = self._refine_with_sam(image, box)
            if mask is not None:
                labels[mask] = user_label_id

        return labels

    def _match_prompt_to_label(self, detected_text: str) -> Optional[int]:
        """Map a Grounding DINO detection label to a user label ID."""
        detected_lower = detected_text.lower().strip()
        for prompt, label_id in MEP_PROMPT_TO_LABEL.items():
            if prompt in detected_lower or detected_lower in prompt:
                return label_id
        return None

    @torch.no_grad()
    def _refine_with_sam(
        self, image: np.ndarray, box: np.ndarray
    ) -> Optional[np.ndarray]:
        """Use SAM to get a pixel mask from a bounding box.

        Returns a boolean mask [H, W] or None on failure.
        """
        pil_image = Image.fromarray(image)
        input_boxes = [[box.tolist()]]

        inputs = self._sam_processor(
            pil_image, input_boxes=input_boxes, return_tensors="pt"
        )
        inputs = {k: v.to(self.cfg.seg_device) for k, v in inputs.items()}

        outputs = self._sam_model(**inputs)

        masks = self._sam_processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )

        if len(masks) == 0 or masks[0].shape[0] == 0:
            return None

        # Take the highest-confidence mask
        mask = masks[0][0, 0].numpy()  # [H, W] bool
        return mask
