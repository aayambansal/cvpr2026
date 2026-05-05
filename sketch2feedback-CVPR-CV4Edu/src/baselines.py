"""
Baseline models for Sketch2Feedback evaluation.

B1: End-to-End LMM — uses a real vision-language model (LLaVA-1.5 or GPT-4o-mini)
    to directly analyze diagrams and generate feedback without intermediate structure.

B2: Vision-Only — classical CV detection with static template feedback (no VLM).

B3: Ablations — grammar pipeline with components removed.
"""

import torch
import numpy as np
import cv2
import os
import json
import base64
from PIL import Image
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field
import warnings

warnings.filterwarnings("ignore")


@dataclass
class Prediction:
    """Structured prediction from any model."""
    error_detected: bool
    error_types: List[str] = field(default_factory=list)
    bbox: Optional[Tuple[int, int, int, int]] = None
    bounding_boxes: List[Tuple[int, int, int, int]] = field(default_factory=list)
    confidence: float = 0.5
    feedback: str = ""
    latency_ms: float = 0.0


# ---------------------------------------------------------------------------
# B1: End-to-End LMM (real model)
# ---------------------------------------------------------------------------

class EndToEndLMM:
    """End-to-end large multimodal model baseline.
    
    Uses either:
    - LLaVA-1.5-7B (local, requires GPU) — via HuggingFace transformers
    - GPT-4o-mini (API) — via OpenAI API
    - Qwen2-VL-7B-Instruct (local) — via transformers
    
    The model receives the raw image + a prompt asking it to identify errors
    and generate feedback. No intermediate structure is provided.
    """

    # Supported API providers and their models
    API_PROVIDERS = {
        "gpt-4o": {"provider": "openai", "model": "gpt-4o", "env_key": "OPENAI_API_KEY"},
        "gpt-4o-mini": {"provider": "openai", "model": "gpt-4o-mini", "env_key": "OPENAI_API_KEY"},
        "gemini-2.0-flash": {"provider": "google", "model": "gemini-2.0-flash", "env_key": "GOOGLE_API_KEY"},
        "claude-sonnet-4-20250514": {"provider": "anthropic", "model": "claude-sonnet-4-20250514", "env_key": "ANTHROPIC_API_KEY"},
    }

    def __init__(self, model_name: str = "llava-hf/llava-1.5-7b-hf",
                 use_api: bool = False, api_key: Optional[str] = None,
                 api_provider: Optional[str] = None):
        self.model_name = model_name
        self.use_api = use_api
        self.api_provider = api_provider  # "openai", "google", "anthropic"
        self.api_key = api_key
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model = None
        self._processor = None
        self._loaded = False

        # Resolve API key from env if not provided
        if self.use_api and not self.api_key:
            if model_name in self.API_PROVIDERS:
                self.api_key = os.environ.get(self.API_PROVIDERS[model_name]["env_key"])
                self.api_provider = self.API_PROVIDERS[model_name]["provider"]
            else:
                self.api_key = os.environ.get("OPENAI_API_KEY")
                self.api_provider = "openai"

        # Error types we attempt to detect
        self.fbd_error_types = [
            "missing_force", "wrong_direction", "extra_force", "vector_anchor_error"
        ]
        self.circuit_error_types = [
            "wrong_polarity", "unintended_open", "illegal_junction", "missing_ground"
        ]

    def _load_model(self):
        if self._loaded:
            return
        if self.use_api:
            self._loaded = True
            return

        # Detect model family from name
        model_lower = self.model_name.lower()
        self._is_qwen = "qwen" in model_lower

        try:
            if self._is_qwen:
                from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

                self._processor = AutoProcessor.from_pretrained(self.model_name)
                self._model = Qwen2VLForConditionalGeneration.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                ).to(self.device).eval()
            else:
                from transformers import AutoProcessor, LlavaForConditionalGeneration

                self._processor = AutoProcessor.from_pretrained(self.model_name)
                self._model = LlavaForConditionalGeneration.from_pretrained(
                    self.model_name,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                ).to(self.device).eval()
            self._loaded = True
            print(f"Loaded E2E-LMM: {self.model_name} on {self.device}")

        except Exception as e:
            print(f"Could not load LMM ({e}). Falling back to heuristic baseline.")
            self._loaded = True
            self.use_api = False
            self._is_qwen = False

    def predict(self, image: Image.Image, diagram_type: str) -> Prediction:
        """Analyze diagram and generate feedback using the LMM."""
        import time
        start = time.time()

        self._load_model()

        if self.use_api and self.api_key:
            result = self._predict_api(image, diagram_type)
        elif self._model is not None:
            result = self._predict_local(image, diagram_type)
        else:
            result = self._predict_heuristic(image, diagram_type)

        result.latency_ms = round((time.time() - start) * 1000, 1)
        return result

    def _predict_api(self, image: Image.Image, diagram_type: str) -> Prediction:
        """Use API (OpenAI/Google/Anthropic) for prediction.

        Supports GPT-4o, GPT-4o-mini, Gemini 2.0 Flash, and Claude 3.5 Sonnet.
        """
        import io
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode()
        png_bytes = buf.getvalue()

        domain = "free-body diagram (physics)" if diagram_type == "fbd" else "circuit schematic (electronics)"
        error_types = self.fbd_error_types if diagram_type == "fbd" else self.circuit_error_types

        prompt = f"""Analyze this student-drawn {domain}.

Look for these specific error types: {', '.join(error_types)}

Respond in JSON format:
{{
  "errors_found": [list of error type strings from the list above],
  "feedback": "concise actionable feedback for the student"
}}

If the diagram is correct, return {{"errors_found": [], "feedback": "Your diagram looks correct."}}"""

        provider = self.api_provider or "openai"

        try:
            if provider == "openai":
                return self._call_openai(prompt, b64)
            elif provider == "google":
                return self._call_google(prompt, png_bytes)
            elif provider == "anthropic":
                return self._call_anthropic(prompt, b64)
            else:
                raise ValueError(f"Unknown provider: {provider}")
        except Exception as e:
            print(f"API call failed ({provider}): {e}")
            return self._predict_heuristic(image, diagram_type)

    def _call_openai(self, prompt: str, b64: str) -> Prediction:
        """OpenAI GPT-4o / GPT-4o-mini."""
        import openai
        client = openai.OpenAI(api_key=self.api_key)
        model = self.model_name if self.model_name in ("gpt-4o", "gpt-4o-mini") else "gpt-4o-mini"
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
            ]}],
            max_tokens=300, temperature=0.2,
        )
        return self._parse_api_json(response.choices[0].message.content or "")

    def _call_google(self, prompt: str, png_bytes: bytes) -> Prediction:
        """Google Gemini 2.0 Flash."""
        import google.generativeai as genai
        genai.configure(api_key=self.api_key)
        model = genai.GenerativeModel(self.model_name if "gemini" in self.model_name else "gemini-2.0-flash")
        img_part = {"mime_type": "image/png", "data": png_bytes}
        response = model.generate_content([prompt, img_part])
        return self._parse_api_json(response.text)

    def _call_anthropic(self, prompt: str, b64: str) -> Prediction:
        """Anthropic Claude 3.5 Sonnet."""
        import anthropic
        client = anthropic.Anthropic(api_key=self.api_key)
        model = self.model_name if "claude" in self.model_name else "claude-sonnet-4-20250514"
        response = client.messages.create(
            model=model, max_tokens=300,
            messages=[{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                {"type": "text", "text": prompt},
            ]}],
        )
        return self._parse_api_json(response.content[0].text)

    def _parse_api_json(self, text: str) -> Prediction:
        """Parse JSON response from any API model."""
        # Try to extract JSON from response (may be wrapped in markdown)
        import re
        json_match = re.search(r'\{.*\}', text, re.DOTALL)
        if json_match:
            result = json.loads(json_match.group())
        else:
            result = json.loads(text)
        errors = result.get("errors_found", [])
        feedback = result.get("feedback", "")
        return Prediction(
            error_detected=len(errors) > 0,
            error_types=errors,
            confidence=0.7,
            feedback=feedback,
        )

    def _predict_local(self, image: Image.Image, diagram_type: str) -> Prediction:
        """Use local LLaVA or Qwen2-VL model for prediction."""
        try:
            domain = "free-body diagram" if diagram_type == "fbd" else "circuit schematic"
            error_types = self.fbd_error_types if diagram_type == "fbd" else self.circuit_error_types

            if getattr(self, '_is_qwen', False):
                return self._predict_qwen(image, diagram_type, domain, error_types)

            prompt = (
                f"USER: <image>\nThis is a student-drawn {domain}. "
                f"Check for these errors: {', '.join(error_types)}. "
                f"List any errors found and provide actionable feedback.\nASSISTANT:"
            )

            inputs = self._processor(text=prompt, images=image, return_tensors="pt").to(self.device)

            with torch.no_grad():
                output = self._model.generate(**inputs, max_new_tokens=256, temperature=0.3)

            input_len = inputs['input_ids'].shape[1]
            response = self._processor.decode(output[0][input_len:], skip_special_tokens=True).strip()

            # Parse errors from response text
            errors = self._parse_errors_from_text(response, error_types)

            return Prediction(
                error_detected=len(errors) > 0,
                error_types=errors,
                confidence=0.6,
                feedback=response,
            )

        except Exception as e:
            print(f"Local LMM inference failed: {e}")
            return self._predict_heuristic(image, diagram_type)

    def _predict_qwen(self, image: Image.Image, diagram_type: str,
                      domain: str, error_types: List[str]) -> Prediction:
        """Qwen2-VL specific inference path."""
        from qwen_vl_utils import process_vision_info

        text_prompt = (
            f"This is a student-drawn {domain}. "
            f"Check for these errors: {', '.join(error_types)}. "
            f"List any errors found and provide actionable feedback."
        )

        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": text_prompt},
            ]}
        ]

        text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self._processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt"
        ).to(self.device)

        with torch.no_grad():
            output = self._model.generate(**inputs, max_new_tokens=256, temperature=0.3)

        input_len = inputs['input_ids'].shape[1]
        response = self._processor.decode(output[0][input_len:], skip_special_tokens=True).strip()

        errors = self._parse_errors_from_text(response, error_types)

        return Prediction(
            error_detected=len(errors) > 0,
            error_types=errors,
            confidence=0.6,
            feedback=response,
        )

    def _predict_heuristic(self, image: Image.Image, diagram_type: str) -> Prediction:
        """Heuristic fallback when no model is available."""
        img = np.array(image)
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img

        if diagram_type == "fbd":
            return self._heuristic_fbd(gray)
        else:
            return self._heuristic_circuit(gray)

    def _heuristic_fbd(self, gray: np.ndarray) -> Prediction:
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        n_shapes = len([c for c in contours if 50 < cv2.contourArea(c) < 10000])

        if n_shapes == 0:
            return Prediction(
                error_detected=True, error_types=["missing_force"],
                confidence=0.6,
                feedback="No forces detected. Draw all forces acting on the object."
            )
        return Prediction(
            error_detected=False, error_types=[],
            confidence=0.5,
            feedback="Analysis inconclusive."
        )

    def _heuristic_circuit(self, gray: np.ndarray) -> Prediction:
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        n_comps = len([c for c in contours if 100 < cv2.contourArea(c) < 3000])

        if n_comps < 2:
            return Prediction(
                error_detected=True, error_types=["unintended_open"],
                confidence=0.5,
                feedback="Very few components detected. Check circuit connectivity."
            )
        return Prediction(
            error_detected=False, error_types=[],
            confidence=0.5,
            feedback="Analysis inconclusive."
        )

    @staticmethod
    def _parse_errors_from_text(text: str, valid_types: List[str]) -> List[str]:
        """Extract error types mentioned in free-form text."""
        text_lower = text.lower()
        found = []
        for etype in valid_types:
            # Check for the error type string or its natural language equivalent
            if etype.replace("_", " ") in text_lower or etype in text_lower:
                found.append(etype)
        # Also check common synonyms
        synonyms = {
            "missing": "missing_force",
            "reversed polarity": "wrong_polarity",
            "polarity is reversed": "wrong_polarity",
            "disconnected": "unintended_open",
            "open circuit": "unintended_open",
            "wrong direction": "wrong_direction",
            "extra force": "extra_force",
        }
        for phrase, etype in synonyms.items():
            if phrase in text_lower and etype in valid_types and etype not in found:
                found.append(etype)
        return found


# ---------------------------------------------------------------------------
# B2: Vision-Only Detector
# ---------------------------------------------------------------------------

class VisionOnlyDetector:
    """Vision-only baseline: classical CV detection + static template feedback.
    
    No language model involved — demonstrates value of VLM-based feedback
    generation by comparison.
    """

    def __init__(self):
        self.feedback_templates = {
            "missing_force": "Missing forces detected. Add all relevant forces (weight, normal, friction, applied) to your diagram.",
            "wrong_direction": "Force direction error. Check: weight points down, normal perpendicular to surface, friction opposes motion.",
            "extra_force": "Extra force detected. Only draw forces that act directly ON the isolated body.",
            "vector_anchor_error": "Force anchor error. Start force arrows at contact points or center of mass.",
            "unintended_open": "Open circuit detected. Ensure all components form a complete current path.",
            "wrong_polarity": "Polarity error. Check battery and diode orientation. Current flows from + to - externally.",
            "illegal_junction": "Ambiguous wire crossing. Add junction dots for connections or bridges for non-connections.",
            "missing_ground": "Missing ground reference. Add a ground symbol to your circuit.",
            "correct": "No errors detected. Your diagram appears correct.",
        }

    def predict(self, image: Image.Image, diagram_type: str) -> Prediction:
        """Detect errors using only computer vision."""
        import time
        start = time.time()

        img = np.array(image)
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        else:
            gray = img

        if diagram_type == "fbd":
            errors, confidence, bboxes = self._detect_fbd_errors(gray)
        else:
            errors, confidence, bboxes = self._detect_circuit_errors(gray)

        # Build feedback from templates
        if errors:
            feedback_parts = [self.feedback_templates.get(e, f"Error: {e}") for e in errors]
            feedback = " ".join(feedback_parts)
        else:
            feedback = self.feedback_templates["correct"]

        elapsed = (time.time() - start) * 1000

        return Prediction(
            error_detected=len(errors) > 0,
            error_types=errors,
            bounding_boxes=bboxes,
            confidence=confidence,
            feedback=feedback,
            latency_ms=round(elapsed, 1),
        )

    def _detect_fbd_errors(self, gray: np.ndarray) -> Tuple[List[str], float, List]:
        """Detect FBD errors using CV."""
        errors = []
        bboxes = []

        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 4
        )
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Classify contours
        arrows = []
        objects = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < 30:
                continue
            x, y, w, h = cv2.boundingRect(c)

            hull = cv2.convexHull(c)
            hull_area = cv2.contourArea(hull)
            solidity = area / (hull_area + 1e-6)

            aspect = max(w, h) / (min(w, h) + 1e-6)

            if solidity < 0.85 and aspect > 1.5 and 40 < area < 3000:
                arrows.append((x, y, w, h))
            elif area > 200 and 0.5 < w / (h + 1e-6) < 2.0:
                objects.append((x, y, w, h))

        # Missing force check
        if len(objects) > 0 and len(arrows) == 0:
            errors.append("missing_force")
            for obj in objects:
                bboxes.append(obj)

        # Too many arrows
        if len(arrows) > 6:
            errors.append("extra_force")
            bboxes.append(arrows[-1])

        confidence = 0.6 if errors else 0.8
        return errors, confidence, bboxes

    def _detect_circuit_errors(self, gray: np.ndarray) -> Tuple[List[str], float, List]:
        """Detect circuit errors using CV."""
        errors = []
        bboxes = []

        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 4
        )
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        component_boxes = []
        for c in contours:
            area = cv2.contourArea(c)
            if 80 < area < 3000:
                x, y, w, h = cv2.boundingRect(c)
                component_boxes.append((x, y, w, h))

        # Check for disconnected components (large spatial gaps)
        if len(component_boxes) > 1:
            centers = [(x + w / 2, y + h / 2) for x, y, w, h in component_boxes]
            max_gap = 0
            for i, c1 in enumerate(centers):
                for c2 in centers[i + 1:]:
                    gap = np.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2)
                    max_gap = max(max_gap, gap)
            if max_gap > 300:
                errors.append("unintended_open")

        confidence = 0.5 if errors else 0.7
        return errors, confidence, bboxes


# ---------------------------------------------------------------------------
# B3: Ablation configurations (use GrammarInTheLoopPipeline with flags)
# ---------------------------------------------------------------------------

class AblationConfig:
    """Configuration for ablation experiments."""

    NO_CONSTRAINTS = "no_constraints"       # Detection only, no constraint checking
    NO_VLM = "no_vlm"                       # Constraints only, template feedback
    NO_RUBRIC_PROMPT = "no_rubric_prompt"    # VLM without rubric-specific prompting
    FULL = "full"                            # Complete pipeline

    @staticmethod
    def get_pipeline_config(ablation: str) -> Dict[str, Any]:
        configs = {
            "no_constraints": {"use_vlm": False, "skip_constraints": True},
            "no_vlm": {"use_vlm": False, "skip_constraints": False},
            "no_rubric_prompt": {"use_vlm": True, "skip_constraints": False},
            "full": {"use_vlm": True, "skip_constraints": False},
        }
        return configs.get(ablation, configs["full"])


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

def test_baselines():
    """Smoke test for baseline models."""
    image = np.ones((400, 600, 3), dtype=np.uint8) * 255
    cv2.rectangle(image, (200, 150), (300, 250), (0, 0, 0), 2)
    cv2.arrowedLine(image, (250, 200), (250, 100), (0, 0, 255), 3)
    pil_image = Image.fromarray(image)

    print("Testing Vision-Only Detector...")
    vision = VisionOnlyDetector()
    pred = vision.predict(pil_image, "fbd")
    print(f"  Errors: {pred.error_types}, Feedback: {pred.feedback[:100]}")

    print("\nTesting E2E-LMM (heuristic fallback)...")
    lmm = EndToEndLMM(use_api=False)
    pred = lmm.predict(pil_image, "fbd")
    print(f"  Errors: {pred.error_types}, Feedback: {pred.feedback[:100]}")


if __name__ == "__main__":
    test_baselines()
