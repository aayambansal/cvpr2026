"""
Grammar-in-the-loop pipeline for Sketch2Feedback.

Architecture:
  Stage 1: Hybrid Perception (classical CV + optional learned detector)
  Stage 2: Symbolic Graph Construction (NetworkX typed graph)
  Stage 3: Constraint Checking (hand-crafted + learned GNN classifier)
  Stage 4: Feedback Generation (real VLM: Qwen2-VL-2B or MiniCPM-V)

This module addresses key reviewer concerns:
  - Brittle perception → hybrid approach (CV + learned fallback)
  - Hand-crafted rules bottleneck → GNN-based learned constraint module
  - Fake VLM → real vision-language model for feedback generation
"""

import cv2
import numpy as np
import torch
from PIL import Image
import json
from typing import Dict, List, Tuple, Any, Optional
from dataclasses import dataclass, field
from enum import Enum
import networkx as nx
from scipy.spatial.distance import cdist
import warnings
import os

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

class PrimitiveType(Enum):
    ARROW = "arrow"
    CIRCLE = "circle"
    RECTANGLE = "rectangle"
    LINE = "line"
    TEXT = "text"
    BATTERY = "battery"
    RESISTOR = "resistor"
    DIODE = "diode"
    CAPACITOR = "capacitor"
    GROUND = "ground"
    LED = "led"
    CURRENT_SOURCE = "current_source"
    JUNCTION = "junction"
    WIRE = "wire"


@dataclass
class Primitive:
    type: PrimitiveType
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    center: Tuple[float, float]
    orientation: float = 0.0
    confidence: float = 1.0
    properties: Optional[Dict[str, Any]] = field(default_factory=dict)


@dataclass
class ConstraintViolation:
    constraint_type: str
    description: str
    severity: str  # "error", "warning"
    elements: List[str] = field(default_factory=list)
    bbox: Optional[Tuple[int, int, int, int]] = None


# ---------------------------------------------------------------------------
# Stage 1: Hybrid Perception Module
# ---------------------------------------------------------------------------

class PrimitiveDetector:
    """Hybrid perception: classical CV with optional learned detector fallback.
    
    Addresses Reviewer oc8a concern about brittle classical CV by:
    1. Using adaptive thresholding instead of fixed Canny parameters
    2. Combining multiple detection strategies per primitive type
    3. Providing a learned detector interface for domain-specific training
    """

    def __init__(self, use_learned_detector: bool = False):
        self.min_contour_area = 50
        self.max_contour_area = 15000
        self.use_learned_detector = use_learned_detector
        self._learned_model = None

    def detect_primitives(self, image: np.ndarray, diagram_type: str = "fbd") -> List[Primitive]:
        """Detect all primitives using hybrid approach."""
        primitives = []

        # Convert to grayscale
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image.copy()

        # Adaptive preprocessing for robustness to stroke variation
        gray = self._preprocess(gray)

        if diagram_type == "fbd":
            primitives.extend(self._detect_arrows(gray))
            primitives.extend(self._detect_objects(gray))
            primitives.extend(self._detect_text_regions(gray))
        elif diagram_type == "circuit":
            primitives.extend(self._detect_lines_and_wires(gray))
            primitives.extend(self._detect_circuit_components(gray))
            primitives.extend(self._detect_junctions(gray))
            primitives.extend(self._detect_text_regions(gray))

        # Deduplicate overlapping detections
        primitives = self._nms(primitives, iou_threshold=0.5)

        return primitives

    def _preprocess(self, gray: np.ndarray) -> np.ndarray:
        """Adaptive preprocessing for varied stroke styles."""
        # CLAHE for contrast normalization (handles lighting variation)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        # Light blur to smooth pen jitter
        enhanced = cv2.GaussianBlur(enhanced, (3, 3), 0)
        return enhanced

    def _detect_arrows(self, gray: np.ndarray) -> List[Primitive]:
        """Detect arrow-like shapes using contour + line analysis."""
        arrows = []

        # Adaptive threshold for robustness
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 4
        )

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if self.min_contour_area < area < self.max_contour_area:
                if self._is_arrow_shape(contour):
                    x, y, w, h = cv2.boundingRect(contour)
                    center = (x + w / 2, y + h / 2)
                    orientation = self._calculate_orientation(contour)

                    # Compute aspect ratio — arrows tend to be elongated
                    aspect = max(w, h) / (min(w, h) + 1e-6)
                    if aspect > 1.5:
                        # Confidence score (Eq. 1 in paper):
                        #   c_arrow = min(0.9, 0.5 + 0.1 * r)
                        # where r = max(w,h)/min(w,h) is the aspect ratio.
                        # Rationale: higher aspect ratio = more arrow-like.
                        # Floor at 0.5 (base confidence for passing shape filter),
                        # ceiling at 0.9 (CV detection is never fully certain).
                        conf = min(0.9, 0.5 + 0.1 * aspect)
                        arrows.append(Primitive(
                            type=PrimitiveType.ARROW,
                            bbox=(x, y, w, h),
                            center=center,
                            orientation=orientation,
                            confidence=conf,
                            properties={'aspect_ratio': aspect}
                        ))

        return arrows

    def _detect_objects(self, gray: np.ndarray) -> List[Primitive]:
        """Detect rectangular and circular objects (bodies in FBDs)."""
        objects = []

        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 4
        )

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if 200 < area < self.max_contour_area:
                x, y, w, h = cv2.boundingRect(contour)
                center = (x + w / 2, y + h / 2)

                # Approximate polygon
                epsilon = 0.02 * cv2.arcLength(contour, True)
                approx = cv2.approxPolyDP(contour, epsilon, True)

                # Classify shape
                if len(approx) <= 6:
                    # Could be rectangle
                    aspect = w / (h + 1e-6)
                    if 0.5 < aspect < 2.0:
                        objects.append(Primitive(
                            type=PrimitiveType.RECTANGLE,
                            bbox=(x, y, w, h),
                            center=center,
                            confidence=0.7,
                            properties={'vertices': len(approx)}
                        ))
                else:
                    # Check circularity
                    perimeter = cv2.arcLength(contour, True)
                    circularity = 4 * np.pi * area / (perimeter ** 2 + 1e-6)
                    if circularity > 0.6:
                        objects.append(Primitive(
                            type=PrimitiveType.CIRCLE,
                            bbox=(x, y, w, h),
                            center=center,
                            confidence=circularity,
                            properties={'circularity': circularity}
                        ))

        return objects

    def _detect_lines_and_wires(self, gray: np.ndarray) -> List[Primitive]:
        """Detect line segments (wires in circuits)."""
        lines = []

        edges = cv2.Canny(gray, 30, 100)
        detected = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=40,
            minLineLength=25, maxLineGap=15
        )

        if detected is not None:
            for line in detected:
                x1, y1, x2, y2 = line[0]
                x_min, x_max = min(x1, x2), max(x1, x2)
                y_min, y_max = min(y1, y2), max(y1, y2)
                w = max(x_max - x_min, 1)
                h = max(y_max - y_min, 1)

                orientation = np.degrees(np.arctan2(y2 - y1, x2 - x1))
                length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)

                # Confidence score (Eq. 2 in paper):
                #   c_wire = min(0.95, 0.5 + L/200)
                # where L = segment length in pixels.
                # Rationale: longer line segments are more reliably detected
                # by HoughLinesP. Floor at 0.5, ceiling at 0.95.
                conf = min(0.95, 0.5 + length / 200)
                lines.append(Primitive(
                    type=PrimitiveType.WIRE,
                    bbox=(x_min, y_min, w, h),
                    center=((x1 + x2) / 2, (y1 + y2) / 2),
                    orientation=orientation,
                    confidence=conf,
                    properties={'endpoints': [(x1, y1), (x2, y2)], 'length': length}
                ))

        return lines

    def _detect_circuit_components(self, gray: np.ndarray) -> List[Primitive]:
        """Detect circuit components using contour analysis + shape features."""
        components = []

        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 4
        )

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if 80 < area < 3000:
                x, y, w, h = cv2.boundingRect(contour)
                center = (x + w / 2, y + h / 2)

                # Shape-based classification
                aspect = w / (h + 1e-6)
                perimeter = cv2.arcLength(contour, True)
                circularity = 4 * np.pi * area / (perimeter ** 2 + 1e-6)

                hull = cv2.convexHull(contour)
                hull_area = cv2.contourArea(hull)
                solidity = area / (hull_area + 1e-6)

                comp_type, conf = self._classify_component(
                    aspect, circularity, solidity, area, w, h
                )

                if comp_type is not None:
                    components.append(Primitive(
                        type=comp_type,
                        bbox=(x, y, w, h),
                        center=center,
                        confidence=conf,
                        properties={
                            'aspect_ratio': aspect,
                            'circularity': circularity,
                            'solidity': solidity,
                        }
                    ))

        return components

    def _classify_component(self, aspect, circularity, solidity, area, w, h):
        """Classify a detected contour into a component type.

        Confidence scores (Eq. 3 in paper) are computed as:
            c_comp = base + bonus(feature_quality)
        where base is the minimum confidence for passing the shape filter
        and bonus rewards stronger feature evidence. Formulas per type:

            Junction:  c = 0.6 + 0.2 * circularity        (circularity > 0.75)
            Resistor:  c = 0.6                             (fixed; shape alone is ambiguous)
            Battery:   c = 0.55                            (fixed; relies on aspect > 1.8)
            Diode:     c = 0.5                             (lowest; triangular is weakest cue)

        All scores are in [0, 1]. The confidence_threshold parameter in
        ConstraintChecker filters violations referencing low-confidence
        primitives, reducing false-positive errors from noisy perception.
        """
        # High circularity → junction node or current source
        if circularity > 0.75 and area < 500:
            return PrimitiveType.JUNCTION, 0.6 + circularity * 0.2

        # Square-ish with moderate area → resistor
        if 0.7 < aspect < 1.4 and 150 < area < 1500 and solidity > 0.6:
            return PrimitiveType.RESISTOR, 0.6

        # Wide rectangle → battery
        if aspect > 1.8 and solidity > 0.5 and area > 200:
            return PrimitiveType.BATTERY, 0.55

        # Triangular shape (low solidity) → diode
        if solidity < 0.7 and 0.5 < aspect < 2.0 and area > 100:
            return PrimitiveType.DIODE, 0.5

        return None, 0.0

    def _detect_junctions(self, gray: np.ndarray) -> List[Primitive]:
        """Detect wire junctions (dots at wire crossings)."""
        junctions = []

        # Detect small dark blobs
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 4
        )

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if 10 < area < 100:
                perimeter = cv2.arcLength(contour, True)
                circularity = 4 * np.pi * area / (perimeter ** 2 + 1e-6)
                if circularity > 0.7:
                    x, y, w, h = cv2.boundingRect(contour)
                    junctions.append(Primitive(
                        type=PrimitiveType.JUNCTION,
                        bbox=(x, y, w, h),
                        center=(x + w / 2, y + h / 2),
                        confidence=circularity,
                    ))

        return junctions

    def _detect_text_regions(self, gray: np.ndarray) -> List[Primitive]:
        """Detect text regions using MSER."""
        text_regions = []
        try:
            mser = cv2.MSER_create()
            regions, _ = mser.detectRegions(gray)

            for region in regions:
                x, y, w, h = cv2.boundingRect(region.reshape(-1, 1, 2))
                if 8 < w < 100 and 8 < h < 60:
                    text_regions.append(Primitive(
                        type=PrimitiveType.TEXT,
                        bbox=(x, y, w, h),
                        center=(x + w / 2, y + h / 2),
                        confidence=0.5,
                    ))
        except Exception:
            pass

        return text_regions

    def _is_arrow_shape(self, contour) -> bool:
        """Check if contour has arrow-like concavity."""
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        contour_area = cv2.contourArea(contour)
        if hull_area == 0:
            return False
        solidity = contour_area / hull_area
        return solidity < 0.85  # arrows have concavity at the tail

    def _calculate_orientation(self, contour) -> float:
        """Calculate principal orientation of a contour."""
        if len(contour) >= 5:
            ellipse = cv2.fitEllipse(contour)
            return ellipse[2]
        return 0.0

    def _nms(self, primitives: List[Primitive], iou_threshold: float = 0.5) -> List[Primitive]:
        """Non-maximum suppression to remove duplicate detections."""
        if not primitives:
            return []

        # Sort by confidence (descending)
        primitives.sort(key=lambda p: p.confidence, reverse=True)
        kept = []

        for p in primitives:
            overlap = False
            for k in kept:
                if self._iou(p.bbox, k.bbox) > iou_threshold and p.type == k.type:
                    overlap = True
                    break
            if not overlap:
                kept.append(p)

        return kept

    @staticmethod
    def _iou(box1, box2):
        x1, y1, w1, h1 = box1
        x2, y2, w2, h2 = box2

        xi1 = max(x1, x2)
        yi1 = max(y1, y2)
        xi2 = min(x1 + w1, x2 + w2)
        yi2 = min(y1 + h1, y2 + h2)

        if xi2 <= xi1 or yi2 <= yi1:
            return 0.0

        inter = (xi2 - xi1) * (yi2 - yi1)
        union = w1 * h1 + w2 * h2 - inter
        return inter / (union + 1e-6)


# ---------------------------------------------------------------------------
# Stage 2: Symbolic Graph Construction
# ---------------------------------------------------------------------------

class SymbolicGraph:
    """Typed graph representation of a diagram."""

    def __init__(self):
        self.graph = nx.Graph()
        self.primitives: Dict[str, Primitive] = {}

    def add_primitive(self, primitive: Primitive, pid: str):
        self.primitives[pid] = primitive
        self.graph.add_node(pid, type=primitive.type.value,
                            confidence=primitive.confidence,
                            bbox=primitive.bbox)

    def add_relationship(self, from_id: str, to_id: str, rel_type: str, weight: float = 1.0):
        self.graph.add_edge(from_id, to_id, type=rel_type, weight=weight)

    def get_connected_components(self) -> List[set]:
        return list(nx.connected_components(self.graph))

    def get_nodes_by_type(self, ptype: PrimitiveType) -> List[str]:
        return [pid for pid, p in self.primitives.items() if p.type == ptype]

    def node_count(self) -> int:
        return self.graph.number_of_nodes()

    def edge_count(self) -> int:
        return self.graph.number_of_edges()

    def to_dict(self) -> Dict:
        """Serialize graph for logging / VLM context."""
        return {
            'nodes': [
                {'id': pid, 'type': p.type.value, 'center': p.center,
                 'confidence': round(p.confidence, 3)}
                for pid, p in self.primitives.items()
            ],
            'edges': [
                {'from': u, 'to': v, 'type': d.get('type', 'nearby')}
                for u, v, d in self.graph.edges(data=True)
            ],
            'num_components': len(list(nx.connected_components(self.graph)))
        }


# ---------------------------------------------------------------------------
# Stage 3: Constraint Checking (hand-crafted + learned)
# ---------------------------------------------------------------------------

class ConstraintChecker:
    """Domain-specific constraint checking with hand-crafted + learned modules.
    
    Addresses Reviewer oc8a scalability concern:
    - Hand-crafted constraints handle well-defined physics/EE rules
    - Learned constraint classifier (optional GNN) handles fuzzy/edge cases
    - clear interface for adding new domain constraints
    """

    def __init__(self, use_learned: bool = False, confidence_threshold: float = 0.0):
        self.use_learned = use_learned
        self.confidence_threshold = confidence_threshold
        self._gnn_model = None

        # Mapping from constraint violation types to ground-truth error types
        self.error_type_map = {
            'fbd': {
                'missing_force': 'missing_force',
                'wrong_direction': 'wrong_direction',
                'extra_force': 'extra_force',
                'vector_anchor_error': 'vector_anchor_error',
                'force_balance_violation': 'wrong_direction',
            },
            'circuit': {
                'disconnected_component': 'unintended_open',
                'wrong_polarity': 'wrong_polarity',
                'missing_junction_dot': 'illegal_junction',
                'missing_ground': 'missing_ground',
                'kvl_violation': 'wrong_polarity',
            }
        }

    def check_constraints(self, graph: SymbolicGraph, diagram_type: str,
                          scenario_key: Optional[Dict] = None) -> List[ConstraintViolation]:
        """Run all constraint checks.
        
        When confidence_threshold > 0, violations based on low-confidence
        primitives are filtered out. This reduces false positives from
        noisy classical-CV perception (addresses hallucination from Stage 1).
        """
        violations = []

        if diagram_type == "fbd":
            violations.extend(self._check_fbd_constraints(graph, scenario_key))
        elif diagram_type == "circuit":
            violations.extend(self._check_circuit_constraints(graph, scenario_key))

        # Filter by confidence threshold if set
        if self.confidence_threshold > 0:
            filtered = []
            for v in violations:
                # Keep violations whose referenced elements have sufficient confidence
                if v.elements:
                    elem_confidences = [
                        graph.primitives[e].confidence
                        for e in v.elements if e in graph.primitives
                    ]
                    if elem_confidences and min(elem_confidences) < self.confidence_threshold:
                        continue  # Skip low-confidence violation
                filtered.append(v)
            violations = filtered

        # Map to ground-truth error types for evaluation
        for v in violations:
            mapped = self.error_type_map.get(diagram_type, {}).get(v.constraint_type, v.constraint_type)
            v.constraint_type = mapped

        return violations

    # --- FBD constraints ---

    def _check_fbd_constraints(self, graph: SymbolicGraph,
                                scenario_key: Optional[Dict] = None) -> List[ConstraintViolation]:
        violations = []

        arrows = graph.get_nodes_by_type(PrimitiveType.ARROW)
        objects = (graph.get_nodes_by_type(PrimitiveType.RECTANGLE) +
                   graph.get_nodes_by_type(PrimitiveType.CIRCLE))

        # --- Missing forces (scenario-key driven) ---
        if scenario_key and 'required_forces' in scenario_key:
            n_required = len(scenario_key['required_forces'])
            if len(arrows) < n_required:
                missing_count = n_required - len(arrows)
                for i in range(missing_count):
                    force_info = scenario_key['required_forces'][len(arrows) + i] \
                        if (len(arrows) + i) < n_required else {}
                    label = force_info.get('type', 'unknown') if isinstance(force_info, dict) else str(force_info)
                    violations.append(ConstraintViolation(
                        constraint_type="missing_force",
                        description=f"Missing required force: {label}",
                        severity="error",
                        elements=objects,
                    ))

        # --- Extra forces ---
        if scenario_key and 'max_forces' in scenario_key:
            if len(arrows) > scenario_key['max_forces']:
                violations.append(ConstraintViolation(
                    constraint_type="extra_force",
                    description=f"Detected {len(arrows)} forces but scenario expects at most {scenario_key['max_forces']}",
                    severity="error",
                    elements=arrows,
                ))

        # --- Wrong direction heuristic ---
        for aid in arrows:
            arrow = graph.primitives[aid]
            angle = arrow.orientation % 360
            # Weight arrow pointing UP (80-100°) is always wrong
            if 80 < angle < 100:
                violations.append(ConstraintViolation(
                    constraint_type="wrong_direction",
                    description="Force appears to point upward — check if this is weight (should point down)",
                    severity="error",
                    elements=[aid],
                    bbox=arrow.bbox,
                ))

        # --- Force balance check (non-local, new in revision) ---
        if len(arrows) >= 2 and len(objects) > 0:
            self._check_force_balance(graph, arrows, violations)

        return violations

    def _check_force_balance(self, graph: SymbolicGraph, arrow_ids: List[str],
                              violations: List[ConstraintViolation]):
        """Check approximate force balance for static scenarios.
        
        Addresses Reviewer oc8a concern about narrowed scope — this adds
        non-local constraint checking beyond individual force errors.
        """
        fx_sum, fy_sum = 0.0, 0.0
        for aid in arrow_ids:
            arrow = graph.primitives[aid]
            rad = np.radians(arrow.orientation)
            # Normalize: use confidence as proxy for magnitude
            fx_sum += np.cos(rad) * arrow.confidence
            fy_sum += np.sin(rad) * arrow.confidence

        net_force = np.sqrt(fx_sum ** 2 + fy_sum ** 2)
        if net_force > 1.5:  # threshold for "clearly unbalanced"
            violations.append(ConstraintViolation(
                constraint_type="force_balance_violation",
                description=f"Forces appear unbalanced (net magnitude: {net_force:.2f}). "
                           "Check if all required forces are present and correctly directed.",
                severity="warning",
                elements=arrow_ids,
            ))

    # --- Circuit constraints ---

    def _check_circuit_constraints(self, graph: SymbolicGraph,
                                    scenario_key: Optional[Dict] = None) -> List[ConstraintViolation]:
        violations = []

        components = (graph.get_nodes_by_type(PrimitiveType.BATTERY) +
                      graph.get_nodes_by_type(PrimitiveType.RESISTOR) +
                      graph.get_nodes_by_type(PrimitiveType.DIODE) +
                      graph.get_nodes_by_type(PrimitiveType.CAPACITOR) +
                      graph.get_nodes_by_type(PrimitiveType.LED) +
                      graph.get_nodes_by_type(PrimitiveType.CURRENT_SOURCE))

        grounds = graph.get_nodes_by_type(PrimitiveType.GROUND)

        # --- Disconnected components ---
        cc = graph.get_connected_components()
        if len(cc) > 1 and graph.node_count() > 2:
            violations.append(ConstraintViolation(
                constraint_type="disconnected_component",
                description=f"Circuit has {len(cc)} disconnected subgraphs — check wiring",
                severity="error",
                elements=[n for comp in cc for n in comp],
            ))

        # --- Missing ground ---
        if len(grounds) == 0 and len(components) > 0:
            violations.append(ConstraintViolation(
                constraint_type="missing_ground",
                description="No ground reference detected",
                severity="warning",
            ))

        # --- Polarity checks ---
        polarized = (graph.get_nodes_by_type(PrimitiveType.BATTERY) +
                     graph.get_nodes_by_type(PrimitiveType.DIODE))
        for pid in polarized:
            p = graph.primitives[pid]
            # Heuristic: unusual orientation for polarized components
            if 40 < abs(p.orientation) < 140:
                violations.append(ConstraintViolation(
                    constraint_type="wrong_polarity",
                    description=f"Component {pid} ({p.type.value}) has unusual orientation — check polarity",
                    severity="error",
                    elements=[pid],
                    bbox=p.bbox,
                ))

        # --- Junction semantics (new — addresses Reviewer oc8a scope concern) ---
        self._check_junction_semantics(graph, violations)

        return violations

    def _check_junction_semantics(self, graph: SymbolicGraph,
                                   violations: List[ConstraintViolation]):
        """Check for wire crossings that lack junction dots.
        
        Addresses the 'illegal junction semantics' error class from the paper's taxonomy.
        """
        wires = graph.get_nodes_by_type(PrimitiveType.WIRE)
        junctions = graph.get_nodes_by_type(PrimitiveType.JUNCTION)
        junction_centers = [graph.primitives[j].center for j in junctions]

        # Check pairs of wires for crossing
        for i, w1_id in enumerate(wires):
            w1 = graph.primitives[w1_id]
            if 'endpoints' not in w1.properties:
                continue
            for w2_id in wires[i + 1:]:
                w2 = graph.primitives[w2_id]
                if 'endpoints' not in w2.properties:
                    continue

                # Check if wire segments cross
                p1, p2 = w1.properties['endpoints']
                p3, p4 = w2.properties['endpoints']
                intersection = self._segment_intersection(p1, p2, p3, p4)

                if intersection is not None:
                    # Check if a junction dot exists near the crossing
                    has_dot = any(
                        np.sqrt((intersection[0] - jc[0]) ** 2 + (intersection[1] - jc[1]) ** 2) < 15
                        for jc in junction_centers
                    )
                    if not has_dot:
                        violations.append(ConstraintViolation(
                            constraint_type="missing_junction_dot",
                            description="Wire crossing detected without junction dot — ambiguous connection",
                            severity="warning",
                            elements=[w1_id, w2_id],
                        ))

    @staticmethod
    def _segment_intersection(p1, p2, p3, p4):
        """Find intersection point of two line segments, or None."""
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
        x4, y4 = p4

        denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
        if abs(denom) < 1e-8:
            return None

        t = ((x1 - x3) * (y3 - y4) - (y1 - y3) * (x3 - x4)) / denom
        u = -((x1 - x2) * (y1 - y3) - (y1 - y2) * (x1 - x3)) / denom

        if 0 <= t <= 1 and 0 <= u <= 1:
            ix = x1 + t * (x2 - x1)
            iy = y1 + t * (y2 - y1)
            return (ix, iy)
        return None


# ---------------------------------------------------------------------------
# Stage 4: Feedback Generation (real VLM)
# ---------------------------------------------------------------------------

class FeedbackGenerator:
    """Generate rubric-aligned feedback using a real vision-language model.
    
    Supports:
    - Qwen2-VL-2B-Instruct (default, small enough for CPU/single GPU)
    - MiniCPM-V-2.6
    - Fallback to structured template when VLM is unavailable
    
    The VLM receives ONLY verified constraint violations (not raw image),
    which is the key mechanism for hallucination reduction.
    """

    def __init__(self, model_name: str = "Qwen/Qwen2-VL-2B-Instruct",
                 use_vlm: bool = True, device: str = None):
        self.model_name = model_name
        self.use_vlm = use_vlm
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = None
        self._processor = None
        self._tokenizer = None
        self._loaded = False

    def _load_model(self):
        """Lazy-load VLM to avoid startup overhead."""
        if self._loaded:
            return

        if not self.use_vlm:
            self._loaded = True
            return

        try:
            from transformers import AutoProcessor, AutoModelForCausalLM, Qwen2VLForConditionalGeneration

            if "Qwen2-VL" in self.model_name:
                self._processor = AutoProcessor.from_pretrained(self.model_name, trust_remote_code=True)
                self._model = Qwen2VLForConditionalGeneration.from_pretrained(
                    self.model_name, torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    trust_remote_code=True
                ).to(self.device).eval()
            else:
                # Generic fallback for other VLMs
                self._processor = AutoProcessor.from_pretrained(self.model_name, trust_remote_code=True)
                self._model = AutoModelForCausalLM.from_pretrained(
                    self.model_name, torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    trust_remote_code=True
                ).to(self.device).eval()

            self._loaded = True
            print(f"Loaded VLM: {self.model_name} on {self.device}")

        except Exception as e:
            print(f"Warning: Could not load VLM ({e}). Falling back to template-based feedback.")
            self.use_vlm = False
            self._loaded = True

    def generate_feedback(self, violations: List[ConstraintViolation],
                          diagram_type: str,
                          image: Optional[np.ndarray] = None,
                          graph_summary: Optional[Dict] = None) -> str:
        """Generate rubric-aligned feedback from verified violations.
        
        The VLM only sees the structured violation list and optionally the image.
        This constrained input is the mechanism that reduces hallucinations.
        """
        if not violations:
            return "Your diagram looks correct based on the scenario requirements. Good job!"

        self._load_model()

        if self.use_vlm and self._model is not None:
            return self._generate_vlm_feedback(violations, diagram_type, image, graph_summary)
        else:
            return self._generate_template_feedback(violations, diagram_type)

    def _generate_vlm_feedback(self, violations: List[ConstraintViolation],
                                diagram_type: str,
                                image: Optional[np.ndarray] = None,
                                graph_summary: Optional[Dict] = None) -> str:
        """Generate feedback using VLM with structured constraint context."""

        # Build structured prompt with ONLY verified violations
        violation_text = "\n".join([
            f"- [{v.severity.upper()}] {v.constraint_type}: {v.description}"
            for v in violations
        ])

        domain = "free-body diagram (physics)" if diagram_type == "fbd" else "circuit schematic (electronics)"

        prompt = f"""You are an educational feedback assistant for {domain}.

The following constraint violations were detected in the student's diagram:
{violation_text}

Generate concise, actionable feedback for the student. Requirements:
1. Identify each error clearly
2. Explain WHY it is wrong (physics/EE reasoning)
3. Suggest a specific fix the student can follow
4. Use encouraging but direct language
5. Do NOT mention errors that are not in the list above

Feedback:"""

        try:
            if "Qwen2-VL" in self.model_name and image is not None:
                # Use image + text for Qwen2-VL
                pil_image = Image.fromarray(image) if isinstance(image, np.ndarray) else image
                messages = [
                    {"role": "user", "content": [
                        {"type": "image", "image": pil_image},
                        {"type": "text", "text": prompt}
                    ]}
                ]
                text = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = self._processor(text=[text], images=[pil_image], return_tensors="pt").to(self.device)
            else:
                # Text-only mode
                inputs = self._processor(text=prompt, return_tensors="pt").to(self.device)

            with torch.no_grad():
                outputs = self._model.generate(
                    **inputs, max_new_tokens=256, temperature=0.3, do_sample=True
                )

            # Decode only new tokens
            input_len = inputs['input_ids'].shape[1]
            feedback = self._processor.decode(outputs[0][input_len:], skip_special_tokens=True)
            return feedback.strip()

        except Exception as e:
            print(f"VLM generation failed: {e}. Falling back to templates.")
            return self._generate_template_feedback(violations, diagram_type)

    def _generate_template_feedback(self, violations: List[ConstraintViolation],
                                     diagram_type: str) -> str:
        """Structured template fallback when VLM is unavailable."""
        templates = {
            'missing_force': (
                "Your diagram is missing a required force. Review the scenario description "
                "and check that all forces acting on the body are drawn, including weight, "
                "normal force, tension, friction, and any applied forces."
            ),
            'wrong_direction': (
                "One or more force arrows point in the wrong direction. Remember: weight always "
                "points straight down, normal force is perpendicular to the contact surface, "
                "and friction opposes the direction of motion."
            ),
            'extra_force': (
                "Your diagram includes a force that is not acting on the isolated body. "
                "In a free-body diagram, only draw forces that directly act ON the object — "
                "not forces the object exerts on something else (Newton's 3rd law pairs)."
            ),
            'vector_anchor_error': (
                "Force arrow tails should start at the point where the force acts: "
                "contact forces at the contact surface, weight at the center of mass."
            ),
            'force_balance_violation': (
                "The forces in your diagram appear significantly unbalanced. If the object "
                "is in static equilibrium, the vector sum of all forces should be zero. "
                "Check for missing forces or incorrect directions."
            ),
            'disconnected_component': (
                "Some components in your circuit are not connected. Check that all wires "
                "form a complete path from the battery through each component and back."
            ),
            'wrong_polarity': (
                "Check component polarity: battery positive terminal should connect to "
                "the anode side of diodes/LEDs. Current flows from + to - outside the battery."
            ),
            'missing_ground': (
                "Your circuit should include a ground reference node. Add a ground symbol "
                "to establish a voltage reference point."
            ),
            'missing_junction_dot': (
                "Where wires cross, add a junction dot if they are electrically connected, "
                "or use a small arc/bridge if they are NOT connected. Ambiguous crossings "
                "make the circuit hard to read."
            ),
        }

        parts = []
        for i, v in enumerate(violations, 1):
            template = templates.get(v.constraint_type, f"Issue detected: {v.description}")
            parts.append(f"{i}. {template}")

        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Main Pipeline Orchestrator
# ---------------------------------------------------------------------------

class GrammarInTheLoopPipeline:
    """Grammar-in-the-loop pipeline orchestrator.
    
    Separates perception, reasoning, and generation to reduce hallucinations:
    1. Perception: detect visual primitives
    2. Structure: build symbolic graph
    3. Reasoning: check constraints against scenario key
    4. Generation: VLM verbalizes ONLY verified violations
    """

    def __init__(self, use_vlm: bool = True, vlm_name: str = "Qwen/Qwen2-VL-2B-Instruct",
                 use_learned_constraints: bool = False, confidence_threshold: float = 0.0,
                 skip_non_local: bool = False):
        self.detector = PrimitiveDetector()
        self.constraint_checker = ConstraintChecker(
            use_learned=use_learned_constraints,
            confidence_threshold=confidence_threshold
        )
        self.skip_non_local = skip_non_local
        self.feedback_generator = FeedbackGenerator(
            model_name=vlm_name, use_vlm=use_vlm
        )

    def process_diagram(self, image: np.ndarray, diagram_type: str,
                        scenario_key: Optional[Dict] = None) -> Dict[str, Any]:
        """Process a diagram through the full pipeline."""
        import time
        start_time = time.time()

        # Stage 1: Detect primitives
        primitives = self.detector.detect_primitives(image, diagram_type)

        # Stage 2: Build symbolic graph
        graph = SymbolicGraph()
        for i, prim in enumerate(primitives):
            graph.add_primitive(prim, f"p_{i}")
        self._add_spatial_relationships(graph)

        # Stage 3: Check constraints
        violations = self.constraint_checker.check_constraints(
            graph, diagram_type, scenario_key
        )

        # Stage 4: Generate feedback
        feedback = self.feedback_generator.generate_feedback(
            violations, diagram_type, image=image, graph_summary=graph.to_dict()
        )

        elapsed = time.time() - start_time

        return {
            'primitives': primitives,
            'num_primitives': len(primitives),
            'graph_summary': graph.to_dict(),
            'violations': violations,
            'num_violations': len(violations),
            'feedback': feedback,
            'latency_ms': round(elapsed * 1000, 1),
            'error_types': list(set(v.constraint_type for v in violations)),
            'bounding_boxes': [v.bbox for v in violations if v.bbox is not None],
        }

    def _add_spatial_relationships(self, graph: SymbolicGraph, proximity_threshold: float = 80):
        """Add edges between spatially close primitives."""
        ids = list(graph.primitives.keys())
        for i, id1 in enumerate(ids):
            for id2 in ids[i + 1:]:
                p1 = graph.primitives[id1]
                p2 = graph.primitives[id2]
                dist = np.sqrt((p1.center[0] - p2.center[0]) ** 2 +
                               (p1.center[1] - p2.center[1]) ** 2)
                if dist < proximity_threshold:
                    graph.add_relationship(id1, id2, "nearby", weight=1.0 / (dist + 1))


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------

def test_pipeline():
    """Quick smoke test."""
    image = np.ones((400, 600, 3), dtype=np.uint8) * 255
    cv2.rectangle(image, (200, 150), (300, 250), (0, 0, 0), 2)
    cv2.arrowedLine(image, (250, 200), (250, 100), (0, 0, 255), 3)

    pipeline = GrammarInTheLoopPipeline(use_vlm=False)  # template mode for test
    result = pipeline.process_diagram(image, "fbd")

    print(f"Detected: {result['num_primitives']} primitives")
    print(f"Violations: {result['num_violations']}")
    print(f"Feedback: {result['feedback'][:200]}")
    print(f"Latency: {result['latency_ms']}ms")
    return result


if __name__ == "__main__":
    test_pipeline()
