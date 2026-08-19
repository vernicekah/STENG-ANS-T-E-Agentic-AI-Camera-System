"""
Unattended Object Detection through Contour Formation using Background Subtraction
Reimplementation of Algorithm 1 from:
Dwivedi, Singh & Kushwaha, Procedia Computer Science 171 (2020) 1979-1988.

Pipeline (matches Fig. 1 / Algorithm 1 in the paper):
  1. Preprocessing: grayscale -> histogram equalization -> Gaussian blur
  2. Background subtraction: |current_frame - background_frame|
  3. Binarization (threshold)
  4. Morphological cleanup: erosion -> dilation (repeated m times)
  5. Canny edge detection
  6. Contour extraction (external contours = "closed contours")
  7. Static-object check: compare centroid of a contour across frames
     i, i-k1, i-k2, i-k3 (paper uses i-50, i-100, i-190)
  8. Size filter: keep contours whose area is within [pl1, pl2]
  9. If confirmed static + right size -> "unattended object", draw box + alert
  10. Human-in-the-loop: mark a box's contents as non-suspicious -> baked into
      the background frame so it stops re-triggering (background update).
"""

from dataclasses import dataclass, field
from typing import Optional
import cv2
import numpy as np

from siglip_verifier import SiglipVerifier


@dataclass
class DetectorConfig:
    # (3) kernel size for morphological ops (c1 x c2 in the paper)
    kernel_size: int = 5
    # (5) number of erosion/dilation iterations, "m" in the paper
    morph_iterations: int = 2
    # Canny thresholds
    canny_low: int = 50
    canny_high: int = 150
    # background-subtraction binarization threshold
    diff_threshold: int = 25
    # (4) frames to wait before detection starts, "c3" in the paper
    warmup_frames: int = 40
    # (7) the three frame offsets used to test staticness (k1,k2,k3 in paper;
    # paper defaults were 50,100,190 for ~30fps video - scaled down here for
    # short demo clips, override for real footage)
    offsets: tuple = (15, 30, 45)
    # (9) allowed contour area range for a candidate to count as an object, pl1/pl2
    min_object_area: int = 300
    max_object_area: int = 10000
    # pixel tolerance for "same centroid" across the offset frames
    centroid_tolerance: float = 6.0
    # how many consecutive confirmations before we call it "unattended"
    # (paper checks against 3 historical frames each cycle; we also require
    # this to hold for consecutive frames to avoid single-frame flicker)
    confirm_frames: int = 5
    # ignore contours whose bounding box touches within this many pixels of
    # the frame border; compression/jitter noise concentrates at the edges
    # of real (non-synthetic) footage and otherwise reads as a permanently
    # "static" object there
    border_margin: int = 10
    # reject contours shaped like a thin sliver/strip (door edges, shadows,
    # reflections) rather than a plausible dropped object; ratio of the
    # bounding box's long side to its short side
    max_aspect_ratio: float = 2.5
    # kernel used only to close small gaps in Canny edges before contour
    # extraction; kept separate (and smaller) from `kernel_size` so it
    # doesn't pad bounding boxes out past the object's real extent
    edge_close_kernel_size: int = 3


@dataclass
class TrackedContour:
    centroid: tuple
    area: float
    bbox: tuple  # x, y, w, h
    static_streak: int = 0
    confirmed: bool = False
    suspicious_state: Optional[str] = None  # None | "suspicious" | "non_suspicious"
    # None until confirmed once; then the CLIP verifier's accept/reject for
    # this object, cached so we don't re-run CLIP every subsequent frame
    siglip_verified: Optional[bool] = None


class UnattendedObjectDetector:
    """Implements Algorithm 1 from the paper, frame by frame."""

    def __init__(self, config: DetectorConfig = None, verifier: Optional[SiglipVerifier] = None):
        self.cfg = config or DetectorConfig()
        # optional second-pass CLIP check on newly-confirmed alerts, to
        # reject ones that don't actually look like a left-behind object
        self.verifier = verifier
        self.bg_gray: Optional[np.ndarray] = None
        self.frame_idx = 0
        self.last_mask: Optional[np.ndarray] = None
        self.last_contours = []
        # history of centroid lists per frame index (for the k1/k2/k3 comparison)
        self.centroid_history: dict[int, list[tuple]] = {}
        # persistent tracked objects, keyed by rounded centroid
        self.tracked: dict[tuple, TrackedContour] = {}
        self.kernel = np.ones((self.cfg.kernel_size, self.cfg.kernel_size), np.uint8)
        self.edge_kernel = np.ones((self.cfg.edge_close_kernel_size, self.cfg.edge_close_kernel_size), np.uint8)

    # ---- pipeline stages -------------------------------------------------

    def set_background(self, frame_bgr: np.ndarray):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        self.bg_gray = gray

    def _preprocess(self, frame_bgr: np.ndarray) -> np.ndarray:
        cf = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)          # rgb2gray
        cfh = cv2.equalizeHist(cf)                                 # equalizeHist
        cfb = cv2.GaussianBlur(cfh, (5, 5), 0)                     # filter
        return cfb

    def _background_subtract(self, cfb: np.ndarray) -> np.ndarray:
        fg = cv2.absdiff(cfb, self.bg_gray)                        # absDiff
        _, bw = cv2.threshold(fg, self.cfg.diff_threshold, 255, cv2.THRESH_BINARY)
        return bw

    def _morphology(self, bw: np.ndarray) -> np.ndarray:
        for _ in range(self.cfg.morph_iterations):
            ew = cv2.erode(bw, self.kernel, iterations=1)
            bw = cv2.dilate(ew, self.kernel, iterations=1)
        return bw

    def _edges_and_contours(self, bw: np.ndarray):
        e = cv2.Canny(bw, self.cfg.canny_low, self.cfg.canny_high)
        e = cv2.dilate(e, self.edge_kernel, iterations=1)  # close small gaps before contour-find
        contours, _ = cv2.findContours(e, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return contours

    @staticmethod
    def _centroid(cnt) -> Optional[tuple]:
        M = cv2.moments(cnt)
        if M["m00"] == 0:
            return None
        return (M["m10"] / M["m00"], M["m01"] / M["m00"])

    def _match_key(self, centroid: tuple) -> tuple:
        # bucket centroids to a coarse grid so near-identical detections
        # across frames map to the same tracked object
        return (round(centroid[0] / 8), round(centroid[1] / 8))

    # ---- main step ---------------------------------------------------------

    def process_frame(self, frame_bgr: np.ndarray):
        """
        Run one frame through Algorithm 1.
        Returns (annotated_frame, list_of_unattended_boxes)
        boxes are dicts: {bbox, area, centroid, key}
        """
        if self.bg_gray is None:
            self.set_background(frame_bgr)

        annotated = frame_bgr.copy()
        cfb = self._preprocess(frame_bgr)
        bw = self._background_subtract(cfb)
        bw = self._morphology(bw)
        contours = self._edges_and_contours(bw)

        # stashed for debug visualization (see debug_view())
        self.last_mask = bw
        self.last_contours = contours

        h_frame, w_frame = cfb.shape[:2]
        m = self.cfg.border_margin
        current_centroids = []
        for cnt in contours:
            c = self._centroid(cnt)
            if c is None:
                continue
            bbox = cv2.boundingRect(cnt)
            x, y, w, h = bbox
            if x <= m or y <= m or x + w >= w_frame - m or y + h >= h_frame - m:
                continue
            if max(w, h) / max(min(w, h), 1) > self.cfg.max_aspect_ratio:
                continue
            current_centroids.append((c, cv2.contourArea(cnt), bbox))

        self.centroid_history[self.frame_idx] = current_centroids
        # drop very old history we no longer need
        oldest_needed = self.frame_idx - max(self.cfg.offsets) - 2
        for k in [k for k in self.centroid_history if k < oldest_needed]:
            del self.centroid_history[k]

        unattended = []

        if self.frame_idx > self.cfg.warmup_frames:
            for centroid, area, bbox in current_centroids:
                if not (self.cfg.min_object_area < area <= self.cfg.max_object_area):
                    continue

                # check the object existed near-same position k1/k2/k3 frames ago
                is_static = True
                for k in self.cfg.offsets:
                    past_idx = self.frame_idx - k
                    past_list = self.centroid_history.get(past_idx, [])
                    if not any(
                        abs(pc[0] - centroid[0]) < self.cfg.centroid_tolerance
                        and abs(pc[1] - centroid[1]) < self.cfg.centroid_tolerance
                        for pc, _, _ in past_list
                    ):
                        is_static = False
                        break

                key = self._match_key(centroid)
                tracked = self.tracked.get(key)
                if tracked is None:
                    tracked = TrackedContour(centroid=centroid, area=area, bbox=bbox)
                    self.tracked[key] = tracked

                if is_static:
                    tracked.static_streak += 1
                else:
                    tracked.static_streak = 0

                tracked.centroid, tracked.area, tracked.bbox = centroid, area, bbox

                if tracked.static_streak >= self.cfg.confirm_frames:
                    if tracked.suspicious_state == "non_suspicious":
                        continue  # user already cleared this -> treat as background

                    if not tracked.confirmed:
                        tracked.confirmed = True
                        if self.verifier is not None:
                            result = self.verifier.classify(frame_bgr, bbox)
                            tracked.siglip_verified = result["accepted"]
                        else:
                            tracked.siglip_verified = True

                    if not tracked.siglip_verified:
                        continue  # CLIP thinks this isn't really a left-behind object

                    x, y, w, h = bbox
                    cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 0, 255), 2)
                    cv2.putText(annotated, "unattended object", (x, max(y - 10, 15)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
                    unattended.append({"bbox": bbox, "area": area, "centroid": centroid, "key": key})

        self.frame_idx += 1
        return annotated, unattended

    # ---- human-in-the-loop (paper's "object recognition" step) -----------

    def mark_non_suspicious(self, key: tuple, frame_bgr: np.ndarray):
        """
        Analyst confirms a detected object is harmless: bake just its bbox
        region into the background so it's no longer flagged, and stop
        tracking it as 'unattended' going forward. Mirrors the Background
        Update step in Fig. 1, but scoped to this object's bbox rather than
        replacing the whole background frame -- a full-frame replace would
        also silently reset staticness tracking for every other contour
        currently mid-confirmation elsewhere in view.
        """
        tracked = self.tracked.get(key)
        if tracked is None:
            return
        tracked.suspicious_state = "non_suspicious"
        if self.bg_gray is None:
            self.set_background(frame_bgr)
            return
        # same preprocessing set_background/_preprocess use, so the patch
        # matches the rest of bg_gray's normalization -- just copied in over
        # this object's bbox instead of the full frame
        gray = self._preprocess(frame_bgr)
        x, y, w, h = tracked.bbox
        self.bg_gray[y:y + h, x:x + w] = gray[y:y + h, x:x + w]

    def mark_suspicious(self, key: tuple):
        tracked = self.tracked.get(key)
        if tracked is not None:
            tracked.suspicious_state = "suspicious"

    # ---- debug visualization -----------------------------------------

    def debug_view(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        Returns a side-by-side (mask | contours) debug image for the most
        recently processed frame. Every raw contour is drawn in green;
        ones that pass the area filter (candidates for staticness checking)
        are outlined in yellow instead. Call after process_frame().
        """
        if self.last_mask is None:
            return frame_bgr.copy()

        mask_bgr = cv2.cvtColor(self.last_mask, cv2.COLOR_GRAY2BGR)

        contour_view = frame_bgr.copy()
        for cnt in self.last_contours:
            area = cv2.contourArea(cnt)
            in_range = self.cfg.min_object_area < area <= self.cfg.max_object_area
            color = (0, 255, 255) if in_range else (0, 200, 0)
            cv2.drawContours(contour_view, [cnt], -1, color, 2)

        return np.hstack([mask_bgr, contour_view])
