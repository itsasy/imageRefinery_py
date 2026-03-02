import time
from pathlib import Path
from typing import List

import cv2
from image_analyzer import ImageAnalyzer
from typing import Optional


class DecisionEngine:
    """Selecciona la mejor versión de cada grupo."""

    @staticmethod
    def score_image(file_path: Path) -> float:
        try:
            w, h = ImageAnalyzer.get_resolution(file_path)
            if w == 0 or h == 0:
                return 0.0

            pixels = w * h
            resolution_score = (pixels / (1920 * 1080)) ** 0.8 * 45

            file_size = file_path.stat().st_size
            bits_per_pixel = (file_size * 8) / pixels

            compression_score = min(max(bits_per_pixel / 12.0, 0.0), 2.0) * 35

            exif_score = 15 if ImageAnalyzer.has_exif(file_path) else 0

            name_lower = file_path.name.lower()
            penalty = 0.0
            if any(w in name_lower for w in ["copia", "copy", "duplicado", "dup"]):
                penalty -= 50
            if any(
                w in name_lower for w in ["captura", "screenshot", "recorte", "snip"]
            ):
                penalty -= 60

            # Bonus por antiguedad (si el archivo tiene una fecha de creación/modificación muy antigua, podría ser el original)
            try:
                creation_time = file_path.stat().st_mtime
                age_days = (time.time() - creation_time) / (3600 * 24)
                age_bonus = min(age_days / 365, 2.0) * 15  # hasta +30 por antigüedad
            except Exception:
                age_bonus = 0

            total = (
                resolution_score + compression_score + exif_score + penalty + age_bonus
            )

            # Agrega nítidez
            img_cv = cv2.imread(str(file_path))
            if img_cv is not None:
                sharpness = (
                    cv2.Laplacian(img_cv, cv2.CV_64F).var() / 1000
                )  # Normalizado
                sharpness_score = (
                    min(max(sharpness, 0) * 1.0) * 25
                )  # hasta +25 por nitidez
            else:
                sharpness_score = 0.0

            total += sharpness_score
            return max(total, 0.0)
        except Exception:
            return 0.0

    @staticmethod
    def select_best_version(group: List[Path]) -> Optional[Path]:
        if len(group) <= 1:
            return group[0] if group else None
        scores = {fp: DecisionEngine.score_image(fp) for fp in group}
        max_score = max(scores.values())
        bests = [fp for fp, sc in scores.items() if abs(sc - max_score) < 1e-4]
        return bests[0] if len(bests) == 1 else None
