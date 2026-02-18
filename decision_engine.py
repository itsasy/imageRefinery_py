from pathlib import Path
from typing import List
from image_analyzer import ImageAnalyzer
from typing import Optional


class DecisionEngine:
    """Selecciona la mejor versión de cada grupo."""

    @staticmethod
    def score_image(file_path: Path) -> float:
        res = ImageAnalyzer.get_resolution(file_path)
        res_score = min((res[0] * res[1]) / (1920 * 1080), 1.0) * 0.4
        size_score = min(file_path.stat().st_size / (res[0] * res[1] * 3), 1.0) * 0.3
        exif_score = 0.2 if ImageAnalyzer.has_exif(file_path) else 0.0
        quality_score = ImageAnalyzer.estimate_quality(file_path) * 0.1
        return res_score + size_score + exif_score + quality_score

    @staticmethod
    def select_best_version(group: List[Path]) -> Optional[Path]:
        if len(group) <= 1:
            return group[0] if group else None
        scores = {fp: DecisionEngine.score_image(fp) for fp in group}
        max_score = max(scores.values())
        bests = [fp for fp, sc in scores.items() if sc >= max_score - 0.001]
        return bests[0] if len(bests) == 1 else None
