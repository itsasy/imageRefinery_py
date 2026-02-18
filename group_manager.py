from pathlib import Path
from typing import Dict, List

import imagehash
from image_analyzer import ImageAnalyzer


class GroupManager:
    """Agrupación por similitud perceptual"""

    def __init__(self, phash_threshold: int = 14, ssim_threshold: float = 0.88):
        self.phash_threshold = phash_threshold
        self.ssim_threshold = ssim_threshold
        self.groups: Dict[str, List[Path]] = {}

    def add_image(self, file_path: Path, phash: str) -> None:
        if phash is None:
            return
        found = False
        for rep_phash, group in list(self.groups.items()):
            dist = self.phash_distance(phash, rep_phash)
            print(
                f"Distancia entre {file_path.name} y grupo {rep_phash[:8]}... → {dist}"
            )
            if dist <= self.phash_threshold:
                ssim_score = ImageAnalyzer.compute_ssim(group[0], file_path)
                print(f"   → SSIM vs primera del grupo: {ssim_score:.3f}")
                if (
                    ImageAnalyzer.compute_ssim(group[0], file_path)
                    >= self.ssim_threshold
                ):
                    group.append(file_path)
                    found = True
                    print(f"   → ¡Agrupada! (dist={dist}, ssim={ssim_score:.3f})")
                    break
        if not found:
            self.groups[phash] = [file_path]
            print(f"Nuevo grupo creado para {file_path.name}")

    @staticmethod
    def phash_distance(hash1: str, hash2: str) -> int:
        hash1 = imagehash.hex_to_hash(hash1)
        hash2 = imagehash.hex_to_hash(hash2)
        return hash1 - hash2
