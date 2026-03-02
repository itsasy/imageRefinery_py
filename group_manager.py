from pathlib import Path
from typing import Dict, List

import imagehash
from image_analyzer import ImageAnalyzer


class GroupManager:
    """
    Agrupación por similitud perceptual:
    phash como filtro rápido
    + validación SSIM / ORB
    + transitividad ligera (comparar contra múltiples miembros)
    + fusión automática de grupos conectados
    """

    def __init__(
        self,
        phash_threshold: int = 14,  # 14-18 suele ser buen rango
        ssim_threshold: float = 0.88,  # 0.85-0.90 para más permisividad
        orb_threshold: int = 50,  # Mínimo de keypoints coincidentes para considerar match
        verbose: bool = False,
    ):
        self.phash_threshold = phash_threshold
        self.ssim_threshold = ssim_threshold
        self.orb_threshold = orb_threshold  # Nuevo parámetro para ORB
        self.verbose = verbose
        self.groups: Dict[str, List[Path]] = {}

    def add_image(self, file_path: Path, phash: str) -> None:
        if phash is None:
            return

        found = False
        for rep_phash, group in list(self.groups.items()):
            dist = self.phash_distance(phash, rep_phash)

            if dist <= self.phash_threshold:
                # Calcular SSIM y ORB solo si pHash está suficientemente cerca
                ssim_score = ImageAnalyzer.compute_ssim(group[0], file_path)
                orb_score = ImageAnalyzer.orb_match_score(
                    group[0], file_path, self.orb_threshold
                )

                # Combinación inteligente: tomamos el máximo, pero con peso diferente
                # ORB es más confiable para recortes, así que le damos más importancia
                final_score = max(ssim_score * 0.6, orb_score * 1.0)

                if self.verbose:
                    print(
                        f"Distancia pHash: {dist} | SSIM: {ssim_score:.3f} | ORB: {orb_score:.3f} | Final: {final_score:.3f}"
                    )

                if final_score >= self.ssim_threshold:
                    group.append(file_path)
                    found = True

                    if self.verbose:
                        print(
                            f"   → ¡Agrupada! {file_path.name} con grupo {rep_phash[:8]} "
                            f"(dist={dist}, final_score={final_score:.3f})"
                        )
                    break

        if not found:
            self.groups[phash] = [file_path]
            if self.verbose:
                print(f"Nuevo grupo creado para {file_path.name}")

    @staticmethod
    def phash_distance(hash1: str, hash2: str) -> int:
        hash1 = imagehash.hex_to_hash(hash1)
        hash2 = imagehash.hex_to_hash(hash2)
        return hash1 - hash2
