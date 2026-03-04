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

            # Bonus por antiguedad
            try:
                creation_time = file_path.stat().st_mtime
                age_days = (time.time() - creation_time) / (3600 * 24)
                age_bonus = min(age_days / 365, 2.0) * 15  # hasta +30 por antigüedad
            except Exception:
                age_bonus = 0

            total = (
                resolution_score + compression_score + exif_score + penalty + age_bonus
            )

            # Corrige la nítidez
            img_cv = cv2.imread(str(file_path), cv2.IMREAD_GRAYSCALE)
            sharpness_score = 0.0
            if img_cv is not None:
                sharpness = cv2.Laplacian(img_cv, cv2.CV_64F).var() / 1000
                sharpness_score = min(max(sharpness, 0.0) * 1.0) * 25

            total += sharpness_score
            return max(total, 0.0)
        except Exception:
            return 0.0

    @staticmethod
    def select_best_version(group: List[Path]) -> Path:
        if not group:
            return None

        if len(group) == 1:
            return group[0]

        # Calcular scores con prioridad clara
        scored = []
        for fp in group:
            try:
                w, h = ImageAnalyzer.get_resolution(fp)
                pixels = w * h
                size_score = pixels  # absoluto, no normalizado

                file_size = fp.stat().st_size

                # Nitidez (más peso)
                img_cv = cv2.imread(str(fp), cv2.IMREAD_GRAYSCALE)
                sharpness = (
                    cv2.Laplacian(img_cv, cv2.CV_64F).var() if img_cv is not None else 0
                )

                # Antigüedad (más antiguo = mejor)
                age = time.time() - fp.stat().st_mtime

                # Score combinado (ajusta pesos según tus preferencias)
                total = (
                    (size_score * 0.4)
                    + (sharpness * 0.4)
                    + (file_size * 0.1)
                    + (age * 0.1)
                )

                scored.append((total, fp, sharpness, size_score))
            except:
                scored.append((-float("inf"), fp, 0, 0))

        # Siempre elegir uno: orden descendente por score
        scored.sort(reverse=True, key=lambda x: x[0])

        best = scored[0][1]
        print(f"Seleccionado automáticamente: {best.name} (score: {scored[0][0]:.2f})")
        return best
