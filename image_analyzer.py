import hashlib
import cv2

from pathlib import Path
from typing import Optional, Tuple
from unicodedata import name
from skimage.transform import resize
from PIL import Image
import imagehash
from skimage.metrics import structural_similarity as ssim
from skimage import io

import numpy as np


class ImageAnalyzer:
    """Módulo de análisis de imágenes"""

    @staticmethod
    def compute_sha256(file_path: Path) -> str:
        sha256_hash = hashlib.sha256()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    @staticmethod
    def compute_md5(file_path: Path) -> str:
        md5_hash = hashlib.md5()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                md5_hash.update(byte_block)
        return md5_hash.hexdigest()

    @staticmethod
    def compute_phash(file_path: Path) -> Optional[imagehash.ImageHash]:
        try:
            img = Image.open(file_path)
            return imagehash.phash(img)
        except Exception:
            return None

    @staticmethod
    def compute_ssim(img1_path: Path, img2_path: Path) -> float:
        try:
            img1 = io.imread(img1_path)
            img2 = io.imread(img2_path)

            # Manejar canales (convertir a gris si uno es color y otro no)
            if img1.ndim == 3:
                img1 = np.mean(img1, axis=2).astype(np.float32)
            else:
                img1 = img1.astype(np.float32)
            if img2.ndim == 3:
                img2 = np.mean(img2, axis=2).astype(np.float32)
            else:
                img2 = img2.astype(np.float32)

            # redimensionar a un tamaño común para comparación
            target_size = (448, 448)
            img1_r = resize(img1, target_size, anti_aliasing=True, mode="reflect")
            img2_r = resize(img2, target_size, anti_aliasing=True, mode="reflect")

            data_range = max(img1_r.max() - img1_r.min(), 1e-6)

            score = ssim(
                img1_r,
                img2_r,
                data_range=data_range,
                gaussian_weights=True,
                sigma=1.5,
                use_sample_covariance=False,
            )
            return float(score)
        except Exception:
            return 0.0

    @staticmethod
    def get_resolution(file_path: Path) -> Tuple[int, int]:
        with Image.open(file_path) as img:
            return img.size

    @staticmethod
    def has_exif(file_path: Path) -> bool:
        try:
            with Image.open(file_path) as img:
                return bool(img.getexif())
        except Exception:
            return False

    @staticmethod
    def estimate_quality(file_path: Path) -> float:
        size = file_path.stat().st_size
        width, height = ImageAnalyzer.get_resolution(file_path)
        res_factor = (width * height) / (1920 * 1080)
        return min(size / (width * height * 3), 1.0) * res_factor

    @staticmethod
    def is_likely_image(file_path: Path) -> bool:
        """Detecta si un archivo es probablemente una imagen, incluso sin extensión."""
        ext = file_path.suffix.lower()

        # Extensiones conocidas
        if ext in {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".heic", ".tiff"}:
            return True

        # Si tiene extensión pero no es de imagen, descartamos
        if ext:
            return False

        # Sin extensión → chequeo inteligente por nombre
        name_lower = file_path.name.lower()
        image_keywords = [
            "fb_img",
            "img_",
            "whatsapp",
            "screenshot",
            "captura",
            "screen",
            "shot",
            "photo",
            "foto",
            "pic",
            "dcim",
            "camera",
            "pano",
            "burst",
            "image",
            "picture",
            "img",
            "snap",
            "selfie",
        ]

        return any(keyword in name_lower for keyword in image_keywords)

    @staticmethod
    def orb_match_score(
        img1_path: Path, img2_path: Path, min_matches: int = 50
    ) -> float:
        """
        Calcula similitud usando ORB feature matching.
        Retorna score 0-1 basado en número de good matches normalizado.
        """

        try:
            img1 = cv2.imread(str(img1_path), cv2.IMREAD_GRAYSCALE)
            img2 = cv2.imread(str(img2_path), cv2.IMREAD_GRAYSCALE)

            if img1 is None or img2 is None:
                return 0.0

            orb = cv2.ORB_create(nfeatures=5000)  # Más keypoints = más robusto
            kp1, des1 = orb.detectAndCompute(img1, None)
            kp2, des2 = orb.detectAndCompute(img2, None)

            if des1 is None or des2 is None or len(des1) == 0 or len(des2) == 0:
                return 0.0

            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(des1, des2)

            # Good matches: distancia baja
            good_matches = [m for m in matches if m.distance < 75]

            # Score normalizado por el menor número de keypoints
            min_kp = min(len(kp1), len(kp2))
            if min_kp == 0:
                return 0.0

            score = len(good_matches) / min_kp

            # Solo considerar match si hay suficientes good matches
            if len(good_matches) < min_matches:
                return 0.0

            return min(score, 1.0)
        except Exception as e:
            print(f"Error ORB: {e}")
            return 0.0

    @staticmethod
    def load_image(file_path: Path):
        return Image.open(file_path).convert("RGB")
