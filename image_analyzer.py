import hashlib
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image
import imagehash
from skimage.metrics import structural_similarity as ssim
from skimage import io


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
        sha256_hash = hashlib.md5()
        with open(file_path, "rb") as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
        return sha256_hash.hexdigest()

    @staticmethod
    def compute_phash(file_path: Path) -> Optional[str]:
        try:
            img = Image.open(file_path)
            return str(imagehash.phash(img))
        except Exception:
            return None

    @staticmethod
    def compute_ssim(img1_path: Path, img2_path: Path) -> float:
        try:
            img1 = io.imread(img1_path)
            img2 = io.imread(img2_path)

            # Manejar canales (convertir a gris si uno es color y otro no)
            if img1.ndim == 3 and img2.ndim == 3:
                multichannel = True
                channel_axis = -1
            else:
                multichannel = False
                channel_axis = None
                # Convertir a escala de grises si es necesario
                if img1.ndim == 3:
                    img1 = img1.mean(axis=2).astype(img1.dtype)
                if img2.ndim == 3:
                    img2 = img2.mean(axis=2).astype(img2.dtype)

            if img1.shape != img2.shape:
                min_h = min(img1.shape[0], img2.shape[0])
                min_w = min(img1.shape[1], img2.shape[1])
                img1 = img1[:min_h, :min_w]
                img2 = img2[:min_h, :min_w]

            score = ssim(
                img1,
                img2,
                multichannel=multichannel,
                channel_axis=channel_axis,
                data_range=img1.max() - img1.min(),  # recomendado para estabilidad
            )
            return float(score)
        except Exception as e:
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
