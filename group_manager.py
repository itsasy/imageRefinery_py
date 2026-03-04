from pathlib import Path
from typing import List, Dict, Optional

import imagehash
from collections import defaultdict
from tqdm import tqdm

from image_analyzer import ImageAnalyzer


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x: int) -> int:
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, x: int, y: int) -> bool:
        root_x = self.find(x)
        root_y = self.find(y)
        if root_x == root_y:
            return False
        if self.rank[root_x] < self.rank[root_y]:
            self.parent[root_x] = root_y
        elif self.rank[root_x] > self.rank[root_y]:
            self.parent[root_y] = root_x
        else:
            self.parent[root_y] = root_x
            self.rank[root_x] += 1
        return True


class GroupManager:
    """
    Agrupación perceptual optimizada:
    - Bucketización por prefijo pHash (reduce comparaciones drásticamente)
    - Union-Find para transitividad garantizada
    - Validación ORB > SSIM
    - Soporte para phash_dict precalculado (desde caché)
    """

    def __init__(
        self,
        phash_threshold: int = 18,
        similarity_threshold: float = 0.80,
        orb_threshold: float = 0.60,
        orb_min_matches: int = 30,
        verbose: bool = False,
    ):
        self.phash_threshold = phash_threshold
        self.similarity_threshold = similarity_threshold
        self.orb_min_matches = orb_min_matches
        self.orb_threshold = orb_threshold
        self.verbose = verbose

    def group_images(
        self,
        files: List[Path],
        phash_dict: Optional[Dict[str, imagehash.ImageHash]] = None,
    ) -> List[List[Path]]:
        n = len(files)
        if n == 0:
            return []

        # 1. Obtener pHash (prioridad: phash_dict > calcular)
        phashes = [None] * n
        for i, file in tqdm(
            enumerate(files), total=n, desc="Obteniendo pHash", unit="img"
        ):
            file_str = str(file)
            if phash_dict and file_str in phash_dict:
                phashes[i] = phash_dict[file_str]  # ← Objeto ImageHash
            else:
                try:
                    img = ImageAnalyzer.load_image(file)
                    if img:
                        phashes[i] = imagehash.phash(img)  # ← Objeto ImageHash
                except Exception as e:
                    if self.verbose:
                        print(f"Error pHash {file.name}: {e}")
                    phashes[i] = None

        uf = UnionFind(n)

        # 2. Bucketización por prefijo string
        buckets = defaultdict(list)
        for idx, h in enumerate(phashes):
            if h is None:
                continue
            prefix = str(h)[:8]
            buckets[prefix].append(idx)

        print(f"Bucketización completada: {len(buckets)} buckets")

        # 3. Comparar dentro de buckets
        total_comparisons = 0
        unions_count = 0

        for prefix, indices in tqdm(buckets.items(), desc="Procesando buckets"):
            bucket_size = len(indices)
            if bucket_size <= 1:
                continue

            for i_pos in range(bucket_size):
                i = indices[i_pos]
                for j_pos in range(i_pos + 1, bucket_size):
                    j = indices[j_pos]
                    total_comparisons += 1

                    if phashes[i] is None or phashes[j] is None:
                        continue

                    dist = phashes[i] - phashes[j]
                    if dist > self.phash_threshold:
                        continue

                    ssim_score = ImageAnalyzer.compute_ssim(files[i], files[j])
                    orb_score = ImageAnalyzer.orb_match_score(
                        files[i], files[j], min_matches=self.orb_min_matches
                    )

                    if self.verbose:
                        print(
                            f"  {files[i].name} vs {files[j].name} | SSIM={ssim_score:.3f} ORB={orb_score:.3f}"
                        )

                    if (
                        orb_score >= self.orb_threshold
                        or ssim_score >= self.similarity_threshold
                    ):
                        if uf.union(i, j):
                            unions_count += 1

        print(f"Total comparaciones reales: {total_comparisons:,}")
        print(f"Uniones realizadas: {unions_count:,}")

        # 4. Construir grupos
        clusters = defaultdict(list)
        for i in range(n):
            if phashes[i] is not None:
                root = uf.find(i)
                clusters[root].append(files[i])

        real_groups = [g for g in clusters.values() if len(g) > 1]

        print(f"Grupos finales encontrados (>1 imagen): {len(real_groups)}")

        return real_groups

    @staticmethod
    def phash_distance(hash1: str, hash2: str) -> int:
        h1 = imagehash.hex_to_hash(hash1)
        h2 = imagehash.hex_to_hash(hash2)
        return h1 - h2
