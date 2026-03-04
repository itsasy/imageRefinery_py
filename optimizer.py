from concurrent.futures import ThreadPoolExecutor, as_completed
import pickle
from pathlib import Path
import shutil
from typing import Dict, List
import imagehash
from tqdm import tqdm
import json
import base64
from datetime import datetime

from send2trash import send2trash
from decision_engine import DecisionEngine
from group_manager import GroupManager
from image_analyzer import ImageAnalyzer


class Optimizer:
    def __init__(self, folder: Path, dry_run: bool = True, trash_mode: str = "trash"):
        self.folder = folder
        self.dry_run = dry_run

        trash_mode = trash_mode.lower()
        self.use_folder = trash_mode in ["1", "on", "folder"]

        if self.use_folder:
            self.trash_folder = folder / "duplicados"
            self.trash_folder.mkdir(exist_ok=True)
            print(f"Modo: Mover duplicados a -> {self.trash_folder}")
        else:
            self.trash_folder = None
            print("Modo: Enviar duplicados a la papelera del sistema")

        self.report = {"groups": [], "actions": [], "summary": {}}

    # =========================================================
    # ===================== FILE ITERATOR =====================
    # =========================================================

    def _iter_image_files(self):
        """
        Itera archivos de imagen excluyendo:
        - Carpeta duplicados
        - Archivos de caché
        - Reportes generados
        """
        for file in self.folder.rglob("*"):

            if not file.is_file():
                continue

            # 🔥 EXCLUSIÓN CRÍTICA: no procesar carpeta duplicados
            if (
                self.use_folder
                and self.trash_folder
                and self.trash_folder in file.parents
            ):
                continue

            # Excluir artefactos internos
            if file.name.startswith("optimization_report_"):
                continue

            if file.name.startswith("resultado_completo_"):
                continue

            if file.name == ".phash_cache.pkl":
                continue

            if ImageAnalyzer.is_likely_image(file):
                yield file

    # =========================================================
    # ======================== RUN ============================
    # =========================================================

    def run(self) -> Dict:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
        print(f"Inicio de optimización: {timestamp}")

        print("Paso 1: Buscando duplicados exactos...")
        exact_dups = self._find_exact_duplicates()

        print("Paso 2: Listando candidatos restantes...")
        candidates = [
            file for file in self._iter_image_files() if file not in exact_dups
        ]

        print(f"Encontrados {len(candidates)} candidatos para análisis perceptual")

        # ================= CACHÉ =================
        cache_path = self.folder / ".phash_cache.pkl"
        cache = {}

        if cache_path.exists():
            try:
                with open(cache_path, "rb") as f:
                    cache = pickle.load(f)
                print(f"Caché cargado: {len(cache)} entradas")
            except:
                cache = {}

        # ================= PHASH =================
        files_for_grouping: List[Path] = []
        phash_dict: Dict[str, imagehash.ImageHash] = {}

        if candidates:
            print("\nCalculando hashes perceptuales en paralelo...")

            def compute_phash_wrapper(file: Path):
                file_str = str(file)
                if file_str in cache:
                    return (file, cache[file_str]["phash"])

                try:
                    phash = ImageAnalyzer.compute_phash(file)
                    if phash:
                        cache[file_str] = {"phash": phash}
                        return (file, phash)
                except Exception as e:
                    print(f"Error calculando pHash para {file.name}: {e}")
                return None

            with ThreadPoolExecutor(max_workers=8) as executor:
                futures = [
                    executor.submit(compute_phash_wrapper, c) for c in candidates
                ]

                for future in tqdm(
                    as_completed(futures),
                    total=len(candidates),
                    desc="Procesando perceptual",
                ):
                    result = future.result()
                    if result:
                        file, phash = result
                        files_for_grouping.append(file)
                        phash_dict[str(file)] = phash

            with open(cache_path, "wb") as f:
                pickle.dump(cache, f)

        # ================= AGRUPACIÓN =================
        group_manager = GroupManager()
        groups = group_manager.group_images(files_for_grouping, phash_dict)

        kept = 0
        deleted = 0

        for idx, group in enumerate(groups):
            if len(group) <= 1:
                continue

            best = DecisionEngine.select_best_version(group)
            ordered_group = [best] + [f for f in group if f != best]
            group_str = [str(f) for f in ordered_group]

            kept += 1

            for inferior in ordered_group[1:]:
                action = self._safe_delete(inferior)
                deleted += 1
                self.report["actions"].append(
                    {
                        "keep": str(best),
                        "delete": str(inferior),
                        "action": action,
                    }
                )

            self.report["groups"].append(
                {
                    "group_id": idx,
                    "files": group_str,
                    "best": str(best),
                    "type": "perceptual_duplicate",
                }
            )

        # ================= SUMMARY =================
        self.report["summary"] = {
            "timestamp": timestamp,
            "groups_found": len(self.report["groups"]),
            "deleted_files": deleted,
        }

        # ================= JSON =================
        report_path = self.folder / f"optimization_report_{timestamp}.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(self.report, f, indent=2, ensure_ascii=False)

        # ================= HTML =================
        self._generate_html_report(timestamp)

        print("\nOptimización completada.")
        print(f"Reporte JSON: {report_path}")
        print(f" - Imágenes procesadas: {len(files_for_grouping):,}")
        print(f" - Grupos detectados: {len(groups):,}")
        print(f" - Grupos conservados automáticamente: {kept:,}")
        print(f" - Archivos eliminados/movidos (duplicados): {deleted:,}")

        return self.report

    # =========================================================
    # ===================== HTML REPORT =======================
    # =========================================================

    def _generate_html_report(self, timestamp: str):

        html_path = self.folder / f"resultado_completo_{timestamp}.html"

        html = f"""
        <html>
        <head>
        <title>Resultado Optimización - {timestamp}</title>
        <style>
            body {{ font-family: Arial; margin:40px; background:#f4f6f8; }}
            .group {{ background:white; padding:20px; margin-bottom:30px;
                      border-radius:10px; box-shadow:0 2px 6px rgba(0,0,0,0.1); }}
            .best {{ border:3px solid #2ecc71; }}
            .deleted {{ opacity:0.6; border:2px solid #e74c3c; }}
            img {{ max-width:220px; margin:8px; border-radius:6px; }}
            .placeholder {{
                width:220px;height:150px;
                display:flex;align-items:center;justify-content:center;
                background:#eee;border-radius:6px;
            }}
            .badge {{ padding:4px 10px; border-radius:6px; font-size:12px; }}
            .auto {{ background:#2ecc71; color:white; }}
            .exact {{ background:#9b59b6; color:white; }}
        </style>
        </head>
        <body>
        <h1>Resultado Optimización</h1>
        <p>Fecha: {timestamp}</p>
        """

        for group in self.report["groups"]:
            html += "<div class='group'>"
            html += f"<h2>Grupo {group['group_id']}</h2>"

            if group.get("type") == "exact_duplicate":
                html += "<span class='badge exact'>Duplicado Exacto</span>"
            else:
                html += "<span class='badge auto'>Duplicado Perceptual</span>"

            html += "<div>"

            for file_path in group["files"]:
                path_obj = Path(file_path)
                css_class = ""

                if group["best"] == file_path:
                    css_class = "best"
                else:
                    css_class = "deleted"

                if path_obj.exists():
                    with open(path_obj, "rb") as img_file:
                        b64_img = base64.b64encode(img_file.read()).decode("utf-8")

                    ext = path_obj.suffix.lower()
                    mime = (
                        "jpeg"
                        if ext in [".jpg", ".jpeg"]
                        else "png" if ext == ".png" else "gif"
                    )

                    html += f"""
                        <div style="display:inline-block;text-align:center;">
                        <img class="{css_class}"
                             src="data:image/{mime};base64,{b64_img}">
                        <div>{path_obj.name}</div>
                        </div>
                    """
                else:
                    html += f"""
                        <div style="display:inline-block;text-align:center;">
                        <div class="placeholder {css_class}">
                            🗑 Eliminado
                        </div>
                        <div>{path_obj.name}</div>
                        </div>
                    """

            html += "</div></div>"

        html += "</body></html>"

        with open(html_path, "w", encoding="utf-8") as f:
            f.write(html)

        print(f"HTML generado: {html_path}")

    # =========================================================
    # ===================== DELETE SAFE =======================
    # =========================================================

    def _safe_delete(self, file: Path) -> str:
        if self.dry_run:
            return "[DRY RUN]"

        if self.use_folder and self.trash_folder:
            dest = self.trash_folder / file.name
            counter = 1

            while dest.exists():
                dest = self.trash_folder / f"{dest.stem}_{counter}{dest.suffix}"
                counter += 1

            shutil.move(str(file), str(dest))
            return f"movido_a_duplicados: {dest.name}"

        else:
            send2trash(str(file))
            return "enviado_a_papelera"

    # =========================================================
    # ================= DUPLICADOS EXACTOS ====================
    # =========================================================

    def _find_exact_duplicates(self) -> set:
        hashes = {}
        to_remove = set()

        # ================= HASH AGRUPATION =================
        for file in self._iter_image_files():
            h = ImageAnalyzer.compute_sha256(file)
            hashes.setdefault(h, []).append(file)

        # ================= PROCESS GROUPS =================
        for files in hashes.values():
            if len(files) <= 1:
                continue

            # 🔹 Elegimos determinísticamente la mejor versión
            # (ej: mayor tamaño = mayor calidad)
            original = max(files, key=lambda f: f.stat().st_size)

            # 🔹 Ordenamos el grupo con el original primero
            ordered = [original] + [f for f in files if f != original]

            # 🔹 Guardamos grupo en reporte
            self.report["groups"].append(
                {
                    "group_id": f"exact_{len(self.report['groups'])}",
                    "files": [str(f) for f in ordered],
                    "best": str(original),
                    "type": "exact_duplicate",
                }
            )

            # 🔹 Eliminamos duplicados
            for dup in ordered[1:]:
                to_remove.add(dup)
                action = self._safe_delete(dup)

                self.report["actions"].append(
                    {
                        "keep": str(original),
                        "delete": str(dup),
                        "action": action,
                    }
                )

        return to_remove
