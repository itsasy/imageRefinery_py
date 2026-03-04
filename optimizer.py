from concurrent.futures import ThreadPoolExecutor, as_completed
import pickle
from pathlib import Path
import shutil
from typing import Dict, List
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

        # Carpeta para revisión manual
        self.manual_review_folder = folder / "revision_manual"
        self.manual_review_folder.mkdir(exist_ok=True)

        self.report = {"groups": [], "actions": [], "summary": {}}

    def run(self) -> Dict:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
        print(f"Inicio de optimización: {timestamp}")

        print("Paso 1: Buscando duplicados exactos...")
        exact_dups = self._find_exact_duplicates()

        print("Paso 2: Listando candidatos restantes...")
        candidates = []
        for file in self.folder.rglob("*"):
            if (
                file.is_file()
                and ImageAnalyzer.is_likely_image(file)
                and file not in exact_dups
            ):
                candidates.append(file)

        print(f"Encontrados {len(candidates)} candidatos para análisis perceptual")

        # ───── CACHÉ pHash ─────
        cache_path = self.folder / ".phash_cache.pkl"
        cache = {}
        if cache_path.exists():
            try:
                with open(cache_path, "rb") as f:
                    cache = pickle.load(f)
                print(f"Caché cargado: {len(cache)} entradas")
            except Exception as e:
                print(f"Error al cargar caché: {e}. Se creará uno nuevo.")
                cache = {}

        # ───── CÁLCULO PARALELO pHash ─────
        files_for_grouping: List[Path] = []
        phash_dict: Dict[str, str] = {}  # Para pasar a group_images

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
                    unit="img",
                    miniters=1,
                    dynamic_ncols=True,
                ):
                    result = future.result()
                    if result:
                        file, phash = result
                        files_for_grouping.append(file)
                        if phash:
                            phash_dict[str(file)] = phash

            # Guardar caché
            try:
                with open(cache_path, "wb") as f:
                    pickle.dump(cache, f)
                print(f"Caché actualizado y guardado: {len(cache)} entradas")
            except Exception as e:
                print(f"Error al guardar caché: {e}")

        else:
            print("No hay candidatos para análisis perceptual.")

        # ───── AGRUPACIÓN DETERMINISTA ─────
        group_manager = GroupManager()
        groups = group_manager.group_images(files_for_grouping, phash_dict=phash_dict)

        kept = 0
        deleted = 0
        manual = 0
        manual_files_count = 0

        manual_groups_data = []

        for idx, group in enumerate(groups):
            best = DecisionEngine.select_best_version(group)
            group_str = [str(f) for f in group]

            if len(group) <= 1:
                continue

            if best is None:
                manual += 1
                manual_files_count += len(group)
                moved_files = []

                if not self.dry_run:
                    # Timestamp único para este grupo
                    timestamp_suffix = datetime.now().strftime("_%Y%m%d_%H%M%S")

                    group_folder_name = f"grupo_{idx:04d}{timestamp_suffix}"
                    group_folder = self.manual_review_folder / group_folder_name
                    group_folder.mkdir(exist_ok=True)

                    for file in group:
                        new_name = f"{file.stem}{timestamp_suffix}{file.suffix}"
                        dest = group_folder / new_name

                        counter = 1
                        base = dest
                        while dest.exists():
                            dest = group_folder / f"{base.stem}_{counter}{base.suffix}"
                            counter += 1

                        shutil.move(str(file), str(dest))
                        moved_files.append(str(dest))

                # Guardar info en reportes
                manual_groups_data.append(
                    {
                        "group_id": idx,
                        "group_folder": str(group_folder),
                        "files": moved_files,
                        "file_count": len(group),
                        "destination": str(self.manual_review_folder),
                        "reason": "Empate en puntuación - revisar manualmente",
                    }
                )

                self.report["actions"].append(
                    {
                        "type": "manual_review_needed",
                        "group": moved_files,
                        "file_count": len(group),
                        "group_folder": str(group_folder),
                        "reason": "Empate en puntuación - revisar manualmente",
                    }
                )

            else:
                kept += 1
                for inferior in [f for f in group if f != best]:
                    action = self._safe_delete(inferior)
                    deleted += 1
                    self.report["actions"].append(
                        {
                            "keep": str(best),
                            "delete": str(inferior),
                            "action": action,
                            "reason": "Versión inferior según el motor de decisión.",
                        }
                    )

            self.report["groups"].append(
                {
                    "group_id": idx,
                    "files": group_str,
                    "best": str(best) if best else "manual_review_needed",
                    "file_count": len(group),
                }
            )

        # ───── Summary ─────
        self.report["summary"] = {
            "timestamp": timestamp,
            "total_processed": len(files_for_grouping),
            "groups_found": len(groups),
            "kept_groups": kept,
            "deleted_files": deleted,
            "manual_review_groups": manual,
            "manual_review_files_moved": manual_files_count,
        }

        # ───── Guardar reporte principal con timestamp ─────
        report_path = self.folder / f"optimization_report_{timestamp}.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(self.report, f, indent=2, ensure_ascii=False)

        # ───── Guardar JSON específico de revisión manual ─────
        if manual_groups_data:
            manual_json_path = self.folder / f"manual_review_needed_{timestamp}.json"
            with open(manual_json_path, "w", encoding="utf-8") as f:
                json.dump(manual_groups_data, f, indent=2, ensure_ascii=False)
            print(f"JSON de revisión manual guardado en: {manual_json_path}")

            # ───── Generar HTML con miniaturas ─────
            html_path = self.folder / f"revision_manual_{timestamp}.html"
            html_content = f"""
            <html>
            <head>
                <title>Revisión Manual - Grupos Ambiguos ({timestamp})</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 20px; }}
                    .group {{ border: 1px solid #ddd; margin-bottom: 30px; padding: 15px; border-radius: 8px; }}
                    h2 {{ color: #333; }}
                    img {{ max-width: 320px; margin: 8px; border: 1px solid #ccc; border-radius: 4px; }}
                    .info {{ color: #666; font-size: 0.95em; }}
                </style>
            </head>
            <body>
                <h1>Grupos para Revisión Manual</h1>
                <p>Total grupos: {len(manual_groups_data)} | Total archivos: {manual_files_count}</p>
                <p>Fecha: {timestamp}</p>
            """

            for group in manual_groups_data:
                html_content += f"""
                <div class="group">
                    <h2>Grupo {group['group_id']} ({group['file_count']} archivos)</h2>
                    <p class="info">Carpeta: {group['group_folder']}</p>
                    <p class="info">Motivo: {group['reason']}</p>
                """

                for file_path in group["files"]:
                    try:
                        with open(file_path, "rb") as img_file:
                            b64_img = base64.b64encode(img_file.read()).decode("utf-8")
                        ext = Path(file_path).suffix.lower()
                        mime = (
                            "jpeg"
                            if ext in [".jpg", ".jpeg"]
                            else "png" if ext == ".png" else "gif"
                        )
                        html_content += f'<img src="data:image/{mime};base64,{b64_img}" alt="{Path(file_path).name}" title="{Path(file_path).name}" />'
                    except Exception as e:
                        html_content += (
                            f"<p>Error cargando {Path(file_path).name}: {str(e)}</p>"
                        )

                html_content += "</div>"

            html_content += "</body></html>"

            with open(html_path, "w", encoding="utf-8") as f:
                f.write(html_content)

            print(f"HTML de revisión manual generado en: {html_path}")
            print(
                "Abre el archivo en tu navegador para ver miniaturas y decidir qué conservar."
            )

        # ───── Resumen final en consola ─────
        print("\nOptimización completada.")
        print(f"Reporte principal: {report_path}")
        print(f" - Imágenes procesadas: {len(files_for_grouping):,}")
        print(f" - Grupos detectados: {len(groups):,}")
        print(f" - Grupos conservados automáticamente: {kept:,}")
        print(f" - Archivos eliminados/movidos (duplicados): {deleted:,}")
        print(f" - Grupos para revisión manual: {manual:,}")
        print(f" - Archivos movidos a revisión manual: {manual_files_count:,}")

        if manual_files_count > 0:
            print(
                f"\n¡Atención! {manual_files_count:,} archivos fueron movidos a subcarpetas dentro de:"
            )
            print(f"   → {self.manual_review_folder}")
            print("Cada grupo tiene su propia carpeta (grupo_XXXX).")
            print("Revisa el HTML generado para ver miniaturas y decidir.")
        else:
            print("\nNo hay grupos ambiguos. Todo procesado automáticamente.")

        return self.report

    def _safe_delete(self, file: Path) -> str:
        if self.dry_run:
            return "[DRY RUN]"

        if self.use_folder:
            dest = self.trash_folder / file.name
            counter = 1
            base = dest
            while dest.exists():
                dest = base.with_stem(f"{base.stem}_{counter}")
                counter += 1
            shutil.move(str(file), str(dest))
            return f"movido_a_duplicados: {dest.name}"
        else:
            send2trash(str(file))
            return "enviado_a_papelera"

    def _find_exact_duplicates(self) -> set:
        hashes = {}
        to_remove = set()

        for file in self.folder.rglob("*"):
            if not file.is_file() or not ImageAnalyzer.is_likely_image(file):
                continue

            h = ImageAnalyzer.compute_sha256(file)

            if h in hashes:
                to_remove.add(file)
                action = self._safe_delete(file)
                print(f"Duplicado exacto detectado y marcado: {file.name} → {action}")
            else:
                hashes[h] = file
        return to_remove
