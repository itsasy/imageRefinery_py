from concurrent.futures import ThreadPoolExecutor, as_completed
from copyreg import pickle
from pathlib import Path
import shutil
from typing import Dict
from tqdm import tqdm

from send2trash import send2trash
from decision_engine import DecisionEngine
from group_manager import GroupManager
from image_analyzer import ImageAnalyzer
import json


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
            print("Modo: Enviar duplicados a la papelera del sistema (send2trash)")

        self.report = {"groups": [], "actions": [], "summary": {}}

    def run(self) -> Dict:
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

        # ── CACHÉ DE pHash ──
        cache_path = self.folder / ".phash_cache.pkl"
        cache = {}
        if cache_path.exists():
            try:
                with open(cache_path, "rb") as f:
                    cache = pickle.load(f)
                print(f"Caché cargado: {len(cache)} entradas previas")
            except Exception as e:
                print(f"Error al cargar caché: {e}. Se creará uno nuevo.")
                cache = {}

        # ── CÁLCULO PARALELO DE pHash CON BARRA ──
        group_manager = GroupManager()

        if candidates:
            print("\nCalculando hashes perceptuales en paralelo...")

            def compute_phash_wrapper(file: Path):
                file_str = str(file)
                if file_str in cache:
                    return (file, cache[file_str]["phash"])

                try:
                    phash = ImageAnalyzer.compute_phash(file)
                    if phash:
                        # Guardamos inmediatamente en cache (aunque se guarde al final)
                        cache[file_str] = {"phash": phash}
                        return (file, phash)
                    else:
                        return None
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
                        group_manager.add_image(file, phash)

            # Guardar caché actualizado al final
            try:
                with open(cache_path, "wb") as f:
                    pickle.dump(cache, f)
                print(f"Caché actualizado y guardado: {len(cache)} entradas")
            except Exception as e:
                print(f"Error al guardar caché: {e}")

        else:
            print("No hay candidatos para análisis perceptual.")

        # ── Procesamiento de grupos ──
        kept = 0
        deleted = 0
        manual = 0

        for phash_key, group in group_manager.groups.items():
            best = DecisionEngine.select_best_version(group)
            group_str = [str(f) for f in group]

            if best is None:
                manual += 1
                self.report["actions"].append(
                    {
                        "type": "manual_review_needed",
                        "group": group_str,
                        "reason": "No se pudo determinar una versión claramente superior.",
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
                    "phash": phash_key,
                    "files": group_str,
                    "best": str(best) if best else "manual_review_needed",
                }
            )

        # ── Summary y guardado ──
        self.report["summary"] = {
            "total_processed": len(candidates),
            "groups_found": len(group_manager.groups),
            "kept": kept,
            "deleted": deleted,
            "manual_review_needed": manual,
        }

        report_path = self.folder / "optimization_report.json"
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(self.report, f, indent=2, ensure_ascii=False)

        # ── Resumen final legible ──
        print(f"\nOptimización completada. Reporte guardado en: {report_path}")
        print("Resultado final:")
        print(f"  • Imágenes analizadas:          {len(candidates):,}")
        print(f"  • Grupos detectados:            {len(group_manager.groups):,}")
        print(f"  • Imágenes conservadas:         {kept:,}")
        print(f"  • Archivos movidos/eliminados:  {deleted:,}")
        print(f"  • Grupos para revisión manual:  {manual:,}")

        return self.report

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
                # print(f"Duplicado exacto detectado y marcado: {file.name} → {action}")
            else:
                hashes[h] = file  # La primera copia se conserva

        return to_remove

    def _safe_delete(self, file: Path) -> str:
        if self.dry_run:
            mode = "carpeta duplicados" if self.use_folder else "papelera del sistema"
            return f"[DRY RUN] Se habría movido a {mode}"

        if self.use_folder:
            dest = self.trash_folder / file.name
            counter = 1
            base = dest
            while dest.exists():
                stem = f"{base.stem}_{counter}"
                dest = base.with_stem(stem)
                counter += 1
            shutil.move(str(file), str(dest))
            return f"movido_a_duplicados: {dest.name}"
        else:
            try:
                send2trash.send2trash(str(file))
                return "enviado_a_papelera"
            except Exception as e:
                return f"ERROR: {str(e)}"
