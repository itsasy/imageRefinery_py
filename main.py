import click
import json
from pathlib import Path

from optimizer import Optimizer


@click.command()
@click.option(
    "--folder",
    required=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Carpeta con imágenes a optimizar",
)
@click.option(
    "--dry-run",
    default=True,
    help="Simular sin mover/borrar nada (recomendado la primera vez)",
)
@click.option(
    "--dry-run/--no-dry-run",
    default=True,
    help="Simular sin mover/borrar nada (usa --no-dry-run para ejecutar de verdad)",
)
@click.option(
    "--trash-mode",
    default="trash",
    type=click.Choice(["trash", "0", "off", "folder", "1", "on"], case_sensitive=False),
    help='trash/0/off = papelera | folder/1/on = carpeta "duplicados"',
)
def main(folder: Path, dry_run: bool, trash_mode: str):
    print(f"Escaneando carpeta: {folder}")
    print(f"Dry-run: {'ACTIVADO' if dry_run else 'DESACTIVADO'}")

    optimizer = Optimizer(folder, dry_run=dry_run, trash_mode=trash_mode)
    report = optimizer.run()

    print("\nResumen:")
    print(json.dumps(report["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
