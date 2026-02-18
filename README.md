
# ImageRefinery

Un optimizador inteligente de biblioteca de imágenes personales.  
Detecta duplicados visuales (incluso con recomresión, recortes, reescalas, filtros leves, screenshots, etc.) y conserva automáticamente la mejor versión disponible, eliminando o moviendo las inferiores de forma segura.

---

## Características principales

- Detección de duplicados **exactos** (SHA256)
- Detección de duplicados **perceptuales** (pHash + confirmación SSIM)
- Motor de decisión basado en:
  - Resolución
  - Calidad de compresión (bits por píxel aproximado)
  - Presencia de metadatos EXIF
  - Penalización a screenshots/recortes
- Modo **dry-run** (simulación) por defecto
- Dos modos de eliminación:
  - Mover a carpeta `duplicados/` local
  - Enviar a la papelera del sistema (`send2trash`)
- Reporte JSON detallado con decisiones y razones
- CLI simple con Click
- Estructura modular:
  - `ImageAnalyzer`
  - `GroupManager`
  - `DecisionEngine`
  - `Optimizer`

---

## Requisitos

- Python 3.9+
- Dependencias:

```bash
pip install pillow imagehash scikit-image numpy click send2trash
````

---

## Instalación

1. Clona el repositorio:

```bash
git clone https://github.com/tu-usuario/imagerefinery.git
cd imagerefinery
```

2. Crea y activa un entorno virtual (recomendado):

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

3. Instala dependencias:

```bash
pip install -r requirements.txt
```

---

## Uso básico

### Simulación (dry-run por defecto) — recomendado la primera vez

```bash
python main.py --folder "/ruta/a/tu/carpeta/fotos" --trash-mode folder
```

### Ejecución real (mueve a carpeta `duplicados/`)

```bash
python main.py --folder "/ruta/a/tu/carpeta/fotos" --trash-mode folder --no-dry-run
```

### Enviar duplicados a la papelera del sistema

```bash
python main.py --folder "/ruta/a/tu/carpeta/fotos" --trash-mode trash --no-dry-run
```

---

## Opciones principales

```text
--folder                     Carpeta con imágenes (obligatorio)
--dry-run / --no-dry-run     Simular o ejecutar de verdad (default: --dry-run)
--trash-mode                 trash | folder | 0 | 1 | off | on (default: trash)
```

---

## Después de ejecutar, revisa

* `duplicados/` (si usaste `--trash-mode folder`)
* `optimization_report.json` en la carpeta escaneada