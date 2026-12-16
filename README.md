# Práctica 10: Búsqueda de una cara

[![Abrir en Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Alejandro225425/practica10-searchface/blob/main/notebooks/Practica10_SearchFace_Ramos.ipynb)

Implementación reproducible de búsqueda facial con **MTCNN** para detección y **AdaFace IR-50** para embeddings de 512 dimensiones. Incluye el notebook ejecutado, utilidades Python reutilizables, resultados y el informe en PDF.

## Autoría

- **Luis Alejandro Ramos Aguirre (Aral)** — código UNSAAC **225425**
- Escuela Profesional de Ingeniería Informática y de Sistemas
- Entrega individual

## Instalación y ejecución local

Se recomienda Python 3.10–3.12. Desde la raíz:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
git clone --depth 1 https://github.com/mk-minchul/AdaFace.git third_party/AdaFace
New-Item -ItemType Directory -Force pretrained | Out-Null
python -m gdown "https://drive.google.com/uc?id=1eUaSHG4pGlIZK7hBkqjyp2fc2epKoBvI" -O pretrained/adaface_ir50_ms1mv2.ckpt
python -m src.main
```

El notebook `notebooks/Practica10_SearchFace_Ramos.ipynb` realiza la instalación/clonado y la descarga de pesos automáticamente cuando hace falta. Para ejecutarlo localmente, abre el notebook desde la raíz y selecciona el entorno en el que instalaste las dependencias.

### Pesos de AdaFace

Se usa el checkpoint **IR-50 MS1MV2** publicado por el repositorio oficial: [descarga Google Drive](https://drive.google.com/file/d/1eUaSHG4pGlIZK7hBkqjyp2fc2epKoBvI/view?usp=sharing). Debe quedar en `pretrained/adaface_ir50_ms1mv2.ckpt`. El código no crea pesos sustitutos: si falla la descarga automática, descárgalo desde ese enlace y colócalo en esa ruta. El modelo está licenciado para investigación no comercial; consulta la licencia oficial de [AdaFace](https://github.com/mk-minchul/AdaFace#license) antes de reutilizarlo.

## Google Colab

Abre el notebook con el badge superior y ejecuta todas las celdas. La instalación mantiene el PyTorch que provee Colab, clona AdaFace en `third_party/AdaFace` y descarga el checkpoint oficial. Si se trabaja en una copia limpia, el notebook busca `loreto.zip` en la raíz y extrae solo los archivos de datos admitidos; también comprueba los seis archivos requeridos.

## Resultados

- `results/enrollment_face.jpg`: cara de enrolamiento alineada.
- `results/gallery_marked/`: imágenes individuales con coincidencias sobre el umbral anotadas en rojo.
- `results/gallery_marked/galeria_anotada.jpg`: lámina de la galería.
- `results/comparacion.jpg`: enrolamiento y caras coincidentes.
- `results/bb.csv`, `results/scores.csv`, `results/scores_matrix.csv` y `results/thresholds.csv`: cajas y resultados numéricos.
- `report/main.pdf`: informe técnico en español.

### Capturas de la ejecución

![Galería detectada con coincidencias resaltadas](results/gallery_marked/galeria_anotada.jpg)

![Comparación de enrolamiento y caras coincidentes](results/comparacion.jpg)

**Ejecución verificada en CPU:** se detectaron 35 caras en total y 5 coincidencias (una por imagen), con índices `j = 0, 10, 13, 18, 21`. En este conjunto, los umbrales 0.35, 0.45 y 0.55 dieron el mismo resultado. La inspección visual no mostró falsos positivos ni negativos entre estas cinco imágenes; esto no reemplaza una evaluación con etiquetas independientes.

## Estructura

```text
data/          Imágenes del ejercicio
notebooks/     Notebook del enunciado con celdas ejecutadas
src/           Detección, alineamiento, embeddings, matching y visualización
results/       Figuras y tablas generadas
report/        Fuente LaTeX, bibliografía, figuras y PDF
```

## Referencias

- Zhang et al., MTCNN, *IEEE Signal Processing Letters*, 2016.
- Kim et al., AdaFace, *CVPR*, 2022.
- [facenet-pytorch](https://github.com/timesler/facenet-pytorch).
