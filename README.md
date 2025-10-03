#### Clasificación funcional de enzimas GH13 con modelos de lenguaje de proteínas
### Descripción general

Este repositorio contiene scripts y notebooks utilizados para explorar determinantes funcionales de enzimas de la familia GH13, enfocándose en la distinción entre hidrolasas y transferasas.

El trabajo combina enfoques de bioinformática estructural y aprendizaje profundo, aprovechando modelos de lenguaje de proteínas como ESM (Evolutionary Scale Modeling, versión Cambrian), junto con herramientas de análisis estadístico y representaciones estructurales (p. ej., 3Di).



### ¿Qué hacen los scripts?

`embeddings/` → generación de embeddings de secuencias GH13 con ESM Cambrian.

`analysis/` → obtención de gráfico para PCA, clustering y análisis estadístico de las representaciones.

`visualization/` → gráficos en 2D y 3D de embeddings y agrupamientos funcionales.

`datasets/` → listas de secuencias GH13 con anotaciones experimentales (hidrolasa/transferasa).

`results/` → figuras y tablas con diferencias significativas entre ambas clases en distintas capas del modelo.

