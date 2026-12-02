# Resultados — Serigrafía / Pop-Print (escritorio)

**Equipo:** AMD Ryzen 9 6900HX · NVIDIA RTX 3070 Ti Laptop (OpenCL, driver 620.73.04) · OpenCV 5 · Linux.
**Entrada:** 640×480, vídeo sintético (paneo y zoom sobre `docs/astronauta.png`). Parámetros por defecto salvo k.

## Tiempo por frame según el kernel propio

Mediana de 5 pasadas (15 repeticiones por punto), con cada dispositivo precalentado.
La GPU estuvo en P0 a 1785 MHz en los 75 puntos. El tiempo de GPU incluye la subida a VRAM y `ocl::finish()`.

| k | CPU (ms) | GPU (ms) | Speedup |
|---|---|---|---|
| 3 | 5.01 | 3.03 | x1.65 |
| 7 | 6.20 | 3.19 | x1.94 |
| 11 | 8.73 | 3.26 | x2.68 |
| 15 | 5.61 | 3.29 | x1.70 |
| 19 | 5.90 | 3.35 | x1.76 |
| 23 | 5.77 | 3.52 | x1.64 |
| 27 | 5.54 | 3.50 | x1.58 |
| 31 | 5.57 | 3.79 | x1.47 |
| 35 | 5.35 | 4.09 | x1.31 |
| 39 | 5.34 | 4.29 | x1.25 |
| 43 | 5.62 | 4.36 | x1.29 |
| 47 | 6.01 | 4.79 | x1.26 |
| 51 | 5.93 | 4.97 | x1.19 |
| 55 | 5.69 | 5.25 | x1.08 |
| 59 | 6.28 | 5.51 | x1.14 |

- La GPU gana en todos los tamaños: de x2,68 (k=11) a x1,08 (k=55).
- El tiempo de CPU sube hasta k=11 y después baja y queda casi plano. Es lo esperable si `filter2D` cambia a DFT
  con kernels grandes (comportamiento documentado de OpenCV; aquí no se verificó por perfilado).
- El tiempo de GPU crece con k, por lo que la ventaja se reduce.

## Estado de energía de la GPU

Sin precalentar, la GPU bajó a P8 (unos 210–345 MHz) en la mayoría de las pasadas y tardó 11–16 ms,
más que la CPU en casi todos los tamaños. Ver `graficas/gpu_estado_energia.png`.

## Aplicación completa (k=15, unos 30 s por modo, una sesión)

| Modo | FPS | RAM (MB) | CPU del proceso |
|---|---|---|---|
| CPU | 21,4 | 745 | 367 % |
| GPU | 24,3 | 745 | 222 % |
| Ambos | 23,2 | 745 | 375 % |

- Los FPS incluyen decodificar el vídeo, 6 texturas, VTK y el panel; el filtro no es el único costo.
- La sesión es ruidosa (otros programas abiertos y energía variable): la diferencia de FPS entre modos no es concluyente.
- La RAM coincide porque la app mantiene los dos pipelines en memoria en todos los modos.
- 100 % de CPU equivale a un hilo.

## Equivalencia CPU/GPU

En la imagen de prueba difiere el 0,0046 % de los píxeles (`ejemplos/cpu_vs_gpu.png`).
