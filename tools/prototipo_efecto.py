"""
prototipo_efecto.py — El efecto "Serigrafía / Pop-Print" en Python
Proyecto Integrador Visión Artificial — Angélica Panamá, José Ayala

Réplica 1:1 de common/serigrafia_effect.hpp (mismas operaciones, mismo orden,
mismos parámetros por defecto) para explicar y afinar el efecto sin compilar.
Genera docs/etapas_efecto.png con las etapas intermedias y mide el tiempo de
CPU para varios tamaños del kernel propio.

Uso:
  python prototipo_efecto.py                       # usa ../docs/astronauta.png
  python prototipo_efecto.py foto.jpg --out etapas.png
"""
import argparse
import os
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# Paleta fija (BGR) ordenada de oscuro a claro por luminancia
PALETTE = np.array([
    (40, 25, 20),     # tinta azul-negra
    (140, 50, 30),    # azul profundo
    (45, 35, 210),    # rojo intenso
    (140, 60, 230),   # magenta
    (170, 170, 40),   # verde azulado
    (30, 120, 245),   # naranja
    (40, 215, 250),   # amarillo
    (215, 240, 250),  # crema (papel)
], np.uint8)


def make_odd(k, minimum=1):
    k = max(k, minimum)
    return k + 1 if k % 2 == 0 else k


def ink_kernel(k):
    """Kernel propio: ventana de Hann circular, K = ½(1+cos(πr/R)), ΣK = 1."""
    k = make_odd(k, 3)
    c = (k - 1) / 2
    R = c + 1
    y, x = np.mgrid[0:k, 0:k] - c
    r = np.sqrt(x ** 2 + y ** 2)
    K = np.where(r < R, 0.5 * (1 + np.cos(np.pi * r / R)), 0.0)
    return (K / K.sum()).astype(np.float32)


def palette_lut(n):
    n = int(np.clip(n, 2, 8))
    v = np.arange(256)
    level = np.minimum(n - 1, v * n // 256)
    idx = np.rint(level * 7 / (n - 1)).astype(int)
    return PALETTE[idx].reshape(1, 256, 3)


def level_lut(n):
    n = int(np.clip(n, 2, 8))
    v = np.arange(256)
    return (np.minimum(n - 1, v * n // 256) * 255 // (n - 1)).astype(np.uint8)


def ellipse(k):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def run(img, kernel_k=15, bilateral_d=9, sigma=60.0, median_k=5, edge_thresh=45,
        morph_k=3, levels=4, clean_k=5, eq_strength=0.5):
    st = {"original": img}

    # (1) Ecualización parcial de la luminancia (Y de YCrCb)
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycc)
    y = cv2.addWeighted(cv2.equalizeHist(y), eq_strength, y, 1 - eq_strength, 0)
    eq = cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)
    st["ecualizada"] = eq

    # (2) Bilateral a color
    bil = cv2.bilateralFilter(eq, make_odd(bilateral_d), sigma, sigma)
    st["bilateral"] = bil

    # (3) Tono + (4) kernel propio de difusión de tinta
    gray = cv2.cvtColor(bil, cv2.COLOR_BGR2GRAY)
    soft = cv2.filter2D(gray, -1, ink_kernel(kernel_k), borderType=cv2.BORDER_REFLECT)

    # (5) Limpieza: mediana + apertura + cierre en gris
    se_clean = ellipse(make_odd(clean_k, 3))
    tone = cv2.medianBlur(soft, make_odd(median_k, 3))
    tone = cv2.morphologyEx(tone, cv2.MORPH_OPEN, se_clean)
    tone = cv2.morphologyEx(tone, cv2.MORPH_CLOSE, se_clean)
    st["tono"] = tone

    # (6) Posterización: niveles escalonados para el contorno
    lv = cv2.LUT(tone, level_lut(levels))

    # (7) Laplaciano + umbral sobre las manchas cuantizadas
    lap = cv2.convertScaleAbs(cv2.Laplacian(lv, cv2.CV_16S, ksize=3))
    _, edges = cv2.threshold(lap, edge_thresh, 255, cv2.THRESH_BINARY)

    # (8) Morfología del contorno: cierre 5x5, apertura 3x3, dilatación morph_k
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, ellipse(5))
    edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, ellipse(3))
    edges = cv2.dilate(edges, ellipse(make_odd(morph_k, 1)))
    st["contorno"] = edges

    # (9) Paleta (LUT de 3 canales) + contorno con la tinta más oscura
    poster = cv2.LUT(cv2.cvtColor(tone, cv2.COLOR_GRAY2BGR), palette_lut(levels))
    st["posterizada"] = poster
    out = poster.copy()
    out[edges > 0] = PALETTE[0]
    st["final"] = out
    return st


def label(img, text):
    img = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (30, 30, 30), cv2.FILLED)
    cv2.putText(img, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("imagen", nargs="?", default=os.path.join(HERE, "..", "docs", "astronauta.png"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "docs", "etapas_efecto.png"))
    args = ap.parse_args()

    img = cv2.imread(args.imagen)
    if img is None:
        raise SystemExit(f"No se pudo leer {args.imagen}")

    st = run(img)
    row1 = np.hstack([label(st["original"], "1. Original"),
                      label(st["ecualizada"], "2. Ecualizada (Y)"),
                      label(st["bilateral"], "3. Bilateral")])
    row2 = np.hstack([label(st["tono"], "4. Tono limpio (kernel propio)"),
                      label(st["contorno"], "5. Contorno"),
                      label(st["final"], "6. Final")])
    cv2.imwrite(args.out, np.vstack([row1, row2]))
    print("Guardado:", os.path.normpath(args.out))

    for k in (3, 15, 31, 61):
        t = time.perf_counter()
        run(img, kernel_k=k)
        print(f"k={k:2d}  {(time.perf_counter() - t) * 1000:7.1f} ms (CPU, Python)")


if __name__ == "__main__":
    main()
