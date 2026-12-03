# Proyecto Integrador — Parte I: "Serigrafía / Pop-Print" con OpenCL + VTK

**Visión Artificial · Computación · Oct 2026 – Feb 2027**
**Integrantes:** Angélica Panamá · José Ayala

Efecto artístico propio que convierte el video en una **serigrafía estilo pop-art**: la imagen
se simplifica en manchas grandes, se reduce a **pocas tintas planas** de una paleta fija de alto
contraste y se le imprime encima un **contorno oscuro** entre tintas. Se ejecuta con dos
pipelines idénticos (CPU `cv::Mat` y GPU `cv::UMat` / OpenCL), en **escritorio** (con el video
como textura de un cubo 3D en VTK) y en **Android** (JNI + C++).

![Etapas del efecto](docs/etapas_efecto.png)
*Arriba: original, ecualizada (Y), bilateral. Abajo: tono limpio (kernel propio), contorno, resultado final.*

```bash
git clone https://github.com/JSAYALAZ/vision-computador-proyecto-final.git
cd vision-computador-proyecto-final
```

Resultados medidos en escritorio: [docs/informe/RESULTADOS.md](docs/informe/RESULTADOS.md).

---

## 1. Estructura

```
vision-computador-proyecto-final/
├── common/
│   ├── serigrafia_effect.hpp ← EL EFECTO (compartido escritorio + Android)
│   └── sys_metrics.hpp       ← RAM y %CPU del proceso (Linux/Android/Windows/macOS)
├── desktop/
│   ├── main.cpp              ← cámara, trackbars, benchmark, cubo VTK (cv::viz)
│   └── CMakeLists.txt
├── android/                  ← proyecto Android Studio (Java UI + C++ por JNI)
│   ├── settings.gradle, build.gradle, gradle.properties, gradlew
│   └── app/src/main/{AndroidManifest.xml, cpp/, java/, res/}
├── tools/
│   ├── plot_benchmark.py     ← gráficas para el informe a partir de los CSV
│   └── prototipo_efecto.py   ← el mismo efecto en Python (para explicar/afinar)
└── docs/
    ├── astronauta.png        ← imagen de prueba
    ├── etapas_efecto.png     ← etapas intermedias (la genera prototipo_efecto.py)
    └── informe/              ← RESULTADOS.md, capturas, datos, ejemplos y gráficas
```

Las carpetas `build/`, `.gradle/` y `.cxx/`, la configuración del IDE y `local.properties` se
generan en cada PC y no se versionan (ver `.gitignore`).

---

## 2. Requisitos y compilación — ESCRITORIO

Se necesita OpenCV **4.x compilado con OpenCL y con el módulo `viz`** (está en *opencv_contrib*
y requiere VTK). Los paquetes de `pip` y la mayoría de paquetes del sistema **no** traen `viz`.

### Linux (Ubuntu/Debian) — recomendado
```bash
sudo apt install build-essential cmake git libvtk9-dev libgtk-3-dev \
                 ocl-icd-opencl-dev opencl-headers clinfo
# Drivers OpenCL según GPU: intel-opencl-icd | nvidia-driver-XXX | mesa-opencl-icd (AMD)
clinfo | head            # debe listar al menos una plataforma

git clone -b 4.10.0 https://github.com/opencv/opencv.git
git clone -b 4.10.0 https://github.com/opencv/opencv_contrib.git
cmake -S opencv -B opencv/build -DCMAKE_BUILD_TYPE=Release \
      -DOPENCV_EXTRA_MODULES_PATH=../opencv_contrib/modules \
      -DWITH_OPENCL=ON -DWITH_VTK=ON -DBUILD_opencv_viz=ON \
      -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF
cmake --build opencv/build -j$(nproc)
sudo cmake --install opencv/build
```
Verificación: en la salida de `cmake` deben aparecer **`OpenCL: YES`** y **`viz`** en *To be built*.

### Windows
Instalar VTK (compilado con CMake o vcpkg: `vcpkg install vtk opencv4[contrib,vtk]`) y los
drivers de la GPU (traen OpenCL). Luego `cmake -DOpenCV_DIR=...` igual que abajo.

### Compilar y ejecutar, paso a paso
Todos los comandos parten de la carpeta raíz del repositorio.

```bash
# 1. Configurar (solo la primera vez)
cmake -S desktop -B desktop/build -DCMAKE_BUILD_TYPE=Release   # opcional: -DOpenCV_DIR=/ruta/opencv/build

# 2. Compilar (repetir si cambian el código)
cmake --build desktop/build -j

# 3. Ejecutar
cd desktop/build
./serigrafia_desktop                   # cámara 0
./serigrafia_desktop 1                 # cámara 1
./serigrafia_desktop /ruta/video.mp4   # archivo de video (se repite al terminar)
```

- Si `cmake` se queja de que el caché es de otra carpeta, borren `desktop/build/CMakeCache.txt`
  y `desktop/build/CMakeFiles/`, y repitan el paso 1.
- No acepta imágenes sueltas (`.png`, `.jpg`): se cierra tras el primer frame.
- Los CSV se escriben en la carpeta desde la que se ejecuta. `benchmark_live.csv` **se sobrescribe
  en cada ejecución** y `benchmark_sweep.csv` cada vez que se pulsa `b`: copien los que vayan a
  usar en el informe.

Si hay varias plataformas OpenCL (p. ej. NVIDIA + PoCL), la app elige el driver del fabricante.
Para forzar un dispositivo: `OPENCV_OPENCL_DEVICE=NVIDIA:GPU: ./serigrafia_desktop`.

### Controles (escritorio)

**Teclas.** Hagan clic primero en una de las dos ventanas; no funcionan desde la terminal.

| Tecla | Ventana | Qué hace |
|---|---|---|
| `m` | cualquiera | cambia de modo: Ambos → CPU → GPU → Ambos (arranca en Ambos) |
| `a` | cualquiera | rotación automática del cubo on/off |
| `b` | cualquiera | **benchmark automático**: barre k = 3…59 y guarda `benchmark_sweep.csv`; esperar a que termine |
| `f` | cualquiera | invierte la textura si aparece al revés |
| `ESC` | Controles | salir |
| `q` o `e` | Serigrafia 3D | salir |

**Mouse (ventana 3D):** arrastrar con el botón izquierdo rota, `Shift` + arrastrar desplaza y
la rueda acerca o aleja.

**Teclas que conviene evitar en la ventana 3D.** Las define `cv::viz`, no este programa: `k`
(exporta la escena a archivo), `j` (guarda una captura), `p` y `w` (cubo como puntos o malla; `s`
restaura la superficie), `o` (proyección paralela), `F5` (modo vuelo). `h` imprime la ayuda de `viz`.

**Trackbars (ventana Controles):**

| Trackbar | Qué hace |
|---|---|
| **Kernel propio k** | tamaño del kernel de difusión de tinta (3→61). Es el que "satura" la carga: costo O(k²) |
| **Bilateral d** | ventana del filtro bilateral (1→31), también O(d²) |
| **Umbral bordes** | umbral sobre \|Laplaciano\| (1→150): más alto = menos contornos |
| **Niveles color** | número de tintas de la paleta (2→8) |
| **Morfologia** | grosor del contorno (1→9) |
| **Etapa** | etapa de la cara frontal del cubo: 0 Original, 1 Ecualizada, 2 Bilateral, 3 Contorno, 4 Difusión, 5 Posterizada, 6 Final |

Kernel, Bilateral y Morfologia usan valores impares; los pares se ajustan solos.

El cubo muestra 6 caras: frente = etapa elegida, atrás = original, izquierda = contorno,
derecha = posterizada, arriba = tono limpio (kernel propio), abajo = ecualizada. Las métricas
salen en el HUD 3D y en la ventana "Controles"; además cada frame se guarda en `benchmark_live.csv`.

**Demostrar consumo de GPU en vivo:** `nvidia-smi -l 1`, `sudo intel_gpu_top` o `radeontop`
(Linux); Administrador de tareas → Rendimiento → GPU (Windows); Monitor de Actividad → Ventana →
Historial de GPU (Mac M1). Cambien con `m` entre CPU y GPU y muestren cómo sube la GPU.

---

## 3. Compilación y ejecución — ANDROID

Paquete (`namespace` y `applicationId`): **`ec.edu.ups.serigrafia`** · Actividad: `.MainActivity` ·
Librería nativa: `libserigrafia.so` · Nombre en el celular: **Serigrafia OpenCL**.
Requiere Android 7.0 (API 24) o superior y procesador `arm64-v8a`.

### 3.1 Preparar la PC (una sola vez)
1. En Android Studio instalar **NDK** y **CMake 3.22.1** (SDK Manager → SDK Tools) y ajustar
   `ndkVersion` en `app/build.gradle` a la versión instalada (actual: `27.1.12297006`).
2. Compilar **OpenCV 4.10 para Android con OpenCL**. El SDK descargable de opencv.org viene
   **sin OpenCL**: con él, el modo GPU siempre corre en CPU. Con JDK 17 y las
   herramientas del paso 1 (comandos para Linux):
   ```bash
   mkdir ~/opencv-android-build && cd ~/opencv-android-build
   git clone -b 4.10.0 --depth 1 https://github.com/opencv/opencv.git
   # API 24, solo arm64-v8a y versiones de Gradle compatibles con JDK 17
   sed -e "s/LEVEL', 32/LEVEL', 24/" -e "s/_SDK_VERSION', 32/_SDK_VERSION', 34/" \
       -e "s/'7.3.1'/'8.5.2'/; s/'7.5.1'/'8.7'/; s/'1.8.20'/'1.9.24'/" \
       -e '/armeabi-v7a\|x86/d' opencv/platforms/android/ndk-25.config.py > serigrafia.config.py
   mkdir -p build gradle-home
   echo kotlin.jvm.target.validation.mode=warning > gradle-home/gradle.properties
   echo android.defaults.buildfeatures.buildconfig=true >> gradle-home/gradle.properties
   GRADLE_USER_HOME=$PWD/gradle-home ANDROID_HOME=~/Android/Sdk \
   python3 opencv/platforms/android/build_sdk.py --opencl --no_samples_build \
       --use_android_buildtools --no_ccache --disable PROTOBUF --disable ADE \
       --sdk_path ~/Android/Sdk --ndk_path ~/Android/Sdk/ndk/27.1.12297006 \
       --modules_list core,imgproc,imgcodecs,videoio,calib3d,features2d,flann,video,java \
       --config $PWD/serigrafia.config.py $PWD/build $PWD/opencv
   cp -a build/OpenCV-android-sdk ~/OpenCV-android-sdk-opencl
   grep "HAVE_OPENCL$" ~/OpenCV-android-sdk-opencl/sdk/native/jni/include/opencv2/cvconfig.h
   ```
   El último comando debe mostrar `#define HAVE_OPENCL`. Después se puede borrar
   `~/opencv-android-build`, pero no `~/OpenCV-android-sdk-opencl`: la app lo necesita para compilar.
3. En `android/gradle.properties` poner la ruta: `opencvsdk=/ruta/OpenCV-android-sdk-opencl`.
   No quitar `kotlin.jvm.target.validation.mode=warning`: sin esa línea, el módulo `:opencv` no
   compila (Java 1.8 contra Kotlin 17).
4. Si compilan por terminal, crear `android/local.properties` con la ruta del SDK de Android
   (Android Studio lo genera solo al abrir el proyecto): `sdk.dir=/home/usuario/Android/Sdk`.

### 3.2 Preparar el celular (una sola vez)
1. Ajustes → Acerca del teléfono → tocar 7 veces el número de compilación (en Xiaomi, la versión
   de MIUI/HyperOS).
2. En Opciones de desarrollador activar **Depuración USB** y, en Xiaomi, también **Instalar vía USB**.
3. Conectar por USB y aceptar la depuración.

### 3.3 Opción A: Android Studio
1. *File → Open* → carpeta `android/` y esperar el *Gradle Sync*.
2. Elegir **app** y el celular en la barra superior, y pulsar **Run** (`Shift+F10`).
3. Tocar **Instalar** en el celular y aceptar el permiso de **cámara**.

### 3.4 Opción B: terminal
Requiere JDK 17 y `adb` en el PATH (en Linux suele estar en `~/Android/Sdk/platform-tools/`), y
`gradlew` en `android/`. Desde la raíz del proyecto:
```bash
cd android
adb devices                          # 1. el celular debe aparecer como "device"
./gradlew assembleDebug              # 2. compilar el APK
adb install -r app/build/outputs/apk/debug/app-debug.apk        # 3. instalar (aceptar en el celular)
adb shell am start -n ec.edu.ups.serigrafia/.MainActivity       # 4. abrir
```
Otros comandos útiles:
```bash
adb shell am force-stop ec.edu.ups.serigrafia   # cerrar la app
adb uninstall ec.edu.ups.serigrafia             # desinstalar
adb logcat -s Serigrafia                        # ver qué OpenCL detectó al arrancar
```

Para no usar cable, copien `app-debug.apk` al celular, ábranlo y permitan instalar apps de origen
desconocido.

| Problema | Solución |
|---|---|
| `INSTALL_FAILED_USER_RESTRICTED` | Se rechazó el aviso o falta *Instalar vía USB*: repetir y tocar **Instalar** |
| El celular sale `unauthorized` | Desbloquearlo y aceptar el aviso de depuración USB |
| `Activity class ... does not exist` | Nombre de paquete equivocado: usar `ec.edu.ups.serigrafia` |
| `Inconsistent JVM-target compatibility` | Falta `kotlin.jvm.target.validation.mode=warning` en `gradle.properties` |

### 3.5 Uso de la app

**Primero un "Hola mundo" JNI:** si es la primera vez, comenten el cuerpo de `nativeProcess`
y devuelvan el frame tal cual; cuando eso funcione, activen el efecto.

La app muestra **original | efecto** en pantalla dividida (switch), un selector de **etapa
intermedia**, selector de **modo CPU/GPU/Ambos**, SeekBars de kernel / bilateral / umbral /
niveles de color / morfología y el panel de **ms CPU, ms GPU, speedup, FPS, RAM, %CPU** y el
nombre del dispositivo OpenCL.

**OpenCL en el celular:** en el manifiesto se declara `<uses-native-library android:name="libOpenCL.so">`;
sin eso, desde Android 12 OpenCV no puede cargar el driver y el modo "GPU" corre en CPU. Si el
panel dice *"OpenCL NO disponible"*, revisen en orden: (1) que `opencvsdk` apunte al SDK compilado
con OpenCL (sección 3.1); (2) que el teléfono exponga OpenCL a las apps:
`adb shell grep -i opencl /vendor/etc/public.libraries.txt`. Si el teléfono no lo expone, prueben
con otro. Con ese mensaje, los "ms GPU" son en realidad CPU y no sirven para el benchmark.

Probado en un Xiaomi 23117RA68G con Android 16: el panel muestra `Mali-G57 MC2 r0p1 | ARM | CUs=2`.

Para la gráfica de Android: anoten los ms que muestra la app para k = 3, 7, 11, … 59 en un
`android_sweep.csv` con las columnas `kernel,bilateral_d,cpu_ms,gpu_ms,speedup,ram_mb`.

---

## 4. Gráficas e imagen de etapas para el informe
```bash
cd tools
python plot_benchmark.py --dir ../desktop/build --out ../docs/graficas
python prototipo_efecto.py            # regenera docs/etapas_efecto.png
```
`plot_benchmark.py` genera: tiempo vs tamaño de kernel (CPU vs GPU), speedup, FPS por modo, RAM
por modo, FPS en el tiempo y `resumen_por_modo.csv`. Cubre los 3 puntos del informe (FPS,
memoria, explicación). `prototipo_efecto.py` es una réplica 1:1 del header C++ (mismos
parámetros por defecto) y acepta otra imagen: `python prototipo_efecto.py foto.jpg`.

---

## 5. Arquitectura (base para el diagrama del informe — Figura 4)

```mermaid
flowchart LR
    CAM["Cámara / video<br/>BGR 640x480"] --> SEL{Modo}
    SEL -->|"cv::Mat"| CPU["Pipeline CPU<br/>RAM"]
    SEL -->|"copyTo → cv::UMat"| GPU["Pipeline OpenCL<br/>VRAM"]
    subgraph PIPE["Pipeline Serigrafía - mismo código plantilla"]
      YCC["YCrCb"] --> EQ["1 Ecualización parcial de Y"] --> BIL["2 Bilateral a color"]
      BIL --> G["3 Gris"] --> K["4 Kernel propio Hann<br/>filter2D"] --> CL["5 Mediana + apertura + cierre"]
      CL --> LV["6 LUT niveles"] --> LAP["7 Laplaciano + umbral"] --> MOR["8 Cierre + apertura + dilatación"]
      CL --> PAL["6 LUT paleta 3 canales"]
      PAL --> OUT["9 setTo tinta con máscara de contorno"]
      MOR --> OUT
    end
    CPU --> T1["chrono ms"]
    GPU --> F["ocl::finish"] --> T2["chrono ms"]
    OUT --> VTK["Escritorio: textura WImage3D<br/>en cubo cv::viz rotando"]
    OUT --> AND["Android: JNI → pantalla<br/>original | efecto"]
    T1 & T2 --> MET["HUD + CSV:<br/>ms, speedup, FPS, RAM, %CPU"]
```

**Decisión clave:** el pipeline es una plantilla `SerigrafiaPipeline<M>`. Con `M = cv::Mat`
corre en CPU; con `M = cv::UMat` OpenCV despacha a kernels OpenCL (T-API). Mismas operaciones
en el mismo orden ⇒ comparación CPU vs GPU justa, y el mismo header sirve en escritorio y Android.

---

## 6. Matemática del efecto (para el informe y la defensa)

| # | Etapa | Fórmula / idea | Por qué |
|---|---|---|---|
| 1 | **Ecualización parcial de Y** | sₖ = (L−1)·Σⱼ≤ₖ p(rⱼ);  Y' = α·eq(Y) + (1−α)·Y, α = 0.5 | Solo la luminancia (YCrCb) para no alterar el tono de los colores; parcial para no amplificar el ruido del sensor en zonas planas |
| 2 | **Bilateral a color** | w(p,q) = G_σs(‖p−q‖)·G_σr(‖I_p−I_q‖) | Aplana texturas sin mezclar colores en los bordes (el peso cae si los píxeles son de distinto color) |
| 3 | **Gris** | Y = 0.299R + 0.587G + 0.114B | El resto trabaja sobre el tono; el color lo pone la paleta |
| 4 | **Kernel propio** | ver abajo | "Difusión de tinta": simplifica las formas en manchas grandes antes de cuantizar |
| 5 | **Mediana + apertura + cierre (gris)** | mediana del vecindario; apertura = erosión→dilatación; cierre = dilatación→erosión | Mediana: quita puntos aislados; apertura: borra manchitas claras; cierre: borra manchitas oscuras ⇒ manchas limpias |
| 6 | **Posterización (LUT)** | nivel(v) = ⌊v·n/256⌋; color = paleta[round(nivel·7/(n−1))] | Reduce a n tintas planas; una LUT de 3 canales cuantiza y colorea en un solo paso |
| 7 | **Laplaciano + umbral** | ∇²I = ∂²I/∂x² + ∂²I/∂y²; borde si \|∇²I\| > umbral | Se aplica sobre las manchas **ya cuantizadas**: dentro de una mancha vale 0, solo responde en la frontera entre tintas ⇒ contorno limpio sin textura |
| 8 | **Morfología del contorno** | cierre 5×5 → apertura 3×3 → dilatación morphK | Cierre une trazos cortados, apertura quita puntos sueltos, dilatación engrosa la línea como tinta |
| 9 | **Pantalla de contorno** | out = poster; out[bordes] = tinta | Manipulación de píxeles con máscara: se "imprime" la tinta más oscura sobre el contorno |

### Ejemplo de posterización con n = 4
| Tono v | Nivel | LUT de niveles | Tinta |
|---|---|---|---|
| 0–63 | 0 | 0 | azul-negra |
| 64–127 | 1 | 85 | rojo |
| 128–191 | 2 | 170 | naranja |
| 192–255 | 3 | 255 | crema |

La paleta fija (8 tintas) está ordenada de oscuro a claro por luminancia, así la imagen se sigue
"leyendo" igual (lo oscuro sigue oscuro). Siempre se usan la más oscura y la más clara para
máximo contraste.

### Kernel propio: ventana de Hann circular (coseno alzado radial)
Para un kernel k×k con coordenadas centradas x, y ∈ [−c, c], c = (k−1)/2, R = c + 1:

- **r = √(x² + y²)**
- **K(x,y) = ½·(1 + cos(π·r/R))** si r < R, 0 en otro caso; luego **K /= ΣK**

Ejemplo k = 3 (c = 1, R = 2): centro 1, lados 0.5, esquinas ≈ 0.197; ΣK ≈ 3.79 ⇒
```
[0.052 0.132 0.052]
[0.132 0.264 0.132]
[0.052 0.132 0.052]
```

Propiedades que deben saber explicar:
- **ΣK = 1** → conserva el brillo medio (es un pasa-bajos).
- **Isotrópico (soporte circular)**: difumina igual en todas las direcciones, como la tinta que
  se expande en el papel. Las esquinas del k×k valen ≈ 0.
- **Decae suave hasta 0** en el borde → evita el "anillado" de un filtro de caja (box) y las
  manchas quedan redondeadas.
- **Costo O(k²) por píxel** → por eso es el control para saturar el procesamiento
  (640×480 con k = 61 ≈ 1 140 millones de multiplicaciones por frame).
- Matiz para la defensa: con kernels grandes (≈ 11×11 o más), `cv::filter2D` en CPU puede usar
  internamente una convolución por **DFT** (teorema de convolución), así que el tiempo de CPU no
  crece exactamente como k². Lo que se observa en la gráfica es real; esta es la explicación.
- Matiz del Laplaciano: `cv::Laplacian(..., ksize=3)` usa el kernel [2 0 2; 0 −8 0; 2 0 2]
  (el clásico [0 1 0; 1 −4 1; 0 1 0] corresponde a ksize = 1).

### Por qué la GPU es más rápida (y cuándo no)
Cada píxel de salida de una convolución es independiente → paralelismo masivo (miles de hilos
en la GPU vs pocos núcleos en la CPU). Pero la GPU paga la **transferencia RAM→VRAM**
(`copyTo` al `UMat`) y la **compilación de los kernels OpenCL en el primer frame**. Con kernels
pequeños esa sobrecarga puede hacer que la GPU no gane; al crecer k la ganancia aumenta. Eso es
justamente lo que debe verse en la gráfica de speedup.

### Detalle clave de medición
`cv::UMat` es **asíncrono**: las operaciones se encolan en la GPU y la función retorna antes de
que terminen. Por eso `timeGpu()` llama a `cv::ocl::finish()` antes de detener `std::chrono`.
Sin eso medirían tiempos falsamente bajos. El tiempo de GPU incluye la subida RAM→VRAM. El
benchmark (`b`) hace 3 iteraciones de calentamiento y promedia 15 por cada k. Los números en
pantalla se suavizan con una media móvil exponencial: v = 0.1·nuevo + 0.9·v.

### Del 2D al 3D (VTK)
Cada cara del cubo es un `viz::WImage3D` (un plano con textura). Su pose global es
**P_global = P_cubo · P_cara**, donde P_cara = [R_cara | R_cara·(0,0,h)] coloca el plano a
distancia h = lado/2 del centro con la orientación de esa cara, y P_cubo es la rotación que
cambia en cada frame (vector de Rodrigues). Es una composición de transformaciones afines 3D.

---

## 7. Preguntas probables en la defensa (practíquenlas los dos)

1. *¿Por qué ecualizan solo Y y no B, G, R?* — Ecualizar cada canal por separado cambia el tono de los colores; Y es solo el brillo.
2. *¿Por qué la ecualización es parcial?* — Con α = 1 el ruido del sensor en zonas planas se amplifica y aparece como grano.
3. *¿Por qué el bilateral y no un gaussiano?* — Preserva bordes por el término de rango G_σr.
4. *Expliquen su kernel.* — Sección 6: Hann circular, ΣK = 1, isotrópico, sin anillado, O(k²).
5. *¿Por qué el Laplaciano va sobre la imagen posterizada y no sobre la foto?* — Dentro de una mancha la 2ª derivada es 0; solo responde en la frontera entre tintas ⇒ contorno limpio.
6. *¿Diferencia entre apertura y cierre?* — Apertura (erosión→dilatación) elimina objetos claros menores que el elemento estructurante; cierre (dilatación→erosión) rellena huecos oscuros pequeños.
7. *¿Qué es una LUT y por qué es rápida?* — Tabla precalculada de 256 entradas: cada píxel solo hace una búsqueda, sin cálculos.
8. *¿Qué hace `ocl::finish()` y qué pasa si lo quitan?* — Sincroniza; sin él los ms de GPU salen falsos.
9. *¿Por qué la primera ejecución en GPU es lenta?* — Compilación JIT de los kernels OpenCL.
10. *¿Diferencia entre `cv::Mat` y `cv::UMat`?* — Mat vive en RAM y procesa la CPU; UMat puede vivir en memoria del dispositivo OpenCL y OpenCV despacha a kernels OpenCL de forma transparente.
11. *¿Por qué los buffers son miembros de la clase?* — Evita reservar memoria cada frame (en GPU eso costaría mucho); `prepare()` solo recalcula kernel/LUT/elementos estructurantes si cambia un parámetro.
12. *¿Cómo calculan la RAM y el %CPU?* — RAM: `VmRSS` de `/proc/self/status` (Linux/Android), `GetProcessMemoryInfo` (Windows). %CPU: Δ tiempo de CPU del proceso / Δ tiempo real.
13. *¿Cómo se coloca cada cara del cubo?* — Composición de afines (sección 6).
14. *¿Cómo llega el frame de Java a C++?* — `getNativeObjAddr()` pasa el puntero del `cv::Mat`; en C++ se castea con `reinterpret_cast<cv::Mat*>`, sin copiar.

**Reparto sugerido** (para que ambos sepan todo, pero cada uno lidere algo):
- **Angélica:** efecto y matemática (`serigrafia_effect.hpp`, sección 6), gráficas e informe.
- **José:** escritorio + VTK (`main.cpp`), Android/JNI, benchmark y demo en vivo.
- **Ambos:** practicar las preguntas y el video en inglés. El factor de sustentación es individual.

---

## 8. Checklist contra la rúbrica

| Criterio | Dónde se cumple |
|---|---|
| Arquitectura multiplataforma (20%) | `desktop/` + `android/` comparten `common/serigrafia_effect.hpp`; OpenCL en ambos |
| Calidad y diseño del efecto (25%) | Filtros de clase (ecualización, bilateral, mediana, Laplaciano, morfología) + kernel propio con `filter2D` + manipulación de píxeles (LUT de niveles y de paleta, máscara con `setTo`) |
| Benchmark OpenCL (25%) | `Mat` vs `UMat`, trackbars/SeekBars de kernel y bilateral, ms en pantalla, barrido `b` |
| Integración 3D VTK (30%) | cubo `WImage3D` rotando, interactivo con mouse; Android muestra original + efecto + etapas |
| Informe: FPS, memoria, matemática | `tools/plot_benchmark.py` + `tools/prototipo_efecto.py` + secciones 5–6 |

---

## 9. Uso de IA y código de terceros (inclúyanlo en el informe)

La guía exige citar el código generado con LLMs y entenderlo. Declaración sugerida:

> El código base de este proyecto fue generado con asistencia de **Claude (Anthropic)** a partir
> de la guía del proyecto integrador. Prompt principal: *"Resuelve la Parte I del proyecto
> integrador [guía adjunta]: efecto artístico propio con pipeline CPU (cv::Mat) y GPU (cv::UMat),
> app de escritorio con VTK y app Android con JNI"*. Los integrantes revisaron, compilaron,
> probaron y ajustaron el código, y pueden explicar cada línea.

Referencias útiles para citar:
- OpenCV Team, *OpenCV 4.x documentation: cv::UMat y Transparent API (T-API)*, https://docs.opencv.org/4.x/
- OpenCV Team, *opencv_contrib: módulo viz (3D Visualizer basado en VTK)*, https://github.com/opencv/opencv_contrib
- C. Tomasi y R. Manduchi, "Bilateral filtering for gray and color images," ICCV 1998.
- R. C. Gonzalez y R. E. Woods, *Digital Image Processing*, 4ª ed., Pearson, 2018 (ecualización, Laplaciano, morfología).
- F. J. Harris, "On the use of windows for harmonic analysis with the discrete Fourier transform," Proc. IEEE, 1978 (ventana de Hann).
- Imagen de prueba `docs/astronauta.png`: fotografía de la astronauta Eileen Collins (NASA, dominio público), incluida en scikit-image.
