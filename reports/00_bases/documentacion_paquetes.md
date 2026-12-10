# Documentación de los paquetes R `Splinets` (1.5.1) y `wavelets` (0.3-0.2)

Fuente: el código de las funciones (impreso con `Rscript` desde el namespace instalado en
`C:/Users/56jua/AppData/Local/R/win-library/4.6`), los `.Rd` del paquete y una verificación
numérica R contra Python (PyWavelets **1.8.0**, la versión instalada; no la 1.10). Los scripts de
verificación están en `C:\Users\56jua\AppData\Local\Temp\claude\s\337070838410\scratchpad\docs\`
(`splinets_py.py` es el port; `cmp.py`, `cmp3.py`, `cmp6.py` son las comparaciones).

Notación: `n+2` nudos `ξ_0 < … < ξ_{n+1}` (`n` interiores), grado `k` (por defecto 3), grilla
`τ_g = g/G`.

---

## Parte I — `Splinets`

Referencias del paquete: Liu, Nassar y Podgórski (2022), JCAM 414, 114444 (diagonalización diádica
y splinet); Podgórski (2021), arXiv 2102.00733 (representación por derivadas en los nudos);
Nassar y Podgórski (2023), arXiv 2302.07552 (splinets periódicos); Basna, Nassar y Podgórski,
R Journal 16(4), doi 10.32614/rj-2024-034.

### 0. Representación interna

Un objeto `Splinets` guarda cada spline como la matriz `der` de `(#nudos del soporte) × (k+1)`
con las derivadas `s^{(0)}, …, s^{(k)}` en cada nudo, y `supp` (índices de nudos del soporte; lista
vacía = soporte completo). En un tramo `[ξ_i, ξ_{i+1}]` el spline es el polinomio de Taylor

    S(t) = Σ_{l=0..k} s_{il} (t − ξ_i)^l / l!

La columna `k` (derivada discontinua) se guarda en forma "simétrica" alrededor del nudo central;
`sym2one()` la pasa a la forma "por la derecha" que usan los cálculos. Todo es exacto
(polinomios), no hay discretización.

### 1. B-splines (`type = "bs"`)

Código (`splinet1`): los soportes son

```r
supp = cbind(1:(n - k + 1), (1:(n - k + 1)) + k + 1)   # nudos i .. i+k+1
```

- **Nudos simples.** No hay nudos de borde repetidos: el constructor exige nudos estrictamente
  crecientes y, si hay empates, los ordena y los elimina (`initialize`: `sort(unique(knots))`).
  Pasar nudos con multiplicidad (estilo `fda`, p. ej. `c(0,0,0,0, …, 1,1,1,1)`) **falla**
  ("subíndice fuera de los límites"; verificado).
- **Número de funciones:** con `n+2` nudos y grado `k` salen **`n − k + 1`** B-splines, la
  B-spline `i` con soporte `[ξ_{i−1}, ξ_{i+k}]` (índices R 1-based `i..i+k+1`). Se requiere
  `n ≥ 2k − 1` (con `k = 3`, `n ≥ 5`; con `n ≤ 4` el código falla).
- **Recurrencia** (doc de `splinet`): `B_{l,k}(x) = (x−ξ_l)/(ξ_{l+k}−ξ_l) B_{l,k−1}(x) +
  (ξ_{l+1+k}−x)/(ξ_{l+1+k}−ξ_{l+1}) B_{l+1,k−1}(x)`, evaluada sobre las derivadas en los nudos.
  Con `norm = FALSE` son las B-splines usuales (las de `scipy.interpolate.BSpline.basis_element`
  con esos `k+2` nudos: coinciden a 1e-15). Con `norm = TRUE` se dividen por su norma L²
  (`a_i = 1/sqrt(gramian(…, norm_only=TRUE))`).
- **Condición de borde cero.** Sólo se usan las B-splines cuyo soporte completo cae en
  `[ξ_0, ξ_{n+1}]`. El espacio generado es

      { s spline de grado k en ξ : s^{(j)}(ξ_0) = s^{(j)}(ξ_{n+1}) = 0, j = 0..k−1 }

  de dimensión `(n + k + 1) − 2k = n − k + 1`: faltan las `k` B-splines de cada borde de la base
  "sujeta" (con nudos repetidos). Verificado: `max|f(0)| = max|f(1)| ≤ 1e-15` para todas las
  funciones de `bs`, `gsob`, `twob`, `spnt` no periódicas.
- **Consecuencia para las curvas.** Una curva que no vale cero en los bordes no se representa:
  con nudos en `[0, 1]` y la grilla `τ_g = g/G`, el punto `τ_G = 1 = ξ_{n+1}` tiene **fila nula**
  en Φ (se ajusta siempre a 0), y los extremos se deforman. Ejemplo (G = 24, `n = 11`, K = 9,
  MCO ponderado): la constante 1 y la recta `τ` se ajustan con error máximo 1.0 en `τ = 1` y
  ~0.12 aún en `[0.25, 0.75]`. Salidas: (a) `periodic = TRUE` (§3; impone continuidad
  `C^{k−1}` entre `τ = 0` y `τ = 1`); (b) **extender los nudos** `k` intervalos fuera del rango de
  la grilla (p. ej. `ξ` equiespaciados en `[−3h, 1 + 3h]`): la dimensión pasa a `n + k + 1` y la
  constante y la recta se reproducen (error 4e-14 con `n = 11`), pero la base es ortonormal en
  el intervalo extendido, no en `[0, 1]` (en la grilla deja de serlo; el MCO con `ΦᵀWΦ` lo absorbe);
  (c) restar a cada curva una función de borde fija antes de proyectar. Ninguna de estas
  opciones es la configuración por defecto del paquete.

### 2. Ortogonalizaciones: `gsob`, `twob`, `spnt`

Pasos comunes (`splinet1`):

1. B-splines `B_i`, `i = 1..m`, `m = n − k + 1`, y su normalización `B̃_i = a_i B_i`,
   `a_i = ‖B_i‖^{-1}`.
2. Gram **exacto** en L² continuo de `[ξ_0, ξ_{n+1}]`, `H_{ij} = ⟨B̃_i, B̃_j⟩`, calculado con
   `bandmatrix()` → `inner_engine()` → `inner_single()` sobre la representación de Taylor:
   en cada tramo de largo `Δ`,
   `∫_0^Δ p_1 p_2 = Σ_{a,b} s_{1a} s_{2b} Δ^{a+b+1} / (a! b! (a+b+1))`
   (en el código: `FF[, l+1] = sqrt(Δ) Δ^l / l!`, una convolución y `D = 1/(1:(2k+1))`).
   `bandmatrix` sólo llena `|i − j| ≤ k` (más el bloque final `k × k`); en el caso no periódico
   eso es exactamente el Gram completo (diferencia 2e-16).
3. Una matriz `P` (`m × m`) y la base `os = lincomb(so, t(P))`, es decir

       φ_j = Σ_i P_{ij} B̃_i      ⇔      Φ(x) = B(x) · diag(a) · P

   Las funciones salen **en el orden de las B-splines** (columna `j` ↔ posición `j`), no por nivel.

**`gsob` (Gram–Schmidt, `grscho(diag(m), H)`)**: Gram–Schmidt clásico de izquierda a derecha en
el orden de las B-splines, con normalización `‖φ_j‖ = 1` y signo positivo del coeficiente
diagonal. Es exactamente `P = R^{-1}` con `H = RᵀR` (Cholesky superior; diferencia 7e-16).
Soportes `[ξ_0, ξ_{j+k}]`: crecen hacia la derecha (asimétrico).

**`twob` (bilateral, `sgrscho(diag(m), H)`)**: con `np = ⌊m/2⌋`,

- `BL` = Gram–Schmidt en el orden intercalado `1, m, 2, m−1, …, np, m−np+1` y al final el
  central `np+1`; `BR` = Gram–Schmidt en el orden `m, 1, m−1, 2, …`.
- La función central (si `m` es impar) es la última de `BL` (ortogonalizada contra todas).
- Para cada par `(i, m−i+1)`, `i = 1..np`, se toma `X = (BL_{2i−1}, BR_{2i−1})` (la `i`-ésima
  ortogonalizada desde la izquierda y la `(m−i+1)`-ésima desde la derecha, ambas ortogonales a
  los pares anteriores), `h = ⟨X_1, X_2⟩`, y se ortonormaliza **simétricamente** (`symo`):
  `X (I + hJ)^{-1/2}` con `a_1 = (1/√(1+h) + 1/√(1−h))/2`, `a_2 = (1/√(1+h) − 1/√(1−h))/2`.

  Resultado: soportes `[ξ_0, ξ_{j+k}]` en la mitad izquierda, `[ξ_{j−1}, ξ_{n+1}]` en la derecha
  y soporte completo en el centro (con `n = 11`: `[0,4] [0,5] [0,6] [0,12]×3 [6,12] [7,12] [8,12]`).

**`spnt` (splinet diádico, `dyadiag(H, k, equid)`)**: algoritmo de Liu, Nassar y Podgórski (2022).

- Las `m` funciones se agrupan en `k`-uplas consecutivas; caso **totalmente diádico** si
  `m = k(2^N − 1)`, i.e. `n = k·2^N − 1` nudos interiores (con `k = 3`: `n = 5, 11, 23, 47, …`).
- `dyadicsplinet`: mientras queden más de `k` funciones, `dyadic_engine` (i) ortonormaliza
  simétricamente (`sgrscho`) cada `k`-upla impar (1ª, 3ª, …); (ii) a cada `k`-upla par le resta
  su proyección sobre sus dos vecinas impares ya ortonormalizadas (`A_L = −A_LL H_LC`,
  `A_R = −A_RR H_RC`); (iii) se queda con las `k`-uplas pares y repite con el Gram actualizado.
  Al final ortonormaliza simétricamente la última `k`-upla (la central). Niveles: la `k`-upla
  central es el nivel 1 (soporte completo); cada nivel siguiente tiene el doble de `k`-uplas y la
  mitad de soporte (`net_structure`, `seq2dyad`). Con `n = 11`:
  soportes `[0,6]×3 [0,12]×3 [6,12]×3` (niveles 2, 1, 2).
- Normalización `‖φ_j‖ = 1`; los signos quedan fijados por el algoritmo (no hay paso de
  "fijar signo"); el port en Python los reproduce idénticos.
- Si los nudos son equiespaciados y el caso es diádico, R usa el atajo Toeplitz (copia los
  bloques de la primera `k`-upla); es matemáticamente idéntico a la versión general (el port sin
  atajo coincide a 1e-14).
- **Caso no diádico** (`n ≠ k·2^N − 1`): se toma `N = ⌈log2((n+1)/k)⌉`,
  `n_aug = k(2^N − 1)`, se rellena `H` con una identidad (`n_U = ⌊(n_aug − m)/2⌋` filas/columnas
  arriba, `n_D` = el resto abajo), se corre el algoritmo diádico y se recorta `P` a las filas y
  columnas reales. La base sigue siendo ortonormal (|G − I| ≤ 1e-14), pero pierde la simetría
  de la red (con `n = 20`: soportes `[0,5] [1,5] [0,11]×3 …`) y el tipo queda `"spnt"` en vez de
  `"dspnt"`.

Ortonormalidad verificada en el Gram exacto y en un Gram numérico de 20001 puntos: |G − I| ≤ 1e-13
en los tres tipos no periódicos.

### 3. `periodic = TRUE` (`splinet2`)

- Los mismos `n+2` nudos en `[ξ_0, ξ_{n+1}]` con `ξ_0 ≡ ξ_{n+1}` (circunferencia de `n+1`
  tramos). Se agregan nudos virtuales con `extraknots(ξ, k)`: `k` a cada lado de `ξ_{n+1}`, usando
  los primeros incrementos `Δ_1..Δ_k` hacia la derecha y los últimos `Δ_n..Δ_{n−k+1}` hacia la
  izquierda.
- **Número de funciones: `n + 1`** = las `n − k + 1` B-splines regulares (en el mismo orden) más
  `k` B-splines **envolventes**, construidas sobre los nudos virtuales y partidas en dos tramos:
  soportes `[ξ_0, ξ_i] ∪ [ξ_{n−k+1+i}, ξ_{n+1}]`, `i = 1..k` (verificado con `n = 11`:
  `[0,1]+[9,12]`, `[0,2]+[10,12]`, `[0,3]+[11,12]`). Las B-splines periódicas suman 1 y valen
  lo mismo en `τ = 0` y `τ = 1`.
- `gsob` periódico: **no es ortonormal** (|G − I| ≈ 0.55 en el Gram exacto, para todo `n`
  probado). Causa: `bandmatrix` sólo llena la banda `|i − j| ≤ k` y el bloque final, así que
  omite el solapamiento de las envolventes (últimas columnas) con las primeras B-splines. No
  usarlo.
- `twob` y `spnt` periódicos (ortonormales, |G − I| ≤ 1e-14):
  1. las primeras `n − k + 1` funciones son **exactamente** el `twob`/`spnt` no periódico sobre
     los mismos nudos (diferencia 0.0): siguen valiendo 0 en los bordes;
  2. las `k` envolventes se reemplazan por `s_i = E_i − Σ_j ⟨E_i, φ_j⟩ φ_j` (residuo tras
     proyectar sobre las regulares ya ortonormales) y se ortonormalizan simétricamente
     (`dyadicsplinet(diag(k), H_s, k)` = `sgrscho(H_s)`). Por eso estas `k` funciones son
     **idénticas** en `twob` y `spnt` (diferencia 1e-14) y tienen soporte completo `[ξ_0, ξ_{n+1}]`:
     el borde periódico lo cargan `k` funciones globales.
- Mínimos: `spnt` periódico requiere `n ≥ 6` y `twob` `n ≥ 7` (con `k = 3`; con menos, error).
- El rótulo `type` (`"dspn"`/`"spnt"`) se calcula con `aug_bound(n+1, k)` y no coincide con la
  diadicidad de la red regular; es sólo cosmético.

### 4. Evaluación y proyección

- **`evspline(object, sID = NULL, x)`** devuelve `cbind(x, valores)` (descartar la primera
  columna). Evalúa el polinomio de Taylor del tramo que contiene `x`
  (`findInterval(…, all.inside = TRUE)`: en un nudo interior usa el tramo de la derecha; en el
  último nudo, el último tramo). Exacto. Exige `x` dentro del rango de los nudos (si no, `stop`).
- **`project(fdsp, knots, degree, periodic, basis, type)`** con datos discretos
  (`fdsp = cbind(x, Y)`): **no usa trapecios ni MCO**. Trata cada columna de `Y` como función
  **escalonada** `y_i` en `[x_i, x_{i+1})`, con el último escalón hasta el último nudo, y calcula
  productos internos exactos con la base usando la primitiva de cada función (`integra`, `innerdb`):

      coef_j = Σ_i y_i [Φ_j^{int}(x_{i+1}) − Φ_j^{int}(x_i)],   x_{G+1} = ξ_{n+1}

  Para una base ortonormal es la proyección L² de esa función escalonada. Verificado a 2e-15
  (G = 24, `gsob`/`spnt`, periódica y no). Con `τ_g = g/G` y nudos en `[0, 1]`: el tramo `[0, τ_1)`
  no lleva dato y `y_G` (en `τ_G = 1`) tiene peso cero. Si los datos salen del rango de los nudos
  se descartan con aviso. Con `type = "bs"` devuelve coeficientes sobre las B-splines no
  normalizadas (`A Pᵀ N`, vía la splinet). `periodic = TRUE` exige `x` y nudos en `[0, 1]`.
  **Para el estudio de bases no usar `project`**: el contrato ajusta por MCO ponderado con la
  Φ evaluada en la grilla.

### Receta de réplica en Python — Splinets

Port literal verificado contra R en G = 24 (`n` = 8, 11, 20) y G = 288 (`n` = 23, 30, 47),
`k = 3`, nudos equiespaciados en `[0, 1]`, periódico y no, tipos `bs`, `bs` normalizada, `gsob`,
`twob`, `spnt`: **max |Φ_R − Φ_Py| ≤ 8.5e-14** en `τ_g = g/G` (archivo completo:
`…\scratchpad\docs\splinets_py.py`). No se probó con nudos no equiespaciados.

1. `B(x)` (G × m): B-splines `scipy.interpolate.BSpline.basis_element(ξ[i:i+k+2],
   extrapolate=False)` con `nan → 0`, `i = 0..n−k`. Periódico: agregar las `k` envolventes sobre
   los nudos de `extraknots`, evaluadas como `b(x) + b(x + (ξ_{n+1} − ξ_0))`.
2. `Hf` = Gram exacto: Gauss–Legendre de `k+2` nodos por tramo entre nudos consecutivos (exacto
   para grado `2k`). `a = 1/sqrt(diag(Hf))`, `Hn = Hf ∘ a aᵀ`.
3. `P` según el tipo, **con `banda(Hn, k)`** (réplica de `bandmatrix`, incluido su defecto
   periódico si se quiere reproducir `gsob` periódico):
   - `gsob`: `grscho(I, banda(Hn))` (= `inv(cholesky(Hn).T)` en el caso no periódico);
   - `twob`: `sgrscho(I, banda(Hn))`;
   - `spnt`: `dyadiag(banda(Hn), k)` (con relleno identidad si no es diádico);
   - periódico `twob`/`spnt`: lo anterior sobre las `m` regulares; envolventes
     `S = E_w − C Cᵀ Hn E_w` (`C` = coeficientes de las regulares, Gram **completo** `Hn`),
     `P_w = sgrscho(Sᵀ Hn S)`, y `P = [C, S P_w]`.
4. `Φ(x) = B(x) · diag(a) · P`.

Núcleo del port (las demás funciones son traducción directa, índices 0-based):

```python
def grscho(A, H):                      # Gram-Schmidt de Splinets
    A, H = A.copy(), H.copy(); nb = H.shape[0]; B = A.copy()
    B[:, 0] = A[:, 0] / np.sqrt(H[0, 0])
    for i in range(nb - 1):
        r = slice(i + 1, nb)
        A[:, r] -= np.outer(A[:, i], H[i, r]) / H[i, i]
        H[r, r] -= np.outer(H[i, r], H[i, r]) / H[i, i]
        B[:, i + 1] = A[:, i + 1] / np.sqrt(H[i + 1, i + 1])
    return B

def sgrscho(A, H):                     # ortonormalización bilateral simétrica
    nb = H.shape[0]; p = nb // 2; I = np.eye(nb); B = I.copy()
    J = np.r_[2*np.arange(1, p+1) - 1, 2*np.arange(1, p+1)] - 1
    K = np.r_[np.arange(nb, nb - p, -1), np.arange(1, p+1)] - 1
    BR = np.zeros((nb, 2*p)); HR = np.zeros((2*p, 2*p))
    BR[:, J] = I[:, K]; HR[np.ix_(J, J)] = H[np.ix_(K, K)]
    J = np.r_[J, nb - 1]
    K = np.r_[np.arange(1, p+1), np.arange(nb, nb - p, -1), p + 1] - 1
    BL = np.zeros((nb, nb)); HL = np.zeros((nb, nb))
    BL[:, J] = I[:, K]; HL[np.ix_(J, J)] = H[np.ix_(K, K)]   # índice repetido: gana el último, como en R
    BL, BR = grscho(BL, HL), grscho(BR, HR)
    B[:, p] = BL[:, nb - 1]
    for i in range(1, p + 1):
        X = np.column_stack([BL[:, 2*i - 2], BR[:, 2*i - 2]]); h = X[:, 0] @ H @ X[:, 1]
        a1 = (1/np.sqrt(1+h) + 1/np.sqrt(1-h)) / 2; a2 = (1/np.sqrt(1+h) - 1/np.sqrt(1-h)) / 2
        B[:, [i - 1, nb - i]] = np.column_stack([a1*X[:, 0] + a2*X[:, 1], a2*X[:, 0] + a1*X[:, 1]])
    return B if A is None else A @ B

def dyadiag(H, k):                     # splinet: relleno identidad si no es diádico
    m = H.shape[0]; n = m + k - 1; N = np.log2((n + 1) / k)
    if N != np.floor(N):
        N = int(np.ceil(N)); na = k * (2**N - 1); nU = (na - m) // 2; nD = na - m - nU
        Ha = np.eye(na); Ha[nU:na-nD, nU:na-nD] = H
        return dyadicsplinet(np.eye(na), Ha, k)[nU:na-nD, nU:na-nD]
    return dyadicsplinet(np.eye(m), H, k)
```

`dyadicsplinet` y `dyadic_engine` (k-uplas = columnas de `arange(d).reshape(k, -1, order="F")`)
están en `splinets_py.py`; son la traducción de las funciones de R mostradas en §2.

---

## Parte II — `wavelets`

La documentación del paquete remite a Percival y Walden (2000) para la convención de filtros y
el algoritmo piramidal (no verificada por el proyecto; no citar sin verificar). Base teórica ya
verificada: Daubechies (1988, 1993), Mallat (1989).

### 5. Filtros (`wt.filter`)

Convención (doc: "h y g siguen a Percival y Walden; en otros textos es al revés"):
`g` = filtro de escala (pasa bajos), `h` = filtro wavelet (pasa altos), con

```r
h <- wt.filter.qmf(g, inverse = TRUE)   # h_l = (-1)^l g_{L-1-l},  l = 0..L-1
```

Los `g` están **escritos a mano con 15 cifras** en el código (no se calculan). Valores exactos
(`%.17g` de lo que usa R):

| R | L | g_0 … g_{L−1} |
|---|---|---|
| `haar` (= `d2`) | 2 | 0.7071067811865474, 0.7071067811865474 |
| `d4` | 4 | 0.4829629131445341, 0.8365163037378077, 0.2241438680420133, −0.1294095225512602 |
| `d6` | 6 | 0.3326705529500826, 0.8068915093110927, 0.4598775021184914, −0.1350110200102546, −0.0854412738820267, 0.0352262918857096 |
| `d8` | 8 | 0.2303778133074431, 0.7148465705484058, 0.6308807679358787, −0.0279837694166834, −0.1870348117179132, 0.0308413818353661, 0.0328830116666778, −0.0105974017850021 |
| `la8` | 8 | −0.0757657147893407, −0.0296355276459541, 0.4976186676324578, 0.8037387518052161, 0.2978577956055422, −0.0992195435769353, −0.0126039672622612, 0.0322231006040712 |
| `c6` | 6 | −0.0156557285289848, −0.0727326213410511, 0.3848648565381134, 0.8525720416423899, 0.337897670951159, −0.0727322757411889 |

Equivalencia con PyWavelets (máxima diferencia de coeficientes):

| R | pywt | relación | dif. |
|---|---|---|---|
| `haar` | `haar`/`db1` | `g = rec_lo`, `h = rec_hi` | 2e-16 |
| `d4`, `d6`, `d8`, `d10` | `db2`, `db3`, `db4`, `db5` | `g = rec_lo`, `h = rec_hi` (= `dec_*` invertidos) | 2e-16, 2e-16, **6e-12**, 4e-16 |
| `la8`, `la10`, `la12` | `sym4`, `sym5`, `sym6` | `la8`, `la12`: `g = dec_lo`, `h = −dec_hi`; `la10`: `g = rec_lo`, `h = rec_hi` | 7e-13, 1e-12, 1e-12 |
| `c6`, `c12` | `coif1`, `coif2` | `g = dec_lo`, `h = −dec_hi` | **3.4e-7**, 5e-12 |

Es decir, `d*` son los Daubechies en el orden de `rec_lo`; `la8`/`c6` vienen en el orden
invertido (el de `dec_lo` de pywt) y con el signo de `h` cambiado. **`c6` no es exactamente
`coif1`**: su último coeficiente (−0.0727322757… contra −0.0727326195…) parece una errata; el filtro
de R no es ortogonal a desplazamientos pares (Σ g_l g_{l+2m} ≈ 3e-7), así que la DWT `c6` de R
conserva la energía sólo a ~5e-6. `d8` y `la8` difieren de pywt en 1e-12.

Trampa: si se pasa un vector numérico a `wt.filter`/`dwt`, R lo toma como **`h`** (wavelet), no
como `g`.

### 6. `dwt(X, filter, n.levels, boundary = "periodic")`

Algoritmo piramidal (C `dwt_forward`, idéntico a `dwt.forward` en R). Con `V_0 = X` y largo `M`
del nivel:

    W_{j,t} = Σ_{l=0}^{L−1} h_l V_{j−1, (2t + 1 − l) mod M}
    V_{j,t} = Σ_{l=0}^{L−1} g_l V_{j−1, (2t + 1 − l) mod M},   t = 0..M/2 − 1

- **Salida**: `d@W[[j]]` (largo `N/2^j`, `j = 1` el más fino), `d@V[[j]]` (todas las escalas);
  la base es `W1, …, WJ, VJ`. `n.boundary` informa los coeficientes afectados por el borde.
- **Nivel por defecto**: `J = ⌊log2((N − 1)/(L − 1) + 1)⌋`. Máximo permitido `log2(N)`.
  - N = 24: haar 4, d4 3, d6/d8/la8/c6 2.  N = 288: haar 8, d4 6, d6/d8/la8/c6 5.
- **Largos no múltiplos de 2^J**: no hay error. Si el largo de un nivel es impar, R **descarta la
  primera observación** (`Vj <- Vj[-1, ]`) y sigue. Se pierde información y la transformada deja
  de ser ortogonal/invertible: N = 24 con `haar` por defecto (J = 4, el nivel 3 tiene largo 3)
  devuelve 23 coeficientes en vez de 24 (12 + 6 + 3 + 1 + 1) y `idwt` reconstruye con error 0.85;
  N = 288 con `haar` (J = 8) o `d4` (J = 6) pierde 0.35 % y 0.44 % de la energía (|c|² − |x|²
  = −1.1 y −1.4 sobre |x|² = 317), con error de reconstrucción 0.29 y 0.48. **Usar `J ≤ v_2(N)`**: `J ≤ 3` para G = 24 (= 3·2^3) y `J ≤ 5` para
  G = 288 (= 9·2^5). Con esos J la transformada es ortogonal (|c|² − |x|² ≤ 2e-11, salvo `c6`).
- **`idwt` redondea a 5 decimales** (`X <- round(Vj, 5)` en el código): reconstruye con error
  ~5e-6. No construir Φ con `idwt` de vectores unitarios.
- `align()` sólo rota circularmente cada `W_j`, `V_j` según `wt.filter.shift` (fase aproximada
  de Percival y Walden); `dwt` devuelve los coeficientes sin alinear (`aligned = FALSE`).

Verificación numérica (vectores aleatorios de largo 24 y 288; haar, d4, d6, d8, la8, c6; J por
defecto y J = 3/5):

| Python | máx. dif. con R |
|---|---|
| port numpy de la pirámide (abajo), cualquier J, incluso con niveles impares | ≤ 2.2e-15 |
| `pywt.wavedec(x, 'db2'/'sym4'/…, mode='periodization')` con wavelets de pywt | no coincide (salvo haar, con signo opuesto en W) |
| `wavedec` con los filtros de R como `dec_lo/dec_hi` | coincide sólo W1 cuando L/2 es impar (d6, c6); falla en d4, d8, la8 |
| **`pywt.dwt` nivel a nivel sobre `np.roll(V, L//2 − 1)`**, filtros de R | ≤ 1.8e-15 |
| **`pywt.wavedec` de una vez con filtros rellenados `[0]*(L−2) + g`, `[0]*(L−2) + h`** | ≤ 1.8e-15 |

Motivo: pywt en `periodization` calcula `Σ_l f_l x[(2t + L/2 − l) mod M]` (fase `L/2`); R usa
fase 1. La pre-rotación `L/2 − 1` en cada nivel, o rellenar el filtro con `L − 2` ceros
(largo `2L − 2`, fase `L − 1` menos el relleno = 1), iguala las fases.

### Receta de réplica en Python — wavelets

```python
import numpy as np, pywt

def dwt_R(x, g, h, J):
    """wavelets::dwt(x, filter, n.levels=J, boundary='periodic'): devuelve [W1..WJ], VJ."""
    V = np.asarray(x, float); L = len(g); W = []
    for _ in range(J):
        if len(V) % 2: V = V[1:]                     # como R (evitar: usar J <= v2(N))
        M = len(V); idx = (2*np.arange(M//2)[:, None] + 1 - np.arange(L)[None, :]) % M
        W.append((V[idx] * h).sum(1)); V = (V[idx] * g).sum(1)
    return W, V

def wavelet_R(g, h):
    """Equivalente pywt: wavedec(x, wavelet_R(g, h), mode='periodization', level=J) == dwt de R."""
    z = np.zeros(len(g) - 2); gp, hp = np.r_[z, g], np.r_[z, h]
    return pywt.Wavelet("R", filter_bank=[gp, hp, gp[::-1], hp[::-1]])
# orden: wavedec -> [V_J, W_J, ..., W_1]; R -> W1..WJ, VJ
```

1. `g` = tabla del §5 (copiar los valores de R; no usar `pywt.Wavelet('coif1')` si se busca
   igualdad exacta con `c6`), `h_l = (−1)^l g_{L−1−l}`.
2. Matriz de análisis `A` (G × G): columna `m` = `np.r_[*W, V]` de `dwt_R(e_m, g, h, J)`, con
   `J ≤ v_2(G)`. Filas ordenadas `W1 (G/2), W2 (G/4), …, WJ, VJ (G/2^J)`.
3. `A` es ortogonal (salvo la precisión del filtro: 1e-15 haar/d4/d6, 1e-12 d8/la8, 1e-7 c6), así
   que la base sintetizadora es `Φ = Aᵀ` (columna = función base, mismo orden). No usar `idwt`
   de R (redondeo a 5 decimales). Con los pesos trapezoidales normalizados del contrato,
   `ΦᵀWΦ ≈ I/(G − 1)`: escalar `Φ` por `sqrt(G − 1)` para que `ΦᵀWΦ ≈ I` (exacto salvo los dos
   puntos de borde de peso 1/2).
4. Equivalente con pywt: `Φ = np.column_stack([pywt.waverec(c_m, wavelet_R(g, h),
   mode='periodization') …])` con `c_m` vectores unitarios en la lista de `wavedec` (verificado:
   |Φ_waverec − Aᵀ| ≤ 1e-16 en haar, la8 y c6 con G = 24, J = 3; |AAᵀ − I| = 2e-15 haar, 6e-13
   la8, 8e-7 c6).

---

## Resumen de trampas

| Paquete | Trampa | Qué hacer |
|---|---|---|
| Splinets | Sólo nudos simples; base con valor y derivadas `0..k−1` nulos en los bordes; fila nula en `τ = 1` si el último nudo es 1 | periódica, nudos extendidos o restar una función de borde |
| Splinets | `gsob` periódico no es ortonormal (`bandmatrix` trunca el Gram) | no usarlo; `twob`/`spnt` periódicos sí son ortonormales |
| Splinets | `twob`/`spnt` periódicos = no periódicos + `k` funciones de soporte completo | la localidad en el borde periódico es global |
| Splinets | `spnt` no diádico pierde la simetría de la red | preferir `n = k·2^N − 1` (k = 3: 5, 11, 23, 47) |
| Splinets | `project` integra la función escalonada, no MCO ni trapecio | ajustar por MCO con Φ evaluada (`evspline`) |
| wavelets | niveles con largo impar descartan la primera observación | `J ≤ 3` (G = 24), `J ≤ 5` (G = 288) |
| wavelets | `idwt` redondea a 5 decimales | Φ = Aᵀ desde la transformada directa |
| wavelets | `c6` ≠ `coif1` (3.4e-7), `la8`/`c6` invertidos y con `h` de signo opuesto respecto de pywt | copiar los filtros de R; fase con relleno `L − 2` |
