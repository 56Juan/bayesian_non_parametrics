# Splinets (Liu, Nassar y Podgorski; paquete Splinets): splines cubicos ortonormalizados.
#
# Borde: en Splinets el espacio no periodico tiene todas las derivadas nulas (hasta el grado) en
# los nudos extremos, asi que cada funcion vale 0 en el primer y ultimo nudo. Con los nudos en
# [tau_1, tau_G] (BaseSplinet(borde="cero") en Python) la reconstruccion cerca de tau_1 y tau_G
# falla ("cero"). Se extiende la red (BaseSplinet(borde="extendido"), el defecto en Python)
# `grado` pasos a cada lado ("extendida"): restringido a [tau_1, tau_G] el espacio coincide con el
# de los B-splines cubicos de nudos equiespaciados (BaseBSpline con el mismo K), K = n + 3.
# La red se arma en s = (tau - tau_1) / (tau_G - tau_1) para que la norma L2 de Splinets sea la
# de los pesos normalizados. La periodica usa el periodo de BaseFourier: s = (tau - tau_1) / P.

suppressPackageStartupMessages(library(Splinets))

# Red diadica: nudos interiores = 3 * 2^N - 1, es decir 3 * 2^N intervalos en el rango de nudos.
es_diadica <- function(n_intervalos) {
  r <- n_intervalos / 3
  r >= 1 && abs(log2(r) - round(log2(r))) < 1e-12
}

nudos_splinet <- function(tau, K, periodica, borde = "extendida", grado = 3) {
  G <- length(tau)
  if (periodica) {
    P <- (tau[G] - tau[1]) * G / (G - 1)
    s <- (tau - tau[1]) / P
    n <- K                                 # K funciones = K intervalos
    nudos <- (0:n) / n
    n_red <- n
  } else {
    s <- (tau - tau[1]) / (tau[G] - tau[1])
    if (borde == "extendida") {
      n <- K - grado                       # intervalos en [tau_1, tau_G]
      nudos <- (-grado:(n + grado)) / n
    } else {                               # "cero": red sobre [tau_1, tau_G], borde nulo
      n <- K + grado                       # n intervalos -> n - 3 funciones
      nudos <- (0:n) / n
    }
    n_red <- length(nudos) - 1
  }
  if (n < 1) stop("K demasiado chico para splinets")
  list(s = s, nudos = nudos, n_red = n_red, diadica = es_diadica(n_red))
}

base_splinet <- function(tau, K, tipo = "spnt", periodica = FALSE, borde = "extendida",
                         grado = 3) {
  nd <- nudos_splinet(tau, K, periodica, borde, grado)
  sp <- splinet(nd$nudos, degree = grado, type = tipo, periodic = periodica)
  E <- evspline(sp$os, x = nd$s)[, -1, drop = FALSE]
  if (ncol(E) != K) stop(sprintf("splinet dio %d funciones, se esperaban %d", ncol(E), K))
  colnames(E) <- sprintf("%s_%03d", tipo, seq_len(K))
  nota <- if (periodica && tipo == "gsob") "gsob periodica de Splinets no es ortonormal (banda)" else NULL
  list(Phi = E, paquete = "Splinets",
       hiper = list(tipo = tipo, periodica = periodica, grado = grado, borde = if (periodica) "periodica" else borde,
                    coordenada = if (periodica) "s = (tau - tau_1) / P, P = (tau_G - tau_1) G / (G - 1)"
                                 else "s = (tau - tau_1) / (tau_G - tau_1)",
                    nudos = nd$nudos, n_intervalos_red = nd$n_red, red_diadica = nd$diadica,
                    nota = nota))
}

# Splinets periodico falla con pocos intervalos (spnt hasta 6, twob hasta 7): esos K se omiten.
candidatos_splinet <- function(G, periodica) {
  if (G <= 24) return(4:G)
  if (periodica) sort(c(6, 12, 24, 48, 96, 192, 9, 18, 36, 72, 144, 288))
  else sort(c(9, 21, 45, 93, 189, 6, 12, 15, 24, 30, 36, 48, 60, 72, 96, 144))
}
