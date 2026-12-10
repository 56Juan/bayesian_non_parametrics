# Wavelets ortonormales periodicas (paquete wavelets, dwt/idwt con boundary = "periodic").
# Phi completa (G x G): sintesis de cada vector unitario de coeficientes, en el orden
# V_J, W_J, W_{J-1}, ..., W_1 (de grueso a fino), escalada por 1 / sqrt(w interior) para que
# Phi' W Phi = I salvo en las funciones que tocan tau_1 o tau_G (pesos de borde a la mitad).
# Truncacion lineal: aproximacion V_J + los niveles de detalle mas gruesos, igual para todos los dias.

suppressPackageStartupMessages(library(wavelets))

# Nivel maximo: G / 2^(J-1) par en cada nivel.
nivel_maximo <- function(G) {
  J <- 0
  while (G %% 2 == 0) { G <- G / 2; J <- J + 1 }
  J
}

phi_wavelet_completa <- function(tau, filtro, J) {
  G <- length(tau)
  coefs <- function(x) {
    d <- dwt(x, filter = filtro, n.levels = J, boundary = "periodic")
    c(d@V[[J]], unlist(lapply(J:1, function(j) d@W[[j]])))
  }
  A <- sapply(seq_len(G), function(i) coefs(replace(numeric(G), i, 1)))  # analisis (G x G)
  d <- dwt(numeric(G), filter = filtro, n.levels = J, boundary = "periodic")
  tam <- c(length(d@V[[J]]), sapply(J:1, function(j) length(d@W[[j]])))
  # Sintesis con idwt de cada vector unitario de coeficientes (control).
  S <- matrix(0, G, G)
  k <- 0
  unitario <- function(nivel, tipo, i) {
    e <- d
    e@V <- lapply(e@V, function(v) v * 0); e@W <- lapply(e@W, function(v) v * 0)
    if (tipo == "V") e@V[[nivel]][i] <- 1 else e@W[[nivel]][i] <- 1
    idwt(e)
  }
  for (i in seq_len(tam[1])) { k <- k + 1; S[, k] <- unitario(J, "V", i) }
  for (j in J:1) for (i in seq_along(d@W[[j]])) { k <- k + 1; S[, k] <- unitario(j, "W", i) }
  # idwt del paquete tiene error ~5e-6; como A es ortogonal, Phi = t(A) es la inversa exacta.
  Phi <- t(A)
  colnames(Phi) <- c(sprintf("V%d_%03d", J, seq_len(tam[1])),
                     unlist(lapply(J:1, function(j) sprintf("W%d_%03d", j, seq_len(length(d@W[[j]]))))))
  list(Phi = Phi, tamanos = tam, ortog = max(abs(A %*% t(A) - diag(G))),
       dif_idwt = max(abs(S - Phi)))
}

cache_wavelet <- new.env()

base_wavelet <- function(tau, K, filtro = "la8", J = nivel_maximo(length(tau))) {
  G <- length(tau)
  clave <- paste(G, filtro, J)
  if (is.null(cache_wavelet[[clave]])) cache_wavelet[[clave]] <- phi_wavelet_completa(tau, filtro, J)
  pc <- cache_wavelet[[clave]]
  validos <- cumsum(pc$tamanos)
  if (!K %in% validos) stop("K no es un truncamiento por niveles valido")
  w <- pesos_normalizados(tau)
  escala <- 1 / sqrt(median(w))
  Phi <- pc$Phi[, seq_len(K), drop = FALSE] * escala
  list(Phi = Phi, paquete = "wavelets",
       hiper = list(filtro = filtro, niveles = J, borde = "periodic", escala = escala,
                    orden = "V_J, W_J, ..., W_1", tamanos_niveles = pc$tamanos,
                    niveles_detalle_incluidos = sum(validos[-1] <= K),
                    max_desviacion_ortogonalidad_dwt = pc$ortog,
                    max_dif_sintesis_idwt = pc$dif_idwt))
}

candidatos_wavelet <- function(G, J = nivel_maximo(G)) {
  cumsum(c(G / 2^J, G / 2^(J:1)))
}
