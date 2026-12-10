# Comun a todas las bases: grilla, pesos, particion, ajuste MCO ponderado, errores y escritura.
# Replica bases/suavizado.py (Suavizador, elegir_K) y utils/quadrature.py.

suppressPackageStartupMessages(library(jsonlite))

grilla <- function(G) (1:G) / G

# Trapecio sobre tau, normalizado a masa 1 (utils.quadrature.pesos_normalizados).
pesos_normalizados <- function(tau) {
  G <- length(tau)
  w <- numeric(G)
  w[2:(G - 1)] <- (tau[3:G] - tau[1:(G - 2)]) / 2
  w[1] <- (tau[2] - tau[1]) / 2
  w[G] <- (tau[G] - tau[G - 1]) / 2
  w / sum(w)
}

cargar_curvas <- function(serie, raiz = ".") {
  d <- read.csv(file.path(raiz, "data", "processed", paste0("curvas_", serie, ".csv")),
                check.names = FALSE, stringsAsFactors = FALSE)
  X <- as.matrix(d[, -1])
  storage.mode(X) <- "double"
  rownames(X) <- d$fecha
  if (anyNA(X)) stop("curvas con NA: ", serie)
  list(X = X, fechas = d$fecha, horas = colnames(d)[-1])
}

particion <- function(T, frac = 0.8) {
  i_ini <- round(frac * T)
  list(i_ini = i_ini, ent = seq_len(i_ini), pru = (i_ini + 1):T)
}

# c = (Phi' W Phi)^{-1} Phi' W x; proy es (K x G).
ajuste_mco <- function(Phi, w) {
  gram <- crossprod(Phi, Phi * w)
  proy <- solve(gram, t(Phi * w))
  list(gram = gram, proy = proy)
}

coeficientes_mco <- function(X, aj) X %*% t(aj$proy)

errores <- function(X, Xh, w) {
  R <- X - Xh
  A <- abs(R)
  c(l2 = sqrt(mean(R^2 %*% w)), linf_medio = mean(apply(A, 1, max)), linf_max = max(A))
}

# GCV promedio de elegir_K: mean ||x - Hx||^2_w / (1 - K/G)^2; Inf si K >= G.
gcv <- function(X, Xh, w, K) {
  G <- ncol(X)
  if (K >= G) return(Inf)
  mean((X - Xh)^2 %*% w) / (1 - K / G)^2
}

# Soporte en la grilla: puntos con |phi| > umbral.
soporte <- function(Phi, tau, umbral = 1e-10) {
  lapply(seq_len(ncol(Phi)), function(j) {
    idx <- which(abs(Phi[, j]) > umbral)
    if (length(idx) == 0) return(list(nombre = colnames(Phi)[j], tau_ini = NA, tau_fin = NA,
                                      n_puntos = 0L, contiguo = TRUE))
    list(nombre = colnames(Phi)[j], tau_ini = tau[min(idx)], tau_fin = tau[max(idx)],
         n_puntos = length(idx), contiguo = all(diff(idx) == 1))
  })
}

desviacion_gram <- function(gram) max(abs(gram - diag(nrow(gram))))

# Ajuste y errores de una base (no FPCA) para un K.
evaluar_base <- function(Phi, X, part, w) {
  aj <- ajuste_mco(Phi, w)
  Xh <- coeficientes_mco(X, aj) %*% t(Phi)
  e_ent <- errores(X[part$ent, , drop = FALSE], Xh[part$ent, , drop = FALSE], w)
  e_pru <- errores(X[part$pru, , drop = FALSE], Xh[part$pru, , drop = FALSE], w)
  c(setNames(e_ent, paste0(names(e_ent), "_ent")), setNames(e_pru, paste0(names(e_pru), "_pru")),
    gcv = gcv(X[part$ent, , drop = FALSE], Xh[part$ent, , drop = FALSE], w, ncol(Phi)))
}

escribir_artefactos <- function(dir, serie, base, variante, Phi, C, gram, meta, horas, fechas) {
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  sufijo <- paste(serie, base, variante, sep = "_")
  arch <- function(p) file.path(dir, paste0(p, "_", sufijo, ".csv"))
  write.csv(data.frame(hora = horas, Phi, check.names = FALSE), arch("phi"), row.names = FALSE)
  colnames(C) <- colnames(Phi)
  write.csv(data.frame(fecha = fechas, C, check.names = FALSE), arch("coef"), row.names = FALSE)
  dimnames(gram) <- list(colnames(Phi), colnames(Phi))
  write.csv(data.frame(funcion = colnames(Phi), gram, check.names = FALSE), arch("gram"),
            row.names = FALSE)
  write_json(meta, file.path(dir, paste0("meta_", sufijo, ".json")), auto_unbox = TRUE,
             digits = NA, pretty = TRUE, na = "null")
}

version_paquete <- function(p) if (is.null(p)) "R base" else paste(p, as.character(packageVersion(p)))
