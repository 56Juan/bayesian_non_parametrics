# 00_bases: estudio de bases funcionales para las tres series.
# Correr desde la raiz del proyecto:  Rscript notebooks/00_bases.R

t_inicio <- Sys.time()
RAIZ <- normalizePath(".")
for (f in c("comun", "splinets", "wavelets", "tramos", "bspline", "fourier"))
  source(file.path(RAIZ, "R", "bases", paste0(f, ".R")), encoding = "UTF-8")

# 1. Parametros ----------------------------------------------------------------------------
SERIES <- c("btc", "beijing", "electricidad")
FRAC_ENT <- 0.8
UMBRAL_SOPORTE <- 1e-10
TOL_ORTONORMAL <- 1e-8
DIR_FUN <- file.path(RAIZ, "data", "functional")               # phi, coef, gram y meta por base
DIR_ART <- file.path(RAIZ, "artefact", "reales", "00_bases")   # config.json de la corrida
DIR_REP <- file.path(RAIZ, "reports", "00_bases")
dir.create(DIR_FUN, recursive = TRUE, showWarnings = FALSE)
dir.create(DIR_ART, recursive = TRUE, showWarnings = FALSE)
dir.create(DIR_REP, recursive = TRUE, showWarnings = FALSE)

esp <- function(base, variante, fabrica, candidatos, artefacto = TRUE)
  list(base = base, variante = variante, fabrica = fabrica, candidatos = candidatos,
       artefacto = artefacto)

VARIANTES <- c(
  unlist(lapply(c("spnt", "gsob", "twob"), function(ti) list(
    esp("splinet", paste0(ti, "_np"), function(tau, K) base_splinet(tau, K, ti, FALSE),
        function(G) candidatos_splinet(G, FALSE)),
    esp("splinet", paste0(ti, "_p"), function(tau, K) base_splinet(tau, K, ti, TRUE),
        function(G) candidatos_splinet(G, TRUE)))), recursive = FALSE),
  # Sin extender la red: borde nulo de Splinets (solo errores, como registro del problema).
  list(esp("splinet", "spnt_np_cero", function(tau, K) base_splinet(tau, K, "spnt", FALSE, "cero"),
           function(G) candidatos_splinet(G, FALSE), artefacto = FALSE)),
  lapply(c("haar", "d4", "la8", "c6"), function(fi)
    esp("wavelet", fi, function(tau, K) base_wavelet(tau, K, fi), candidatos_wavelet)),
  list(esp("tramos", "bloques", base_tramos, candidatos_tramos),
       esp("bspline", "cubico", base_bspline, candidatos_bspline),
       esp("fourier", "estandar", base_fourier, candidatos_fourier))
)

# Phi depende solo de G: se reutiliza entre beijing y electricidad.
cache_phi <- new.env()
construir <- function(v, tau, K) {
  clave <- paste(v$base, v$variante, length(tau), K)
  if (is.null(cache_phi[[clave]])) cache_phi[[clave]] <- v$fabrica(tau, K)
  cache_phi[[clave]]
}

# Error medio |x - x_hat| en tau_1 y tau_G (prueba): diagnostico de borde.
error_borde <- function(Phi, X, w) {
  aj <- ajuste_mco(Phi, w)
  R <- abs(X - coeficientes_mco(X, aj) %*% t(Phi))
  c(tau_1 = mean(R[, 1]), tau_G = mean(R[, ncol(R)]), interior = mean(R[, 2:(ncol(R) - 1)]))
}

meta_comun <- function(serie, base, variante, paquete, hiper, Phi, gram, tau, part, fechas,
                       criterio, tabla, err) {
  list(serie = serie, base = base, variante = variante, paquete = version_paquete(paquete),
       hiperparametros = hiper, G = length(tau), K = ncol(Phi), criterio = criterio,
       tabla_criterio = tabla, i_ini = part$i_ini, n_entrenamiento = length(part$ent),
       fecha_primer_dia_prueba = fechas[part$pru[1]], errores = as.list(err),
       ortonormal_en_grilla = desviacion_gram(gram) < TOL_ORTONORMAL,
       max_desviacion_gram_identidad = desviacion_gram(gram),
       umbral_soporte = UMBRAL_SOPORTE, soporte = soporte(Phi, tau, UMBRAL_SOPORTE))
}

# 2. Estudio por serie -----------------------------------------------------------------------
elegidos <- list()
verif <- list()
for (serie in SERIES) {
  cat("\n==", serie, "==\n")
  d <- cargar_curvas(serie, RAIZ)
  X <- d$X; G <- ncol(X); tau <- grilla(G); w <- pesos_normalizados(tau)
  part <- particion(nrow(X), FRAC_ENT)
  filas <- list()

  for (v in VARIANTES) {
    t0 <- Sys.time()
    for (K in v$candidatos(G)) {
      b <- tryCatch(construir(v, tau, K), error = function(e) {
        cat("  ", v$base, v$variante, "K =", K, "omitido:", conditionMessage(e), "\n"); NULL })
      if (is.null(b)) next
      e <- tryCatch(evaluar_base(b$Phi, X, part, w), error = function(e) {
        cat("  ", v$base, v$variante, "K =", K, "omitido:", conditionMessage(e), "\n"); NULL })
      if (is.null(e)) next
      filas[[length(filas) + 1]] <- data.frame(serie = serie, base = v$base, variante = v$variante,
                                               K = K, t(e), elegido = FALSE)
    }
    cat(sprintf("  %-8s %-13s %5.1f s\n", v$base, v$variante, as.numeric(Sys.time() - t0, units = "secs")))
  }

  tab <- do.call(rbind, filas)

  # Eleccion de K: GCV minimo en entrenamiento (K < G).
  for (v in VARIANTES) {
    i <- which(tab$base == v$base & tab$variante == v$variante & is.finite(tab$gcv))
    if (length(i)) tab$elegido[i[which.min(tab$gcv[i])]] <- TRUE
  }
  write.csv(tab, file.path(DIR_REP, paste0("errores_", serie, ".csv")), row.names = FALSE)

  # Artefactos de la configuracion elegida.
  for (v in VARIANTES) {
    if (!v$artefacto) next
    sel <- tab[tab$base == v$base & tab$variante == v$variante, ]
    K <- sel$K[sel$elegido]
    b <- construir(v, tau, K)
    aj <- ajuste_mco(b$Phi, w)
    C <- coeficientes_mco(X, aj)
    hiper <- b$hiper
    if (v$base == "splinet" && !hiper$periodica) {
      # Registro del borde: red extendida vs red sobre [0, 1] con borde nulo, mismo K.
      bc <- construir(VARIANTES[[which(sapply(VARIANTES, `[[`, "variante") == "spnt_np_cero")]], tau, K)
      bb <- base_bspline(tau, K)
      hiper$estudio_borde <- list(
        decision = "red extendida grado pasos a cada lado de [tau_1, tau_G]",
        convencion_python = paste("BaseSplinet (Python) reproduce esta red con borde = \"extendido\"",
                                  "(defecto); borde = \"cero\" es la variante spnt_np_cero (solo errores)"),
        motivo = "Splinets no periodico anula la funcion y sus derivadas en los nudos extremos",
        error_abs_medio_prueba_extendida = as.list(error_borde(b$Phi, X[part$pru, ], w)),
        error_abs_medio_prueba_cero = as.list(error_borde(bc$Phi, X[part$pru, ], w)),
        l2_prueba_extendida = sel$l2_pru[sel$elegido],
        l2_prueba_cero = tab$l2_pru[tab$variante == "spnt_np_cero" & tab$K == K],
        max_dif_reconstruccion_vs_bspline = max(abs(
          coeficientes_mco(X, aj) %*% t(b$Phi) - coeficientes_mco(X, ajuste_mco(bb$Phi, w)) %*% t(bb$Phi))))
    }
    tabla <- lapply(seq_len(nrow(sel)), function(r) list(K = sel$K[r], gcv = sel$gcv[r]))
    meta <- meta_comun(serie, v$base, v$variante, b$paquete, hiper, b$Phi, aj$gram, tau, part,
                       d$fechas, "gcv_entrenamiento", tabla, sel[sel$elegido, 5:11])
    escribir_artefactos(DIR_FUN, serie, v$base, v$variante, b$Phi, C, aj$gram, meta, d$horas, d$fechas)
    elegidos[[length(elegidos) + 1]] <- data.frame(serie = serie, base = v$base, variante = v$variante,
                                                   K = K, l2_pru = sel$l2_pru[sel$elegido])
  }

  # Verificaciones: Gram, K = G exacto, NA.
  for (v in VARIANTES) {
    Ks <- tab$K[tab$base == v$base & tab$variante == v$variante]
    b <- construir(v, tau, max(Ks))
    verif[[length(verif) + 1]] <- data.frame(
      serie = serie, base = v$base, variante = v$variante, K_max = max(Ks),
      desv_gram_Kmax = desviacion_gram(crossprod(b$Phi, b$Phi * w)),
      l2_ent_Kmax = tab$l2_ent[tab$base == v$base & tab$variante == v$variante & tab$K == max(Ks)])
  }
  if (anyNA(tab[, 5:11])) stop("NA en la tabla de errores de ", serie)
}
elegidos <- do.call(rbind, elegidos)
verif <- do.call(rbind, verif)
write.csv(elegidos, file.path(DIR_REP, "elegidos.csv"), row.names = FALSE)
write.csv(verif, file.path(DIR_REP, "verificacion.csv"), row.names = FALSE)

# 3. Figuras ---------------------------------------------------------------------------------
G <- 24; tau <- grilla(G)
d <- cargar_curvas("beijing", RAIZ); part <- particion(nrow(d$X), FRAC_ENT)
w <- pesos_normalizados(tau)
fig_bases <- list(c("splinet", "spnt_np"), c("splinet", "spnt_p"), c("wavelet", "la8"),
                  c("wavelet", "haar"), c("tramos", "bloques"), c("bspline", "cubico"),
                  c("fourier", "estandar"))
phi_elegida <- function(serie, base, variante) {
  p <- read.csv(file.path(DIR_FUN, sprintf("phi_%s_%s_%s.csv", serie, base, variante)), check.names = FALSE)
  as.matrix(p[, -1])
}

png(file.path(DIR_REP, "bases_beijing.png"), width = 1600, height = 900, res = 120)
par(mfrow = c(2, 4), mar = c(3, 3, 2.5, 0.5), mgp = c(1.8, 0.5, 0))
for (fb in fig_bases) {
  P <- phi_elegida("beijing", fb[1], fb[2])
  matplot(tau, P, type = "l", lty = 1, col = hcl.colors(ncol(P), "Dark 3"),
          main = sprintf("%s %s (K = %d)", fb[1], fb[2], ncol(P)), xlab = expression(tau), ylab = "")
  abline(h = 0, col = "grey70")
}
dev.off()

png(file.path(DIR_REP, "error_l2_prueba_vs_K.png"), width = 1800, height = 650, res = 120)
par(mfrow = c(1, 3), mar = c(3.5, 3.5, 2.5, 0.5), mgp = c(2, 0.5, 0))
lineas <- list(c("splinet", "spnt_np"), c("splinet", "spnt_p"), c("splinet", "spnt_np_cero"),
               c("wavelet", "haar"), c("wavelet", "la8"), c("tramos", "bloques"),
               c("bspline", "cubico"), c("fourier", "estandar"))
cols <- hcl.colors(length(lineas), "Dark 3")
for (serie in SERIES) {
  tab <- read.csv(file.path(DIR_REP, paste0("errores_", serie, ".csv")))
  tab <- tab[tab$K < max(tab$K), ]  # sin K = G (error ~0)
  plot(NA, xlim = range(tab$K), ylim = range(tab$l2_pru), log = "xy", xlab = "K",
       ylab = "error L2 de prueba", main = serie)
  for (i in seq_along(lineas)) {
    s <- tab[tab$base == lineas[[i]][1] & tab$variante == lineas[[i]][2], ]
    lines(s$K, s$l2_pru, col = cols[i], lwd = 1.5, type = "o", pch = 20, cex = 0.6)
    points(s$K[s$elegido], s$l2_pru[s$elegido], col = cols[i], pch = 1, cex = 1.6, lwd = 2)
  }
  if (serie == SERIES[1]) legend("bottomleft", sapply(lineas, paste, collapse = " "), col = cols,
                                 lwd = 2.5, cex = 0.9, bty = "n", text.col = cols)
}
dev.off()

# Reconstruccion de un dia de prueba de beijing con la configuracion elegida de cada base.
dia <- part$pru[1]
x <- d$X[dia, ]
png(file.path(DIR_REP, "reconstruccion_beijing.png"), width = 1600, height = 900, res = 120)
par(mfrow = c(2, 4), mar = c(3, 3, 2.5, 0.5), mgp = c(1.8, 0.5, 0))
for (fb in fig_bases) {
  P <- phi_elegida("beijing", fb[1], fb[2])
  xh <- as.vector(P %*% coeficientes_mco(t(x), ajuste_mco(P, w))[1, ])
  plot(tau, x, pch = 20, main = sprintf("%s %s (K = %d)", fb[1], fb[2], ncol(P)),
       xlab = expression(tau), ylab = "PM2.5", sub = d$fechas[dia])
  lines(tau, xh, col = "firebrick", lwd = 2)
}
dev.off()

# 4. Configuracion de la corrida -------------------------------------------------------------
config <- list(
  notebook = "00_bases", fecha = format(Sys.time(), "%Y-%m-%d %H:%M:%S"),
  R = R.version.string,
  paquetes = sapply(c("Splinets", "wavelets", "fda", "jsonlite"), version_paquete),
  series = SERIES, frac_entrenamiento = FRAC_ENT, grilla = "tau_g = g / G, g = 1..G",
  pesos = "trapecio normalizado a masa 1",
  ajuste = "MCO ponderado c = (Phi' W Phi)^{-1} Phi' W x",
  criterio_K = "GCV minimo en entrenamiento, K < G",
  umbral_soporte = UMBRAL_SOPORTE, tolerancia_ortonormal = TOL_ORTONORMAL,
  variantes = lapply(VARIANTES, function(v) list(base = v$base, variante = v$variante,
                                                 artefacto = v$artefacto,
                                                 candidatos_G24 = v$candidatos(24),
                                                 candidatos_G288 = v$candidatos(288))),
  nivel_maximo_wavelet = list(G24 = nivel_maximo(24), G288 = nivel_maximo(288)),
  elegidos = elegidos,
  segundos = as.numeric(Sys.time() - t_inicio, units = "secs"))
write_json(config, file.path(DIR_ART, "config.json"), auto_unbox = TRUE, digits = NA, pretty = TRUE)

cat("\nElegidos:\n"); print(elegidos, row.names = FALSE)
cat("\nVerificacion:\n"); print(verif, row.names = FALSE)
cat(sprintf("\nTiempo total: %.1f s\n", as.numeric(Sys.time() - t_inicio, units = "secs")))
