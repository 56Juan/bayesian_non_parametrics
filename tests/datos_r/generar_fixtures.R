# Uso: Rscript tests/datos_r/generar_fixtures.R tests/datos_r  (desde la raiz)
# Genera las matrices de referencia de tests/datos_r (Splinets, wavelets y tramos).
suppressMessages({library(Splinets); library(wavelets)})
args <- commandArgs(trailingOnly = TRUE)
salida <- args[1]
esc <- function(M, nombre) write.csv(M, file.path(salida, nombre), row.names = FALSE)

# Splinets en s = (tau - tau_1) / largo (largo = tau_G - tau_1, o P en la periodica), nudos (0:n)/n;
# "e" = red extendida 3 intervalos a cada lado (n = nudos en [tau_1, tau_G] - 1).
for (G in c(24, 288)) {
  tau <- (1:G) / G
  nudos_cfg <- if (G == 24) c(12, 13, 25) else c(40, 49)
  casos <- rbind(expand.grid(nn = nudos_cfg, borde = c("p0", "p1"), stringsAsFactors = FALSE),
                 data.frame(nn = if (G == 24) c(9, 12) else c(21, 33), borde = "e"))
  for (r in seq_len(nrow(casos))) for (tipo in c("spnt", "gsob", "twob")) {
    nn <- casos$nn[r]; borde <- casos$borde[r]; per <- borde == "p1"
    largo <- if (per) (tau[G] - tau[1]) * G / (G - 1) else tau[G] - tau[1]
    s <- (tau - tau[1]) / largo
    n <- nn - 1
    xi <- if (borde == "e") (-3:(n + 3)) / n else (0:n) / n
    so <- splinet(knots = xi, degree = 3, type = tipo, periodic = per)$os
    Phi <- evspline(so, x = s)[, -1, drop = FALSE]
    colnames(Phi) <- paste0("f", seq_len(ncol(Phi)))
    base <- sprintf("splinet_G%d_n%d_%s_%s", G, nn, tipo, borde)
    esc(Phi, paste0(base, ".csv"))
    sp <- so@supp
    if (length(sp) == 0) sp <- rep(list(matrix(c(1, length(xi)), ncol = 2)), ncol(Phi))
    S <- do.call(rbind, lapply(seq_along(sp), function(j) cbind(j, sp[[j]])))
    colnames(S) <- c("funcion", "nudo_ini", "nudo_fin")
    esc(S, paste0(base, "_soportes.csv"))
  }
  cfg_w <- if (G == 24) expand.grid(J = c(1, 3), fam = c("haar", "d4", "d6", "la8", "la10", "c6"), stringsAsFactors = FALSE) else
    data.frame(J = 5, fam = c("haar", "d4", "la8", "c6"), stringsAsFactors = FALSE)
  for (r in seq_len(nrow(cfg_w))) {
    J <- cfg_w$J[r]; fam <- cfg_w$fam[r]
    M <- sapply(1:G, function(i) {
      d <- dwt(as.numeric(diag(G)[, i]), filter = fam, n.levels = J, boundary = "periodic")
      c(d@V[[J]], unlist(rev(d@W)))
    })
    esc(M, sprintf("wavelet_G%d_%s_J%d.csv", G, fam, J))
  }
}
for (fam in c("haar", "d4", "d6", "la8", "la10", "c6")) {
  f <- wt.filter(fam)
  esc(cbind(g = f@g, h = f@h), sprintf("filtro_%s.csv", fam))
}
# tramos: indicadoras normalizadas con pesos trapezoidales de masa 1
for (G in c(24, 288)) for (L in if (G == 24) c(3, 6) else c(12, 36)) {
  tau <- (1:G) / G
  w <- c(diff(tau)[1] / 2, (tau[3:G] - tau[1:(G - 2)]) / 2, diff(tau)[G - 1] / 2)
  w <- w / sum(w)
  bloque <- rep(1:(G / L), each = L)
  Phi <- sapply(1:(G / L), function(b) (bloque == b) / sqrt(sum(w[bloque == b])))
  esc(Phi, sprintf("tramos_G%d_L%d.csv", G, L))
}
cat(sprintf("Splinets %s, wavelets %s\n", packageVersion("Splinets"), packageVersion("wavelets")))
