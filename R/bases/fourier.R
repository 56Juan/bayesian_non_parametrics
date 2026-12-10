# Fourier (fda), igual que BaseFourier: 1, sqrt2 cos(2 pi k s), sqrt2 sin(2 pi k s), K impar,
# s = (tau - tau_1) / P, P = (tau_G - tau_1) G / (G - 1). fda escala por 1/sqrt(P) y ordena
# sin, cos: se reescala por sqrt(P) y se reordena a cos, sin.

suppressPackageStartupMessages(library(fda))

base_fourier <- function(tau, K) {
  G <- length(tau)
  if (K < 1 || K %% 2 == 0) stop("K debe ser impar")
  P <- (tau[G] - tau[1]) * G / (G - 1)
  b <- create.fourier.basis(rangeval = c(0, P), nbasis = K, period = P)
  E <- eval.basis(tau - tau[1], b) * sqrt(P)
  orden <- c(1, if (K > 1) as.vector(rbind(seq(3, K, 2), seq(2, K, 2))))
  Phi <- E[, orden, drop = FALSE]
  colnames(Phi) <- c("const", if (K > 1) as.vector(rbind(paste0("cos", 1:((K - 1) / 2)),
                                                        paste0("sin", 1:((K - 1) / 2)))))
  list(Phi = Phi, paquete = "fda", hiper = list(periodo = P))
}

candidatos_fourier <- function(G) {
  if (G <= 24) return(seq(1, G - 1, 2))
  c(1, 3, 5, 7, 9, 11, 13, 15, 19, 23, 31, 41, 51, 61, 81, 101, 141, 201, 287)
}
