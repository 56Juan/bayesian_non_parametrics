# B-splines cubicos (fda), igual que BaseBSpline: orden 4, rango [tau_1, tau_G],
# K - 4 nudos interiores equiespaciados. No ortonormal (Gram banda).

suppressPackageStartupMessages(library(fda))

base_bspline <- function(tau, K, orden = 4) {
  G <- length(tau)
  if (K < orden) stop("K < orden")
  b <- create.bspline.basis(rangeval = c(tau[1], tau[G]), nbasis = K, norder = orden)
  Phi <- eval.basis(tau, b)
  colnames(Phi) <- sprintf("bs_%03d", seq_len(K))
  list(Phi = Phi, paquete = "fda",
       hiper = list(orden = orden, nudos = c(rep(tau[1], orden), b$params, rep(tau[G], orden))))
}

candidatos_bspline <- function(G) {
  if (G <= 24) return(4:G)
  c(4, 6, 8, 10, 12, 15, 18, 21, 24, 30, 36, 48, 60, 72, 96, 144, 192, 288)
}
