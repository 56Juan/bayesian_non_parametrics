# Tramos: indicadoras de bloques consecutivos de largo L (divisor de G), normalizadas con los
# pesos de cuadratura (Phi' W Phi = I exacto en la grilla). K = G / L.

base_tramos <- function(tau, K) {
  G <- length(tau)
  if (G %% K != 0) stop("K debe dividir a G")
  L <- G / K
  w <- pesos_normalizados(tau)
  bloque <- rep(seq_len(K), each = L)
  Phi <- sapply(seq_len(K), function(k) (bloque == k) / sqrt(sum(w[bloque == k])))
  Phi <- matrix(Phi, G, K)
  colnames(Phi) <- sprintf("tramo_%03d", seq_len(K))
  list(Phi = Phi, paquete = NULL, hiper = list(largo_bloque = L))
}

candidatos_tramos <- function(G) rev(G / Filter(function(L) G %% L == 0, seq_len(G)))
