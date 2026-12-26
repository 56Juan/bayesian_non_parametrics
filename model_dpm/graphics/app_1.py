# Aplicacion de intervalos de credibilidad para estimacion de densidad
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import laplace as laplace_dist, norm
from typing import Optional, Tuple, List

# Configuración de estilo
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

def plot_density_credible_interval(trace: dict,
                                   y_data: np.ndarray,
                                   kernel: str = 'normal',
                                   burn_in: int = 0,
                                   figsize: Tuple[int, int] = (12, 6),
                                   title: str = "Estimación de Densidad con Intervalo Credible",
                                   x_margin: float = 0.15,
                                   save_path: Optional[str] = None) -> plt.Figure:
    """
    Visualiza la densidad estimada con intervalo credible del 95%.
    Compatible con kernels Normal y Laplace.

    En cada iteración evalúa la densidad de la mezcla, f(x) = Σ_h w_h k(x | θ_h), sobre una grilla;
    la curva es su media y la banda sus percentiles 2.5 y 97.5 en cada punto.
    
    Parameters
    ----------
    trace : dict
        Diccionario con las trazas
        - Normal: debe contener 'mu', 'sigma2', 'z', 'w'
        - Laplace: debe contener 'mu', 'b', 'z', 'w'
    y_data : np.ndarray
        Datos observados originales
    kernel : str
        Tipo de kernel: 'normal' o 'laplace'
    burn_in : int
        Iteraciones de burn-in a descartar (si no se aplicó antes)
    figsize : tuple
        Tamaño de la figura
    title : str
        Título del gráfico
    x_margin : float
        Margen extra como fracción del rango de datos (default: 0.15 = 15%)
    save_path : str, optional
        Ruta para guardar la figura
    
    Returns
    -------
    fig : plt.Figure
        Figura de matplotlib
    """
    # Extraer trazas post burn-in
    post_mu = trace['mu'][burn_in:]
    post_w = trace['w'][burn_in:]
    
    # Determinar parámetro de dispersión según kernel
    if kernel.lower() == 'normal':
        if 'sigma2' not in trace:
            raise KeyError("Trace debe contener 'sigma2' para kernel Normal")
        post_dispersion = trace['sigma2'][burn_in:]
    elif kernel.lower() == 'laplace':
        if 'b' not in trace:
            raise KeyError("Trace debe contener 'b' para kernel Laplace")
        post_dispersion = trace['b'][burn_in:]
    else:
        raise ValueError(f"Kernel '{kernel}' no reconocido. Use 'normal' o 'laplace'")
    
    n_post = len(post_mu)
    
    # Calcular rango basado en datos reales con margen controlado
    data_min, data_max = y_data.min(), y_data.max()
    data_range = data_max - data_min
    margin = data_range * x_margin
    
    x_min = data_min - margin
    x_max = data_max + margin
    x_grid = np.linspace(x_min, x_max, 1000)
    
    # Densidad de la mezcla en cada iteración: (n_post, puntos de la grilla)
    densidades = np.empty((n_post, x_grid.size))
    
    for t in range(n_post):
        mu_t = np.asarray(post_mu[t])
        disp_t = np.asarray(post_dispersion[t])
        if kernel.lower() == 'normal':
            k_t = norm.pdf(x_grid[:, None], mu_t, np.sqrt(disp_t))
        else:  # laplace
            k_t = laplace_dist.pdf(x_grid[:, None], mu_t, disp_t)
        densidades[t] = k_t @ np.asarray(post_w[t])
    
    # Calcular estadísticas
    media = np.mean(densidades, axis=0)
    inferior, superior = np.percentile(densidades, [2.5, 97.5], axis=0)
    
    # Graficar
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.plot(x_grid, media, color='blue', linewidth=2.5, 
            label='Densidad media posterior')
    ax.fill_between(x_grid, inferior, superior, color='blue', alpha=0.3, 
                     label='95% Intervalo Credible')
    ax.hist(y_data, bins=30, density=True, color='gray', alpha=0.3, 
            edgecolor='black', label='Histograma de datos')
    
    # Añadir info del kernel
    kernel_label = 'Normal' if kernel.lower() == 'normal' else 'Laplace'
    ax.text(0.02, 0.98, f'Kernel: {kernel_label}', 
            transform=ax.transAxes, fontsize=10,
            verticalalignment='top', bbox=dict(boxstyle='round', 
            facecolor='wheat', alpha=0.5))
    
    ax.set_xlabel('Valor', fontsize=12)
    ax.set_ylabel('Densidad', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlim(x_min, x_max)  # Aplicar límites
    ax.legend(fontsize=11, loc='best')
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)
    
    # Mejorar estética
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig