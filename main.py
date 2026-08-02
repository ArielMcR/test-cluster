from pathlib import Path

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.cluster import SpectralClustering, AffinityPropagation, Birch
from sklearn.metrics import silhouette_score
from scipy.spatial import cKDTree


def rgb_para_hsi(img_rgb):
    img = img_rgb.astype(np.float64) / 255.0
    R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]

    I = (R + G + B) / 3.0

    min_rgb = np.minimum(np.minimum(R, G), B)
    S = np.where(I > 0, 1 - (min_rgb / (I + 1e-10)), 0)

    num = 0.5 * ((R - G) + (R - B))
    den = np.sqrt((R - G) ** 2 + (R - B) * (G - B)) + 1e-10
    theta = np.arccos(np.clip(num / den, -1, 1))
    H = np.where(B <= G, theta, 2 * np.pi - theta)
    H = H / (2 * np.pi)

    return np.stack([H, S, I], axis=2)


def hsi_para_rgb(hsi):
    H = hsi[:, :, 0] * 2 * np.pi
    S = hsi[:, :, 1]
    I = hsi[:, :, 2]

    R = np.zeros_like(I)
    G = np.zeros_like(I)
    B = np.zeros_like(I)

    idx = (H >= 0) & (H < 2 * np.pi / 3)
    B[idx] = I[idx] * (1 - S[idx])
    R[idx] = I[idx] * (1 + S[idx] * np.cos(H[idx]) / np.cos(np.pi / 3 - H[idx]))
    G[idx] = 3 * I[idx] - (R[idx] + B[idx])

    idx = (H >= 2 * np.pi / 3) & (H < 4 * np.pi / 3)
    H2 = H[idx] - 2 * np.pi / 3
    R[idx] = I[idx] * (1 - S[idx])
    G[idx] = I[idx] * (1 + S[idx] * np.cos(H2) / np.cos(np.pi / 3 - H2))
    B[idx] = 3 * I[idx] - (R[idx] + G[idx])

    idx = (H >= 4 * np.pi / 3) & (H < 2 * np.pi)
    H3 = H[idx] - 4 * np.pi / 3
    G[idx] = I[idx] * (1 - S[idx])
    B[idx] = I[idx] * (1 + S[idx] * np.cos(H3) / np.cos(np.pi / 3 - H3))
    R[idx] = 3 * I[idx] - (G[idx] + B[idx])

    return np.clip(np.stack([R, G, B], axis=2) * 255, 0, 255).astype(np.uint8)


def amostrar_pixels(pixels, n_amostras=8000, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pixels), size=min(n_amostras, len(pixels)), replace=False)
    return pixels[idx]


def quantizar_por_centros(pixels, rotulos_amostra, amostra):
    rotulos_validos = rotulos_amostra[rotulos_amostra != -1]
    amostra_valida = amostra[rotulos_amostra != -1]

    centros = np.array([
        amostra_valida[rotulos_validos == c].mean(axis=0)
        for c in np.unique(rotulos_validos)
    ])

    arvore = cKDTree(centros)
    _, mais_proximo = arvore.query(pixels)
    return centros[mais_proximo], len(centros)


def rodar_spectral(amostra, n_clusters=6):
    modelo = SpectralClustering(
        n_clusters=n_clusters,
        affinity="nearest_neighbors",
        assign_labels="kmeans",
        random_state=42,
    )
    return modelo.fit_predict(amostra)


def rodar_affinity(amostra, damping=0.9):
    modelo = AffinityPropagation(damping=damping, random_state=42)
    return modelo.fit_predict(amostra)


def rodar_birch(amostra, n_clusters=6, threshold=0.02):
    modelo = Birch(n_clusters=n_clusters, threshold=threshold)
    return modelo.fit_predict(amostra)


def analise_silhouette(amostra, k_min=2, k_max=100, saida="silhouette.png"):
    ks = list(range(k_min, k_max + 1))
    sil_spectral, sil_birch = [], []

    for k in ks:
        rot_s = rodar_spectral(amostra, n_clusters=k)
        rot_b = rodar_birch(amostra, n_clusters=k, threshold=0.05)
        sil_spectral.append(silhouette_score(amostra, rot_s) if len(np.unique(rot_s)) > 1 else np.nan)
        sil_birch.append(silhouette_score(amostra, rot_b) if len(np.unique(rot_b)) > 1 else np.nan)

    plt.figure(figsize=(8, 5))
    plt.plot(ks, sil_spectral, "o-", label="Spectral Clustering")
    plt.plot(ks, sil_birch, "s-", label="BIRCH")
    plt.xlabel("Numero de clusters (k)")
    plt.ylabel("Silhouette score (maior = melhor)")
    plt.title("Escolha do numero de clusters (analogo ao cotovelo)")
    plt.xticks(ks)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(saida, dpi=120)
    plt.close()

    def melhor_k(scores):
        arr = np.array(scores, dtype=float)
        return ks[int(np.nanargmax(arr))] if not np.all(np.isnan(arr)) else k_min

    return melhor_k(sil_spectral), melhor_k(sil_birch)


def montar_comparacao(original_rgb, resultados, saida="comparacao_3algoritmos.png"):
    n = 1 + len(resultados)
    fig, eixos = plt.subplots(1, n, figsize=(4 * n, 4))

    eixos[0].imshow(original_rgb)
    eixos[0].set_title("Original")
    eixos[0].axis("off")

    for ax, (nome, (rgb, n_clusters)) in zip(eixos[1:], resultados.items()):
        ax.imshow(rgb)
        ax.set_title(f"{nome} ({n_clusters} clusters)")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(saida, dpi=120, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    PASTA = Path(__file__).parent
    CAMINHO = PASTA / "praia-do-patacho.png"

    N_AMOSTRA = 8000
    N_AMOSTRA_AFFINITY = 2500

    img_rgb = np.array(Image.open(CAMINHO).convert("RGB"))
    print(f"Imagem RGB: shape={img_rgb.shape}")

    hsi = rgb_para_hsi(img_rgb)
    altura, largura, _ = hsi.shape
    pixels = hsi.reshape(-1, 3)

    amostra = amostrar_pixels(pixels, n_amostras=N_AMOSTRA)
    print(f"Amostra para ajuste: {len(amostra)} pixels\n")

    print("Calculando silhouette para escolher k (Spectral e BIRCH)...")
    k_spectral, k_birch = analise_silhouette(
        amostra, k_min=2, k_max=10, saida=PASTA / "silhouette.png"
    )
    print(f"Melhor k -> Spectral: {k_spectral} | BIRCH: {k_birch}")
    print(f"Grafico salvo em: silhouette.png\n")

    amostra_affinity = amostrar_pixels(pixels, n_amostras=N_AMOSTRA_AFFINITY, seed=7)

    algoritmos = {
        "spectral": (amostra,          lambda a: rodar_spectral(a, n_clusters=k_spectral)),
        "affinity": (amostra_affinity, lambda a: rodar_affinity(a, damping=0.9)),
        "birch":    (amostra,          lambda a: rodar_birch(a, n_clusters=k_birch, threshold=0.05)),
    }

    resultados = {}
    for nome, (amostra_alg, funcao) in algoritmos.items():
        rotulos = funcao(amostra_alg)

        n_ruido = int(np.sum(rotulos == -1))
        pixels_quant, n_clusters = quantizar_por_centros(pixels, rotulos, amostra_alg)

        rgb_final = hsi_para_rgb(pixels_quant.reshape(altura, largura, 3))
        saida = PASTA / f"praia_{nome}.png"
        Image.fromarray(rgb_final).save(saida)
        resultados[nome] = (rgb_final, n_clusters)

        extra = f" (ruido na amostra: {n_ruido} pixels)" if n_ruido else ""
        print(f"{nome:>9}: {n_clusters} clusters -> {saida.name}{extra}")

    montar_comparacao(img_rgb, resultados, saida=PASTA / "comparacao_3algoritmos.png")
    print("\nPainel comparativo salvo em: comparacao_3algoritmos.png")

    print("\nConcluido!")
