from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def criar_dataset_exemplo(caminho_csv: Path) -> None:
    """Cria um CSV de vendas com sujeira intencional para exercitar a limpeza."""
    caminho_csv.parent.mkdir(parents=True, exist_ok=True)

    dados = pd.DataFrame(
        {
            "id_pedido": [
                1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008,
                1009, 1010, 1011, 1012, 1013, 1014, 1015, 1016,
                1017, 1018, 1003,
            ],
            "data_pedido": [
                "2025-01-05", "2025-01-12", "2025-01-18", "2025-01-25",
                "2025-02-03", "2025-02-10", "2025-02-19", "2025-02-27",
                "2025-03-04", "2025-03-11", "2025-03-15", "2025-03-22",
                "2025-04-02", "2025-04-09", "2025-04-17", "2025-04-24",
                "2025-05-06", "2025-05-14", "2025-01-18",
            ],
            "categoria": [
                "Eletronicos", " eletronicos ", "Livros", "Casa",
                "Eletronicos", "Moda", "Livros", "Casa",
                "Moda", "Eletronicos", "Casa", "Livros",
                "Eletronicos", "Moda", "Casa", "Livros",
                "Eletronicos", "Moda", "Livros",
            ],
            "quantidade": [
                2, 1, 3, 1,
                1, 2, np.nan, 4,
                2, 1, 0, 2,
                3, 1, 2, 1,
                2, 3, 3,
            ],
            "preco_unitario": [
                350.0, 1200.0, 45.0, 180.0,
                890.0, 95.0, 60.0, 75.0,
                110.0, np.nan, 150.0, 50.0,
                420.0, 130.0, 85.0, -20.0,
                650.0, 80.0, 45.0,
            ],
            "regiao": [
                "Sudeste", "Sudeste", "Sul", "Nordeste",
                "Sudeste", "Centro-Oeste", "Sul", "Sudeste",
                "Nordeste", "Sul", "Sudeste", "Norte",
                "Sudeste", "Sul", "Nordeste", "Sudeste",
                "Sul", "Sudeste", "Sul",
            ],
        }
    )

    dados.to_csv(caminho_csv, index=False)


def limpar_dados(df_bruto: pd.DataFrame) -> pd.DataFrame:
    """Limpa duplicatas, padroniza textos, converte datas e remove valores inválidos."""
    df = df_bruto.copy()

    df = df.drop_duplicates()

    df["categoria"] = df["categoria"].astype(str).str.strip().str.title()
    df["regiao"] = df["regiao"].astype(str).str.strip().str.title()

    df["data_pedido"] = pd.to_datetime(df["data_pedido"], errors="coerce")
    df = df.dropna(subset=["data_pedido"])

    df["quantidade"] = pd.to_numeric(df["quantidade"], errors="coerce")
    df["preco_unitario"] = pd.to_numeric(df["preco_unitario"], errors="coerce")

    df = df.dropna(subset=["quantidade", "preco_unitario"])
    df = df[(df["quantidade"] > 0) & (df["preco_unitario"] > 0)].copy()

    df["quantidade"] = df["quantidade"].astype(int)
    df["receita_total"] = df["quantidade"] * df["preco_unitario"]
    df["ano_mes"] = df["data_pedido"].dt.to_period("M").astype(str)

    return df.reset_index(drop=True)


def verificar_consistencia(df: pd.DataFrame) -> None:
    """Executa verificações automáticas para garantir a qualidade dos dados limpos."""
    assert not df.empty, "Erro: o DataFrame limpo ficou vazio."
    assert df["id_pedido"].is_unique, "Erro: existem pedidos duplicados após a limpeza."
    assert (df["quantidade"] > 0).all(), "Erro: existem quantidades menores ou iguais a zero."
    assert (df["preco_unitario"] > 0).all(), "Erro: existem preços menores ou iguais a zero."

    diferenca_maxima = np.max(np.abs(df["receita_total"] - (df["quantidade"] * df["preco_unitario"])))
    assert diferenca_maxima < 1e-6, "Erro: receita_total divergente de quantidade * preco_unitario."


def gerar_graficos(df: pd.DataFrame, pasta_saida: Path) -> None:
    """Gera e salva gráficos exploratórios em PNG."""
    pasta_saida.mkdir(parents=True, exist_ok=True)

    receita_cat = (
        df.groupby("categoria", as_index=False)["receita_total"]
        .sum()
        .sort_values("receita_total", ascending=True)
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(receita_cat["categoria"], receita_cat["receita_total"], color="#2563EB")
    ax.set_title("Receita Total por Categoria (R$)")
    ax.set_xlabel("Receita Total (R$)")
    ax.set_ylabel("Categoria")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(pasta_saida / "receita_por_categoria.png", dpi=150)
    plt.close(fig)

    receita_mes = (
        df.groupby("ano_mes", as_index=False)["receita_total"]
        .sum()
        .sort_values("ano_mes", ascending=True)
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(receita_mes["ano_mes"], receita_mes["receita_total"], marker="o", color="#059669", linewidth=2)
    ax.set_title("Evolucao da Receita Mensal (R$)")
    ax.set_xlabel("Mes")
    ax.set_ylabel("Receita Total (R$)")
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(pasta_saida / "receita_mensal.png", dpi=150)
    plt.close(fig)


def main() -> None:
    base_dir = Path(__file__).resolve().parent.parent
    caminho_bruto = base_dir / "data" / "vendas_brutas.csv"
    pasta_saida = base_dir / "outputs"

    if not caminho_bruto.exists():
        criar_dataset_exemplo(caminho_bruto)

    df_bruto = pd.read_csv(caminho_bruto)
    df_limpo = limpar_dados(df_bruto)
    verificar_consistencia(df_limpo)
    gerar_graficos(df_limpo, pasta_saida)

    receita_total_geral = df_limpo["receita_total"].sum()
    ticket_medio = df_limpo["receita_total"].mean()
    por_categoria = df_limpo.groupby("categoria")["receita_total"].sum().sort_values(ascending=False)

    print("=== RESUMO DA ANALISE DE VENDAS ===")
    print(f"Registros brutos: {len(df_bruto)}")
    print(f"Registros validos apos limpeza: {len(df_limpo)}")
    print(f"Receita total: R$ {receita_total_geral:.2f}")
    print(f"Receita media por pedido valido: R$ {ticket_medio:.2f}")
    print("\nReceita por categoria:")
    for categoria, valor in por_categoria.items():
        print(f"  - {categoria}: R$ {valor:.2f}")
    print("\nVerificacao de consistencia: APROVADA")
    print(f"Graficos salvos em: {pasta_saida}")


if __name__ == "__main__":
    main()
