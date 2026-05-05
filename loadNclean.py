import pandas as pd
import numpy as np

# ─────────────────────────────────────────
# MAPEAMENTO DE REGIÕES — centralizado
# ─────────────────────────────────────────
UF_REGIAO = {
    uf: regiao
    for regiao, ufs in {
        "Norte"       : ["AC","AM","AP","PA","RO","RR","TO"],
        "Nordeste"    : ["AL","BA","CE","MA","PB","PE","PI","RN","SE"],
        "Centro-Oeste": ["DF","GO","MS","MT"],
        "Sudeste"     : ["ES","MG","RJ","SP"],
        "Sul"         : ["PR","RS","SC"],
    }.items()
    for uf in ufs
}

# ─────────────────────────────────────────
# 1. CARREGAR O ARQUIVO
# O SISDEPEN tem 3 linhas de cabeçalho e
# separador ponto-e-vírgula
# ─────────────────────────────────────────
ARQUIVO = "sisdepen_baseunica_18_28102025_173932_csv_in_.csv"

# Reconstruir cabeçalho das 3 linhas
with open(ARQUIVO, "r", encoding="latin-1") as f:
    h0 = f.readline().rstrip("\n").split(";")

# Carregar dados a partir da linha 3
df_raw = pd.read_csv(
    ARQUIVO,
    sep=";",
    encoding="latin-1",
    skiprows=3,
    header=None,
    low_memory=False,
    on_bad_lines="skip"
)

# Atribuir nomes das colunas
n_colunas_dados = df_raw.shape[1]
n_colunas_header = len(h0)

if n_colunas_dados <= n_colunas_header:
    df_raw.columns = h0[:n_colunas_dados]
else:
    # Mais colunas nos dados — preencher com índices
    nomes = h0 + [f"col_{i}" for i in range(n_colunas_dados - n_colunas_header)]
    df_raw.columns = nomes[:n_colunas_dados]

print(f"Shape bruto: {df_raw.shape}")
print(f"UFs disponíveis: {sorted(df_raw['UF'].dropna().unique())}")
print(f"Anos: {df_raw['Ano'].unique()}")
print(f"Referências: {df_raw['Referência'].unique()}")

# ─────────────────────────────────────────
# 2. SELECIONAR COLUNAS RELEVANTES
# ─────────────────────────────────────────
colunas_base = [
    "ciclo", "Ano", "Referência",
    "Tipo do Estabelecimento",
    "Nome do Estabelecimento",
    "UF", "Município",
    "Situação do Estabelecimento",
    "Âmbito",
]

# Capacidade total
colunas_capacidade = [c for c in df_raw.columns
                      if "Capacidade" in c and "Total" in c
                      and "desativadas" not in c]

# População prisional
colunas_populacao = [c for c in df_raw.columns
                     if "4.1 População prisional" in c]

# Faixa etária
colunas_idade = [c for c in df_raw.columns
                 if "5.1 Quantidade de pessoas" in c
                 and "faixa etária" in c
                 and "Total" in c
                 and "condições" not in c]

# Raça/cor
colunas_raca = [c for c in df_raw.columns
                if "5.2 Quantidade de pessoas" in c
                and "cor de pele" in c
                and "Total" in c
                and "condições" not in c
                and "indígenas" not in c]

# Escolaridade
colunas_escolaridade = [c for c in df_raw.columns
                        if "5.6 Quantidade de pessoas" in c
                        and "grau de instrução" in c
                        and "Total" in c
                        and "condições" not in c]

# Saúde, educação, assistência jurídica (infraestrutura)
colunas_infra = [c for c in df_raw.columns
                 if any(p in c for p in [
                     "2.4 Módulo de saúde | Não possui",
                     "2.5 Módulo de educação | Não possui",
                     "3.3 Há prestação sistemática",
                     "2.7 Há local específico para visitação",
                 ])]

todas_colunas = (colunas_base + colunas_capacidade +
                 colunas_populacao + colunas_idade +
                 colunas_raca + colunas_escolaridade +
                 colunas_infra)

# Filtrar apenas colunas que existem
todas_colunas = [c for c in todas_colunas if c in df_raw.columns]
todas_colunas = list(dict.fromkeys(todas_colunas))  # remover duplicatas

df = df_raw[todas_colunas].copy()
print(f"\nColunas selecionadas: {len(todas_colunas)}")

# ─────────────────────────────────────────
# 3. LIMPEZA
# ─────────────────────────────────────────

# Filtrar apenas estabelecimentos ativos
df = df[df["Situação do Estabelecimento"].str.upper() == "ATIVO"].copy()
print(f"Estabelecimentos ativos: {len(df)}")

# Converter colunas numéricas
colunas_numericas = (colunas_capacidade + colunas_populacao +
                     colunas_idade + colunas_raca + colunas_escolaridade)
colunas_numericas = [c for c in colunas_numericas if c in df.columns]

for col in colunas_numericas:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

# Padronizar texto
for col in ["UF", "Município", "Tipo do Estabelecimento", "Âmbito"]:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip().str.upper()

# ─────────────────────────────────────────
# 4. CRIAR COLUNAS DERIVADAS
# ─────────────────────────────────────────

# Capacidade total do estabelecimento
col_cap = [c for c in colunas_capacidade
           if "Masculino | Total" in c or "Feminino | Total" in c]
if col_cap:
    df["capacidade_total"] = df[col_cap].sum(axis=1)
else:
    # Fallback: pegar a coluna de total geral
    col_cap_total = [c for c in colunas_capacidade if c in df.columns]
    df["capacidade_total"] = df[col_cap_total].max(axis=1) if col_cap_total else 0

# População total
col_pop_total = [c for c in colunas_populacao
                 if c.endswith("| Total") and "prisional | Total" in c]
if col_pop_total:
    df["populacao_total"] = df[col_pop_total[0]]
else:
    col_pop = [c for c in colunas_populacao if "Total" in c]
    df["populacao_total"] = df[col_pop].max(axis=1) if col_pop else 0

# Taxa de ocupação (superlotação)
df["taxa_ocupacao"] = np.where(
    df["capacidade_total"] > 0,
    df["populacao_total"] / df["capacidade_total"] * 100,
    np.nan
)

# Flag de superlotação (>100%)
df["superlotado"] = df["taxa_ocupacao"] > 100

# Região do Brasil — usando UF_REGIAO definido no topo
df["regiao"] = df["UF"].map(UF_REGIAO).fillna("Não informado")

# Flag MG
df["is_mg"] = df["UF"] == "MG"

# ─────────────────────────────────────────
# 5. RESUMO POR UF
# ─────────────────────────────────────────
resumo_uf = df.groupby("UF").agg(
    n_estabelecimentos=("Nome do Estabelecimento", "count"),
    capacidade_total=("capacidade_total", "sum"),
    populacao_total=("populacao_total", "sum"),
    superlotados=("superlotado", "sum"),
).reset_index()

resumo_uf["taxa_ocupacao_media"] = (
    resumo_uf["populacao_total"] / resumo_uf["capacidade_total"] * 100
).round(1)

resumo_uf["pct_superlotados"] = (
    resumo_uf["superlotados"] / resumo_uf["n_estabelecimentos"] * 100
).round(1)

resumo_uf["regiao"] = resumo_uf["UF"].map(UF_REGIAO).fillna("N/A")
resumo_uf = resumo_uf.sort_values("taxa_ocupacao_media", ascending=False)

print("\n=== RESUMO POR UF ===")
print(resumo_uf[["UF","regiao","n_estabelecimentos",
                  "populacao_total","capacidade_total",
                  "taxa_ocupacao_media","pct_superlotados"]]
      .to_string(index=False))

# Destaque MG
mg = resumo_uf[resumo_uf["UF"] == "MG"].iloc[0]
rank_mg = resumo_uf.reset_index(drop=True).index[
    resumo_uf["UF"].values == "MG"][0] + 1

print(f"\n=== MINAS GERAIS ===")
print(f"Ranking superlotação: {rank_mg}º de {len(resumo_uf)} estados")
print(f"Capacidade total:     {mg['capacidade_total']:,.0f} vagas")
print(f"População total:      {mg['populacao_total']:,.0f} presos")
print(f"Taxa de ocupação:     {mg['taxa_ocupacao_media']:.1f}%")
print(f"Estabelecimentos superlotados: {mg['superlotados']:.0f} "
      f"({mg['pct_superlotados']:.1f}%)")

# ─────────────────────────────────────────
# 6. SALVAR
# ─────────────────────────────────────────
df.to_csv("sisdepen_limpo.csv", index=False, encoding="utf-8-sig")
resumo_uf.to_csv("sisdepen_resumo_uf.csv", index=False, encoding="utf-8-sig")

print("\nArquivos salvos:")
print("  sisdepen_limpo.csv     — dados por estabelecimento")
print("  sisdepen_resumo_uf.csv — resumo agregado por UF")
print(f"\nTotal de estabelecimentos ativos: {len(df):,}")
print(f"Total de UFs: {df['UF'].nunique()}")