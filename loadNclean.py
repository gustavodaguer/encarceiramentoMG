import pandas as pd
import numpy as np

# ─────────────────────────────────────────
# MAPEAMENTO DE REGIOES — centralizado
# Importavel por outros modulos:
# from loadNcleanSISDEPEN import UF_REGIAO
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
# O SISDEPEN tem 3 linhas de cabecalho:
#   Linha 0 -> cabecalho principal (945 campos)
#   Linhas 1-2 -> continuacao do cabecalho
#   Linha 3+ -> dados reais (1782 campos)
# ─────────────────────────────────────────
ARQUIVO  = "sisdepen_baseunica_18_28102025_173932_csv_in_.csv"
ENCODING = "utf-8"
SEP      = ";"

# Ler apenas a linha 0 para obter os nomes das colunas
with open(ARQUIVO, "r", encoding=ENCODING) as f:
    h0 = f.readline().rstrip("\n").split(SEP)

print(f"Colunas no cabecalho (linha 0): {len(h0)}")

# Carregar dados pulando as 3 linhas de cabecalho
df_raw = pd.read_csv(
    ARQUIVO,
    sep=SEP,
    encoding=ENCODING,
    skiprows=3,
    header=None,
    low_memory=False,
    on_bad_lines="skip"
)

print(f"Shape bruto: {df_raw.shape}")

# Alinhar nomes de colunas
n_dados  = df_raw.shape[1]
n_header = len(h0)

if n_dados <= n_header:
    df_raw.columns = h0[:n_dados]
else:
    extras = [f"col_extra_{i}" for i in range(n_dados - n_header)]
    df_raw.columns = h0 + extras

# Filtrar apenas linhas com UF valida (exatamente 2 letras maiusculas)
# Remove linhas desalinhadas que caem na coluna UF com valores incorretos
df_raw = df_raw[
    df_raw["UF"].astype(str).str.match(r"^[A-Z]{2}$")
].copy()

print(f"Linhas com UF valida: {len(df_raw)}")
print(f"UFs encontradas: {sorted(df_raw['UF'].unique())}")
print(f"Anos: {sorted(df_raw['Ano'].dropna().astype(str).unique())}")

# ─────────────────────────────────────────
# 2. SELECIONAR COLUNAS RELEVANTES
# ─────────────────────────────────────────
colunas_base = [
    "ciclo", "Ano",
    "Tipo do Estabelecimento",
    "Nome do Estabelecimento",
    "UF",
    "Municipio" if "Municipio" in df_raw.columns else "Município",
    "Situacao do Estabelecimento"
        if "Situacao do Estabelecimento" in df_raw.columns
        else "Situação do Estabelecimento",
    "Ambito" if "Ambito" in df_raw.columns else "Âmbito",
]
# Manter apenas as que existem
colunas_base = [c for c in colunas_base if c in df_raw.columns]

# Capacidade total
colunas_capacidade = [c for c in df_raw.columns
                      if "Capacidade" in c and "Total" in c
                      and "desativadas" not in c]

# Populacao prisional
colunas_populacao = [c for c in df_raw.columns
                     if "4.1 Popula" in c]

# Faixa etaria
colunas_idade = [c for c in df_raw.columns
                 if "5.1" in c
                 and ("anos" in c.lower() or "etaria" in c.lower() or "etária" in c.lower())
                 and "Total" in c
                 and "condi" not in c.lower()]

# Raca/cor
colunas_raca = [c for c in df_raw.columns
                if "5.2" in c
                and ("cor de pele" in c.lower() or "raca" in c.lower() or "raça" in c.lower())
                and "Total" in c
                and "condi" not in c.lower()
                and "indig" not in c.lower()]

# Escolaridade
colunas_escolaridade = [c for c in df_raw.columns
                        if "5.6" in c
                        and ("instru" in c.lower())
                        and "Total" in c
                        and "condi" not in c.lower()]

# Infraestrutura (saude, educacao, assistencia juridica)
colunas_infra = [c for c in df_raw.columns
                 if any(p in c for p in [
                     "2.4", "2.5", "3.3", "2.7"
                 ])
                 and any(p in c.lower() for p in [
                     "nao possui", "não possui",
                     "prestacao", "prestação",
                     "visitacao", "visitação",
                 ])]

todas_colunas = (colunas_base + colunas_capacidade +
                 colunas_populacao + colunas_idade +
                 colunas_raca + colunas_escolaridade +
                 colunas_infra)

# Manter apenas as que existem e remover duplicatas
todas_colunas = list(dict.fromkeys(
    [c for c in todas_colunas if c in df_raw.columns]
))

df = df_raw[todas_colunas].copy()
print(f"\nColunas selecionadas: {len(todas_colunas)}")
print(f"  Capacidade: {len(colunas_capacidade)}")
print(f"  Populacao:  {len(colunas_populacao)}")
print(f"  Idade:      {len(colunas_idade)}")
print(f"  Raca:       {len(colunas_raca)}")
print(f"  Escolaridade: {len(colunas_escolaridade)}")
print(f"  Infra:      {len(colunas_infra)}")

# ─────────────────────────────────────────
# 3. LIMPEZA
# ─────────────────────────────────────────

# Coluna de situacao do estabelecimento (nome pode variar)
col_situacao = "Situação do Estabelecimento" \
    if "Situação do Estabelecimento" in df.columns \
    else "Situacao do Estabelecimento"

if col_situacao in df.columns:
    df = df[df[col_situacao].astype(str).str.upper() == "ATIVO"].copy()
    print(f"\nEstabelecimentos ativos: {len(df)}")

# Converter colunas numericas
colunas_numericas = (colunas_capacidade + colunas_populacao +
                     colunas_idade + colunas_raca + colunas_escolaridade)
colunas_numericas = [c for c in colunas_numericas if c in df.columns]

for col in colunas_numericas:
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

# Padronizar texto
cols_texto = [c for c in ["UF","Tipo do Estabelecimento","Âmbito","Ambito"]
              if c in df.columns]
for col in cols_texto:
    df[col] = df[col].astype(str).str.strip().str.upper()

# ─────────────────────────────────────────
# 4. COLUNAS DERIVADAS
# ─────────────────────────────────────────

# Capacidade total
col_cap = [c for c in colunas_capacidade
           if "Masculino | Total" in c or "Feminino | Total" in c]
if col_cap:
    df["capacidade_total"] = df[[c for c in col_cap if c in df.columns]].sum(axis=1)
else:
    col_cap_all = [c for c in colunas_capacidade if c in df.columns]
    df["capacidade_total"] = df[col_cap_all].max(axis=1) if col_cap_all else 0

# Populacao total
col_pop = [c for c in colunas_populacao
           if "Total" in c and "prisional | Total" in c
           and c in df.columns]
if col_pop:
    df["populacao_total"] = df[col_pop[0]]
else:
    col_pop_all = [c for c in colunas_populacao if "Total" in c and c in df.columns]
    df["populacao_total"] = df[col_pop_all].max(axis=1) if col_pop_all else 0

# Taxa de ocupacao
df["taxa_ocupacao"] = np.where(
    df["capacidade_total"] > 0,
    df["populacao_total"] / df["capacidade_total"] * 100,
    np.nan
)

# Flag superlotacao
df["superlotado"] = df["taxa_ocupacao"] > 100

# Regiao
df["regiao"] = df["UF"].map(UF_REGIAO).fillna("Nao informado")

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
if "MG" in resumo_uf["UF"].values:
    mg = resumo_uf[resumo_uf["UF"] == "MG"].iloc[0]
    rank_mg = resumo_uf.reset_index(drop=True).index[
        resumo_uf["UF"].values == "MG"][0] + 1
    print(f"\n=== MINAS GERAIS ===")
    print(f"Ranking superlotacao: {rank_mg}o de {len(resumo_uf)} estados")
    print(f"Capacidade total:     {mg['capacidade_total']:,.0f} vagas")
    print(f"Populacao total:      {mg['populacao_total']:,.0f} presos")
    print(f"Taxa de ocupacao:     {mg['taxa_ocupacao_media']:.1f}%")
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