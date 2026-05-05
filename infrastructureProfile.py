import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from loadNclean import UF_REGIAO

sns.set_theme(style="whitegrid")
plt.rcParams["font.family"] = "DejaVu Sans"

# ─────────────────────────────────────────
# COLUNAS
# ─────────────────────────────────────────
COL_SAUDE      = "2.4 Módulo de saúde | Não possui módulo de saúde"
COL_EDUC       = "2.5 Módulo de educação | Não possui"
COL_VISITA     = "2.7 Há local específico para visitação?"
COL_JUR_NAO    = "3.3 Há prestação sistemática de assistência jurídica gratuita às pessoas privadas de liberdade neste estabelecimento? | Não"
COL_JUR_DEF    = "3.3 Há prestação sistemática de assistência jurídica gratuita às pessoas privadas de liberdade neste estabelecimento? | Sim, por meio da Defensoria Pública"
COL_JUR_PRIV   = "3.3 Há prestação sistemática de assistência jurídica gratuita às pessoas privadas de liberdade neste estabelecimento? | Sim, por meio de assistência jurídica privada prestada por advogados conveniados/ dativos"
COL_JUR_ONG    = "3.3 Há prestação sistemática de assistência jurídica gratuita às pessoas privadas de liberdade neste estabelecimento? | Sim, por meio de assistência jurídica privada prestada por ONG ou outra entidade sem fins lucrativos"
COL_JUR_OUTRO  = "3.3 Há prestação sistemática de assistência jurídica gratuita às pessoas privadas de liberdade neste estabelecimento? | Sim, outro. Qual?"

# ─────────────────────────────────────────
# CARREGAR
# ─────────────────────────────────────────
df = pd.read_csv("sisdepen_limpo.csv", low_memory=False)

# Colunas booleanas — padronizar para True/False
def to_bool(series):
    """Converte Sim/Nao/1/0 para booleano."""
    s = series.astype(str).str.strip().str.upper()
    return s.isin(["SIM","1","TRUE","X"])

df["sem_saude"]     = to_bool(df[COL_SAUDE])
df["sem_educacao"]  = to_bool(df[COL_EDUC])

# Visitação — checar se tem local (Sim = tem, Nao = não tem)
df["sem_visita"]    = ~to_bool(df[COL_VISITA])

# Assistência jurídica — versão corrigida
# Aplicar to_bool em cada coluna separadamente e fazer OR
cols_jur_sim = [c for c in [COL_JUR_DEF, COL_JUR_PRIV,
                             COL_JUR_ONG, COL_JUR_OUTRO]
                if c in df.columns]

# Criar uma coluna booleana por tipo e combinar com OR
df["tem_jur"] = False
for col in cols_jur_sim:
    df["tem_jur"] = df["tem_jur"] | to_bool(df[col])

df["sem_jur"] = ~df["tem_jur"]

# ─────────────────────────────────────────
# 1. RESUMO NACIONAL
# ─────────────────────────────────────────
total = len(df)
resumo_nacional = {
    "Sem modulo de saude"      : df["sem_saude"].sum(),
    "Sem modulo de educacao"   : df["sem_educacao"].sum(),
    "Sem local de visitacao"   : df["sem_visita"].sum(),
    "Sem assist. juridica"     : df["sem_jur"].sum(),
}

print("=== RESUMO NACIONAL ===")
print(f"Total de estabelecimentos: {total:,}")
for k, v in resumo_nacional.items():
    print(f"  {k:<30}: {v:>6,} ({v/total*100:.1f}%)")

# Tipos de assistência jurídica
print("\n=== TIPOS DE ASSISTENCIA JURIDICA ===")
tipos_jur = {
    "Defensoria Publica"  : to_bool(df[COL_JUR_DEF]).sum(),
    "Advogados conveniados": to_bool(df[COL_JUR_PRIV]).sum(),
    "ONG / entidade"      : to_bool(df[COL_JUR_ONG]).sum(),
    "Outro"               : to_bool(df[COL_JUR_OUTRO]).sum(),
    "Nenhuma"             : to_bool(df[COL_JUR_NAO]).sum(),
}
for k, v in tipos_jur.items():
    print(f"  {k:<25}: {v:>6,} ({v/total*100:.1f}%)")

# ─────────────────────────────────────────
# 2. RESUMO POR UF
# ─────────────────────────────────────────
resumo_uf = df.groupby("UF").agg(
    total=("sem_saude", "count"),
    sem_saude=("sem_saude", "sum"),
    sem_educacao=("sem_educacao", "sum"),
    sem_visita=("sem_visita", "sum"),
    sem_jur=("sem_jur", "sum"),
).reset_index()

for col in ["sem_saude","sem_educacao","sem_visita","sem_jur"]:
    resumo_uf[f"pct_{col}"] = (resumo_uf[col] / resumo_uf["total"] * 100).round(1)

resumo_uf["regiao"] = resumo_uf["UF"].map(UF_REGIAO).fillna("N/A")

# Score de precariedade (media das 4 dimensoes)
resumo_uf["score_precariedade"] = resumo_uf[
    ["pct_sem_saude","pct_sem_educacao","pct_sem_visita","pct_sem_jur"]
].mean(axis=1).round(1)

resumo_uf = resumo_uf.sort_values("score_precariedade", ascending=False)

print("\n=== RANKING DE PRECARIEDADE POR UF ===")
print(resumo_uf[["UF","regiao","pct_sem_saude","pct_sem_educacao",
                  "pct_sem_visita","pct_sem_jur","score_precariedade"]]
      .to_string(index=False))

# Destaque MG
mg = resumo_uf[resumo_uf["UF"] == "MG"].iloc[0]
rank_mg = resumo_uf.reset_index(drop=True).index[
    resumo_uf["UF"].values == "MG"][0] + 1
print(f"\n=== MINAS GERAIS ===")
print(f"Ranking precariedade: {rank_mg}o de {len(resumo_uf)}")
print(f"Sem saude:        {mg['pct_sem_saude']:.1f}%")
print(f"Sem educacao:     {mg['pct_sem_educacao']:.1f}%")
print(f"Sem visitacao:    {mg['pct_sem_visita']:.1f}%")
print(f"Sem jur.:         {mg['pct_sem_jur']:.1f}%")
print(f"Score precaried.: {mg['score_precariedade']:.1f}")

# ─────────────────────────────────────────
# GRAFICO 1 — Barras nacionais das 4 dimensoes
# ─────────────────────────────────────────
dimensoes = list(resumo_nacional.keys())
valores   = [v / total * 100 for v in resumo_nacional.values()]
cores_dim = ["#D85A30","#378ADD","#F0A500","#7F77DD"]

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(dimensoes, valores, color=cores_dim,
               edgecolor="white", height=0.55)
for bar, val in zip(bars, valores):
    ax.text(bar.get_width() + 0.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", fontsize=11, fontweight="bold")
ax.set_xlabel("% dos estabelecimentos")
ax.set_xlim(0, max(valores) * 1.25)
ax.set_title("Precariedade da infraestrutura prisional — Brasil\n"
             "% de estabelecimentos sem cada servico", fontsize=13)
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────
# GRAFICO 2 — Heatmap UF x dimensao
# ─────────────────────────────────────────
heatmap_data = (resumo_uf.set_index("UF")
                [["pct_sem_saude","pct_sem_educacao",
                  "pct_sem_visita","pct_sem_jur"]]
                .rename(columns={
                    "pct_sem_saude"    : "Sem saude",
                    "pct_sem_educacao" : "Sem educacao",
                    "pct_sem_visita"   : "Sem visitacao",
                    "pct_sem_jur"      : "Sem assist. jur.",
                }))

fig, ax = plt.subplots(figsize=(9, 10))
sns.heatmap(
    heatmap_data,
    annot=True, fmt=".0f",
    cmap="YlOrRd",
    linewidths=0.5,
    cbar_kws={"label": "% sem o servico"},
    ax=ax
)

# Destacar MG
if "MG" in heatmap_data.index:
    idx_mg = list(heatmap_data.index).index("MG")
    ax.add_patch(plt.Rectangle(
        (0, idx_mg), 4, 1,
        fill=False, edgecolor="#C0392B", lw=3
    ))

ax.set_title("Precariedade por estado e dimensao\n"
             "MG destacado em vermelho (ordenado por score geral)",
             fontsize=12)
ax.set_xlabel("")
ax.set_ylabel("Estado")
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────
# GRAFICO 3 — MG vs Brasil por dimensao
# ─────────────────────────────────────────
dims_labels = ["Sem saude","Sem educacao","Sem visitacao","Sem assist. jur."]
pct_br = [
    df["sem_saude"].mean()    * 100,
    df["sem_educacao"].mean() * 100,
    df["sem_visita"].mean()   * 100,
    df["sem_jur"].mean()      * 100,
]
pct_mg_vals = [
    mg["pct_sem_saude"],
    mg["pct_sem_educacao"],
    mg["pct_sem_visita"],
    mg["pct_sem_jur"],
]

x     = np.arange(len(dims_labels))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 5))
b1 = ax.bar(x - width/2, pct_br, width, label="Brasil",
            color="#378ADD", edgecolor="white")
b2 = ax.bar(x + width/2, pct_mg_vals, width, label="Minas Gerais",
            color="#C0392B", edgecolor="white")

for bar in [*b1, *b2]:
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.5,
            f"{bar.get_height():.1f}%",
            ha="center", fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(dims_labels)
ax.set_ylabel("% dos estabelecimentos sem o servico")
ax.set_title("Precariedade da infraestrutura — MG vs Brasil", fontsize=13)
ax.legend()
plt.tight_layout()
plt.show()

# ─────────────────────────────────────────
# GRAFICO 4 — Tipos de assistencia juridica
# ─────────────────────────────────────────
labels_jur = list(tipos_jur.keys())
valores_jur = [v / total * 100 for v in tipos_jur.values()]
cores_jur   = ["#5DCAA5","#378ADD","#F0A500","#7F77DD","#D85A30"]

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(labels_jur, valores_jur,
               color=cores_jur, edgecolor="white", height=0.55)
for bar, val in zip(bars, valores_jur):
    ax.text(bar.get_width() + 0.3,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", fontsize=10)
ax.set_xlabel("% dos estabelecimentos")
ax.set_xlim(0, max(valores_jur) * 1.3)
ax.set_title("Tipos de assistencia juridica nos estabelecimentos\nBrasil", fontsize=13)
plt.tight_layout()
plt.show()