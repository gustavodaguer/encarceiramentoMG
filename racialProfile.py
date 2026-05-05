import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from loadNclean import UF_REGIAO

sns.set_theme(style="whitegrid")
plt.rcParams["font.family"] = "DejaVu Sans"

# ─────────────────────────────────────────
# COLUNAS DE RACA
# ─────────────────────────────────────────
PREFIX = "5.2 Quantidade de pessoas privadas de liberdade por cor de pele/raça/etnia | "

COL = {
    "Branca"       : PREFIX + "Branca | Total",
    "Preta"        : PREFIX + "Preta | Total",
    "Parda"        : PREFIX + "Parda | Total",
    "Amarela"      : PREFIX + "Amarela | Total",
    "Indigena"     : PREFIX + "Indígena | Total",
    "Nao_informado": PREFIX + "Não informado | Total",
    "Total"        : PREFIX + "Total",
}

RACAS = ["Branca","Preta","Parda","Amarela","Indigena","Nao_informado"]

# Cores para cada raça
CORES_RACA = {
    "Branca"       : "#A8D5E2",
    "Preta"        : "#2C3E50",
    "Parda"        : "#C8A97E",
    "Amarela"      : "#F5C518",
    "Indigena"     : "#5DCAA5",
    "Nao_informado": "#B0B0B0",
}

# ─────────────────────────────────────────
# CARREGAR
# ─────────────────────────────────────────
df = pd.read_csv("sisdepen_limpo.csv", low_memory=False)

# Garantir numérico
for r, col in COL.items():
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

# ─────────────────────────────────────────
# 1. TOTAIS NACIONAIS
# ─────────────────────────────────────────
totais = {}
for r in RACAS:
    col = COL[r]
    if col in df.columns:
        totais[r] = df[col].sum()

total_geral    = sum(totais.values())
total_informado = totais.get("Branca",0) + totais.get("Preta",0) + \
                  totais.get("Parda",0)  + totais.get("Amarela",0) + \
                  totais.get("Indigena",0)

pct = {r: v / total_geral * 100 for r, v in totais.items()}
negros_pardos  = totais.get("Preta",0) + totais.get("Parda",0)
pct_negros     = negros_pardos / total_geral * 100
pct_neg_inf    = negros_pardos / total_informado * 100

print("=== PERFIL RACIAL NACIONAL ===")
for r, v in totais.items():
    print(f"  {r:<15}: {v:>10,.0f} ({pct[r]:.1f}%)")
print(f"\nPretos + Pardos: {negros_pardos:,.0f} ({pct_negros:.1f}% do total)")
print(f"Excluindo nao informados: {pct_neg_inf:.1f}%")

# ─────────────────────────────────────────
# 2. TOTAIS POR UF
# ─────────────────────────────────────────
agg = {"UF": "first"}
for r in RACAS:
    col = COL[r]
    if col in df.columns:
        agg[col] = "sum"
agg[COL["Total"]] = "sum"

uf_raca = df.groupby("UF").agg(
    **{r: (COL[r], "sum") for r in RACAS if COL[r] in df.columns},
    total=(COL["Total"], "sum")
).reset_index()

# Percentuais por UF
for r in RACAS:
    if r in uf_raca.columns:
        uf_raca[f"pct_{r}"] = (uf_raca[r] / uf_raca["total"] * 100).round(1)

uf_raca["pct_negros_pardos"] = (
    (uf_raca.get("Preta", 0) + uf_raca.get("Parda", 0))
    / uf_raca["total"] * 100
).round(1)

uf_raca["regiao"] = uf_raca["UF"].map(UF_REGIAO).fillna("N/A")
uf_raca = uf_raca.sort_values("pct_negros_pardos", ascending=False)

print("\n=== % PRETOS + PARDOS POR UF ===")
print(uf_raca[["UF","regiao","pct_negros_pardos",
               "pct_Branca","pct_Preta","pct_Parda"]]
      .to_string(index=False))

# Destaque MG
mg = uf_raca[uf_raca["UF"] == "MG"].iloc[0]
media_np = uf_raca["pct_negros_pardos"].mean()
print(f"\n=== MINAS GERAIS ===")
print(f"Pretos + Pardos: {mg['pct_negros_pardos']:.1f}%")
print(f"Media nacional:  {media_np:.1f}%")
print(f"MG acima da media: +{mg['pct_negros_pardos'] - media_np:.1f} p.p.")

# ─────────────────────────────────────────
# GRAFICO 1 — Pizza nacional
# ─────────────────────────────────────────
labels = [r for r in RACAS if r in totais and totais[r] > 0]
values = [totais[r] for r in labels]
cores  = [CORES_RACA[r] for r in labels]

# Destacar pretos+pardos
explode = [0.05 if r in ["Preta","Parda"] else 0 for r in labels]

fig, ax = plt.subplots(figsize=(8, 7))
wedges, texts, autotexts = ax.pie(
    values, labels=labels, autopct="%1.1f%%",
    colors=cores, explode=explode,
    startangle=90, pctdistance=0.82,
    wedgeprops=dict(edgecolor="white", linewidth=1.5)
)
for at in autotexts:
    at.set_fontsize(10)
    at.set_fontweight("bold")

ax.set_title(f"Perfil racial — populacao prisional brasileira\n"
             f"Pretos + Pardos: {pct_negros:.1f}% do total",
             fontsize=13)
plt.tight_layout()
plt.show()
print("Grafico 1 salvo.")

# ─────────────────────────────────────────
# GRAFICO 2 — Ranking % pretos+pardos por UF
# ─────────────────────────────────────────
uf_sorted = uf_raca.sort_values("pct_negros_pardos", ascending=True)

cores_bar = ["#C0392B" if uf == "MG" else
             {"Norte":"#5DCAA5","Nordeste":"#378ADD",
              "Centro-Oeste":"#F0A500","Sudeste":"#D85A30",
              "Sul":"#7F77DD"}.get(reg, "#95A5A6")
             for uf, reg in zip(uf_sorted["UF"], uf_sorted["regiao"])]

fig, ax = plt.subplots(figsize=(10, 9))
bars = ax.barh(uf_sorted["UF"], uf_sorted["pct_negros_pardos"],
               color=cores_bar, edgecolor="white", height=0.7)

# Linha da media nacional
ax.axvline(media_np, color="#333", ls="--", lw=1.5,
           label=f"Media nacional ({media_np:.1f}%)")

for bar, val in zip(bars, uf_sorted["pct_negros_pardos"]):
    ax.text(bar.get_width() + 0.3,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va="center", fontsize=9)

ax.set_xlabel("% de pretos e pardos na populacao prisional")
ax.set_title("Proporcao de pretos e pardos encarcerados por estado\n"
             "MG destacado em vermelho", fontsize=13)
ax.set_xlim(0, uf_sorted["pct_negros_pardos"].max() * 1.2)
ax.legend()
plt.tight_layout()
plt.show()
print("Grafico 2 salvo.")

# ─────────────────────────────────────────
# GRAFICO 3 — Stacked bar por UF (composição racial)
# ─────────────────────────────────────────
racas_graf = ["Branca","Parda","Preta","Amarela","Indigena","Nao_informado"]
racas_disp = [r for r in racas_graf if f"pct_{r}" in uf_raca.columns]

uf_stack = uf_raca.sort_values("pct_negros_pardos", ascending=False).set_index("UF")

fig, ax = plt.subplots(figsize=(14, 7))
bottom = np.zeros(len(uf_stack))

for r in racas_disp:
    col = f"pct_{r}"
    vals = uf_stack[col].fillna(0).values
    ax.bar(uf_stack.index, vals, bottom=bottom,
           color=CORES_RACA[r], edgecolor="white",
           linewidth=0.5, label=r, width=0.8)
    bottom += vals

# Destacar MG
if "MG" in uf_stack.index:
    idx_mg = list(uf_stack.index).index("MG")
    ax.axvline(idx_mg, color="#C0392B", lw=2.5, ls="--", alpha=0.7)
    ax.text(idx_mg + 0.15, 95, "MG", color="#C0392B",
            fontsize=10, fontweight="bold")

ax.axhline(100, color="#333", lw=0.8, ls="--")
ax.set_ylabel("Composicao racial (%)")
ax.set_xlabel("Estado (ordenado por % pretos+pardos)")
ax.set_title("Composicao racial da populacao prisional por estado\n"
             "Ordenado por maior proporcao de pretos+pardos", fontsize=13)
ax.legend(loc="lower right", fontsize=9)
ax.set_ylim(0, 115)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
print("Grafico 3 salvo.")

# ─────────────────────────────────────────
# GRAFICO 4 — MG detalhado vs Brasil
# ─────────────────────────────────────────
racas_comp = ["Branca","Preta","Parda","Amarela","Indigena"]
racas_comp = [r for r in racas_comp if f"pct_{r}" in uf_raca.columns]

pct_mg     = [mg[f"pct_{r}"] for r in racas_comp]
pct_brasil = [pct[r] for r in racas_comp]

x     = np.arange(len(racas_comp))
width = 0.35

fig, ax = plt.subplots(figsize=(9, 5))
b1 = ax.bar(x - width/2, pct_brasil, width, label="Brasil",
            color="#378ADD", edgecolor="white")
b2 = ax.bar(x + width/2, pct_mg, width, label="Minas Gerais",
            color="#C0392B", edgecolor="white")

for bar in [*b1, *b2]:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.5,
            f"{bar.get_height():.1f}%",
            ha="center", fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(racas_comp)
ax.set_ylabel("% da populacao prisional")
ax.set_title("Composicao racial — MG vs Brasil\n"
             "Populacao prisional", fontsize=13)
ax.legend()
plt.tight_layout()
plt.show()
print("Grafico 4 salvo.")