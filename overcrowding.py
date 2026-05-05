import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from loadNclean import UF_REGIAO

sns.set_theme(style="whitegrid")
plt.rcParams["font.family"] = "DejaVu Sans"

# ─────────────────────────────────────────
# CARREGAR DADOS LIMPOS
# ─────────────────────────────────────────
df       = pd.read_csv("sisdepen_limpo.csv", low_memory=False)
resumo   = pd.read_csv("sisdepen_resumo_uf.csv")

# Garantir tipos
resumo["taxa_ocupacao_media"] = pd.to_numeric(resumo["taxa_ocupacao_media"], errors="coerce")
resumo["pct_superlotados"]    = pd.to_numeric(resumo["pct_superlotados"],    errors="coerce")
resumo["populacao_total"]     = pd.to_numeric(resumo["populacao_total"],     errors="coerce")
resumo["capacidade_total"]    = pd.to_numeric(resumo["capacidade_total"],    errors="coerce")

# ─────────────────────────────────────────
# 1. RANKING DE SUPERLOTACAO POR ESTADO
# ─────────────────────────────────────────
resumo_sorted = resumo.sort_values("taxa_ocupacao_media", ascending=True)

# Cores por regiao
cores_regiao = {
    "Norte"       : "#5DCAA5",
    "Nordeste"    : "#378ADD",
    "Centro-Oeste": "#F0A500",
    "Sudeste"     : "#D85A30",
    "Sul"         : "#7F77DD",
    "N/A"         : "#95A5A6",
}
cores = [cores_regiao.get(r, "#95A5A6") for r in resumo_sorted["regiao"]]
cores_mg = ["#C0392B" if uf == "MG" else c
            for uf, c in zip(resumo_sorted["UF"], cores)]

fig, ax = plt.subplots(figsize=(10, 10))
bars = ax.barh(resumo_sorted["UF"], resumo_sorted["taxa_ocupacao_media"],
               color=cores_mg, edgecolor="white", height=0.7)

# Linha de 100% (capacidade plena)
ax.axvline(100, color="#333333", ls="--", lw=1.5, label="Capacidade plena (100%)")

# Anotar valores
for bar, val, uf in zip(bars, resumo_sorted["taxa_ocupacao_media"], resumo_sorted["UF"]):
    cor_texto = "white" if val > 60 else "#333333"
    ax.text(bar.get_width() - 3, bar.get_y() + bar.get_height() / 2,
            f"{val:.0f}%", va="center", ha="right",
            fontsize=9, fontweight="bold", color=cor_texto)

# Legenda de regioes
patches = [mpatches.Patch(color=c, label=r)
           for r, c in cores_regiao.items() if r != "N/A"]
patches.append(mpatches.Patch(color="#C0392B", label="Minas Gerais"))
ax.legend(handles=patches, loc="lower right", fontsize=9)

ax.set_xlabel("Taxa de ocupação (%)")
ax.set_title("Taxa de ocupação do sistema prisional por estado\n"
             "Brasil — SISDEPEN 2016-2025", fontsize=13)
plt.tight_layout()
plt.show()
print("Gráfico 1 salvo: superlotacao_ranking.png")

# ─────────────────────────────────────────
# 2. MG vs MEDIA NACIONAL E SUDESTE
# ─────────────────────────────────────────
media_nacional = resumo["taxa_ocupacao_media"].mean()
media_sudeste  = resumo[resumo["regiao"] == "Sudeste"]["taxa_ocupacao_media"].mean()
taxa_mg        = resumo[resumo["UF"] == "MG"]["taxa_ocupacao_media"].values[0]

comparativos = {
    "Média\nNacional": media_nacional,
    "Média\nSudeste" : media_sudeste,
    "Minas\nGerais"  : taxa_mg,
}

cores_comp = ["#378ADD", "#F0A500", "#C0392B"]

fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(comparativos.keys(), comparativos.values(),
              color=cores_comp, edgecolor="white", width=0.5)

ax.axhline(100, color="#333333", ls="--", lw=1.5, label="Capacidade plena (100%)")

for bar, val in zip(bars, comparativos.values()):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 2,
            f"{val:.1f}%", ha="center", fontsize=12, fontweight="bold")

ax.set_ylabel("Taxa de ocupação (%)")
ax.set_ylim(0, max(comparativos.values()) * 1.2)
ax.set_title("MG vs média nacional e regional\nTaxa de ocupação prisional", fontsize=13)
ax.legend()
plt.tight_layout()
plt.show()
print("Gráfico 2 salvo: superlotacao_mg_vs_brasil.png")

print(f"\n--- Comparativo ---")
print(f"Média nacional:  {media_nacional:.1f}%")
print(f"Média Sudeste:   {media_sudeste:.1f}%")
print(f"Minas Gerais:    {taxa_mg:.1f}%")
print(f"MG acima da média nacional: +{taxa_mg - media_nacional:.1f} p.p.")

# ─────────────────────────────────────────
# 3. EVOLUCAO TEMPORAL DE MG
# ─────────────────────────────────────────
df["Ano"] = pd.to_numeric(df["Ano"], errors="coerce")
df["taxa_ocupacao"] = pd.to_numeric(df["taxa_ocupacao"], errors="coerce")

# Media de ocupacao por ano — MG vs Brasil
evolucao_mg = (df[df["UF"] == "MG"]
               .groupby("Ano")["taxa_ocupacao"]
               .mean().reset_index())

evolucao_br = (df.groupby("Ano")["taxa_ocupacao"]
               .mean().reset_index())

fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(evolucao_br["Ano"], evolucao_br["taxa_ocupacao"],
        marker="o", lw=2, color="#378ADD", label="Media Brasil")
ax.plot(evolucao_mg["Ano"], evolucao_mg["taxa_ocupacao"],
        marker="o", lw=2.5, color="#C0392B", label="Minas Gerais")
ax.axhline(100, color="#333333", ls="--", lw=1.2, label="Capacidade plena (100%)")
ax.fill_between(evolucao_mg["Ano"], evolucao_mg["taxa_ocupacao"],
                100, where=evolucao_mg["taxa_ocupacao"] > 100,
                alpha=0.1, color="#C0392B", label="Zona de superlotacao MG")

ax.set_xlabel("Ano")
ax.set_ylabel("Taxa média de ocupação (%)")
ax.set_title("Evolução da taxa de ocupação — MG vs Brasil\n2016-2025", fontsize=13)
ax.legend()
ax.set_xticks(evolucao_br["Ano"].dropna().astype(int).unique())
plt.tight_layout()
plt.show()
print("Grafico 3 salvo: superlotacao_evolucao.png")

# ─────────────────────────────────────────
# 4. DEFICIT DE VAGAS POR REGIAO
# ─────────────────────────────────────────
deficit_regiao = (resumo.groupby("regiao")
                  .agg(populacao=("populacao_total","sum"),
                       capacidade=("capacidade_total","sum"))
                  .reset_index())
deficit_regiao["deficit"] = deficit_regiao["populacao"] - deficit_regiao["capacidade"]
deficit_regiao["deficit_pct"] = (deficit_regiao["deficit"]
                                  / deficit_regiao["capacidade"] * 100).round(1)
deficit_regiao = deficit_regiao.sort_values("deficit", ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Deficit absoluto
cores_def = [cores_regiao.get(r, "#95A5A6") for r in deficit_regiao["regiao"]]
axes[0].bar(deficit_regiao["regiao"],
            deficit_regiao["deficit"] / 1000,
            color=cores_def, edgecolor="white")
for i, (val, reg) in enumerate(zip(deficit_regiao["deficit"] / 1000,
                                    deficit_regiao["regiao"])):
    axes[0].text(i, val + 5, f"{val:.0f}k", ha="center", fontsize=10, fontweight="bold")
axes[0].set_ylabel("Déficit de vagas (milhares)")
axes[0].set_title("Déficit absoluto por região")

# Deficit percentual
axes[1].bar(deficit_regiao["regiao"],
            deficit_regiao["deficit_pct"],
            color=cores_def, edgecolor="white")
for i, val in enumerate(deficit_regiao["deficit_pct"]):
    axes[1].text(i, val + 1, f"{val:.0f}%", ha="center", fontsize=10, fontweight="bold")
axes[1].set_ylabel("Déficit em relacao a capacidade (%)")
axes[1].set_title("Déficit percentual por regiao")

plt.suptitle("Déficit de vagas no sistema prisional — por região\nBrasil — SISDEPEN",
             fontsize=13)
plt.tight_layout()
plt.show()
print("Grafico 4 salvo: superlotacao_deficit_regiao.png")

# ─────────────────────────────────────────
# 5. RESUMO NUMERICO
# ─────────────────────────────────────────
pop_total  = resumo["populacao_total"].sum()
cap_total  = resumo["capacidade_total"].sum()
deficit    = pop_total - cap_total
pct_super  = (resumo["superlotados"].sum()
              / resumo["n_estabelecimentos"].sum() * 100)

mg = resumo[resumo["UF"] == "MG"].iloc[0]

print("\n=== RESUMO NACIONAL ===")
print(f"População prisional total: {pop_total:,.0f}")
print(f"Capacidade total:          {cap_total:,.0f}")
print(f"Deficit de vagas:          {deficit:,.0f}")
print(f"% estabelecimentos super.: {pct_super:.1f}%")
print(f"\n=== MINAS GERAIS ===")
print(f"População:   {mg['populacao_total']:,.0f}")
print(f"Capacidade:  {mg['capacidade_total']:,.0f}")
print(f"Deficit MG:  {mg['populacao_total'] - mg['capacidade_total']:,.0f} vagas")
print(f"Ocupação:    {mg['taxa_ocupacao_media']:.1f}%")
print(f"% super.:    {mg['pct_superlotados']:.1f}%")