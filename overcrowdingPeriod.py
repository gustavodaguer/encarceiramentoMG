import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")
plt.rcParams["font.family"] = "DejaVu Sans"

# ─────────────────────────────────────────
# CARREGAR E PREPARAR
# ─────────────────────────────────────────
df = pd.read_csv("sisdepen_limpo.csv", low_memory=False)
df["Ano"]           = pd.to_numeric(df["Ano"],           errors="coerce")
df["taxa_ocupacao"] = pd.to_numeric(df["taxa_ocupacao"], errors="coerce")

# Media nacional por ano
media_ano = (df.groupby("Ano")["taxa_ocupacao"]
               .mean()
               .dropna()
               .sort_index())

anos_disp = sorted(media_ano.index.astype(int).tolist())
print(f"Anos disponíveis: {anos_disp}")
print(f"Media por ano:\n{media_ano.round(1).to_string()}")

# ─────────────────────────────────────────
# DETECCAO AUTOMATICA DE PICO E QUEDA
# ─────────────────────────────────────────

# Ano com maior taxa (pico)
ano_pico  = int(media_ano.idxmax())
taxa_pico = media_ano[ano_pico]

# Variacao ano a ano
variacao_anual = media_ano.diff().dropna()

# Maior aumento e maior queda
ano_maior_aumento   = int(variacao_anual.idxmax())
var_maior_aumento   = variacao_anual[ano_maior_aumento]
ano_anterior_aumento = ano_maior_aumento - 1

ano_maior_queda     = int(variacao_anual.idxmin())
var_maior_queda     = variacao_anual[ano_maior_queda]
ano_anterior_queda  = ano_maior_queda - 1

print(f"\n=== DETECCAO AUTOMATICA ===")
print(f"Pico de superlotacao:  {ano_pico} ({taxa_pico:.1f}%)")
print(f"Maior aumento:         {ano_anterior_aumento} -> {ano_maior_aumento} "
      f"(+{var_maior_aumento:.1f} p.p.)")
print(f"Maior queda:           {ano_anterior_queda} -> {ano_maior_queda} "
      f"({var_maior_queda:.1f} p.p.)")

# ─────────────────────────────────────────
# VARIACAO POR ESTADO
# ─────────────────────────────────────────
evolucao_uf = (df.groupby(["UF","Ano"])["taxa_ocupacao"]
               .mean()
               .unstack("Ano")
               .round(1))

if (ano_anterior_aumento in evolucao_uf.columns and
        ano_maior_aumento in evolucao_uf.columns):
    evolucao_uf["var_aumento"] = (
        evolucao_uf[ano_maior_aumento] - evolucao_uf[ano_anterior_aumento]
    ).round(1)

if (ano_anterior_queda in evolucao_uf.columns and
        ano_maior_queda in evolucao_uf.columns):
    evolucao_uf["var_queda"] = (
        evolucao_uf[ano_maior_queda] - evolucao_uf[ano_anterior_queda]
    ).round(1)

print(f"\n=== TOP 10 MAIOR AUMENTO "
      f"({ano_anterior_aumento}->{ano_maior_aumento}) ===")
if "var_aumento" in evolucao_uf.columns:
    print(evolucao_uf["var_aumento"].sort_values(ascending=False).head(10))

print(f"\n=== TOP 10 MAIOR QUEDA "
      f"({ano_anterior_queda}->{ano_maior_queda}) ===")
if "var_queda" in evolucao_uf.columns:
    print(evolucao_uf["var_queda"].sort_values().head(10))

print(f"\n=== TABELA COMPLETA {anos_disp[0]}-{anos_disp[-1]} ===")
print(evolucao_uf[anos_disp].to_string())

# ─────────────────────────────────────────
# GRAFICO 1 — Evolucao nacional + MG
# ─────────────────────────────────────────
mg_ano = (df[df["UF"] == "MG"]
          .groupby("Ano")["taxa_ocupacao"]
          .mean()
          .dropna()
          .sort_index())

fig, ax = plt.subplots(figsize=(11, 5))

ax.plot(media_ano.index, media_ano.values,
        marker="o", lw=2, color="#378ADD", label="Media Brasil")
ax.plot(mg_ano.index, mg_ano.values,
        marker="o", lw=2.5, color="#C0392B", label="Minas Gerais")
ax.axhline(100, color="#333", ls="--", lw=1.2, label="Capacidade plena (100%)")

ax.axvspan(ano_anterior_aumento, ano_maior_aumento,
           alpha=0.08, color="#D85A30",
           label=f"Maior aumento ({ano_anterior_aumento}-{ano_maior_aumento})")
ax.axvspan(ano_anterior_queda, ano_maior_queda,
           alpha=0.08, color="#378ADD",
           label=f"Maior queda ({ano_anterior_queda}-{ano_maior_queda})")

ax.annotate(f"Pico: {taxa_pico:.0f}%",
            xy=(ano_pico, taxa_pico),
            xytext=(ano_pico + 0.3, taxa_pico + 5),
            fontsize=10, color="#D85A30",
            arrowprops=dict(arrowstyle="->", color="#D85A30"))

ax.set_xticks(anos_disp)
ax.set_xlabel("Ano")
ax.set_ylabel("Taxa media de ocupacao (%)")
ax.set_title(f"Evolucao da superlotacao — MG vs Brasil\n"
             f"Pico em {ano_pico}, maior queda em {ano_maior_queda}",
             fontsize=13)
ax.legend(fontsize=9)
plt.tight_layout()
plt.show()
print("Grafico 1 salvo.")

# ─────────────────────────────────────────
# GRAFICO 2 — Top 10 maior aumento
# ─────────────────────────────────────────
if "var_aumento" in evolucao_uf.columns:
    top_aum = (evolucao_uf["var_aumento"]
               .dropna()
               .sort_values(ascending=False)
               .head(10)
               .reset_index()
               .sort_values("var_aumento", ascending=True))
    top_aum.columns = ["UF","variacao"]

    cores = ["#C0392B" if uf == "MG" else "#E05A20"
             for uf in top_aum["UF"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(top_aum["UF"], top_aum["variacao"],
                   color=cores, edgecolor="white", height=0.6)
    for bar, val in zip(bars, top_aum["variacao"]):
        sinal = "+" if val >= 0 else ""
        ax.text(bar.get_width() + 0.3,
                bar.get_y() + bar.get_height() / 2,
                f"{sinal}{val:.1f} p.p.", va="center", fontsize=10)
    ax.set_xlabel("Variacao na taxa de ocupacao (p.p.)")
    ax.set_title(f"Top 10 estados com maior aumento de superlotacao\n"
                 f"{ano_anterior_aumento} -> {ano_maior_aumento}", fontsize=13)
    ax.set_xlim(0, top_aum["variacao"].max() * 1.35)
    plt.tight_layout()
    plt.show()
    print("Grafico 2 salvo.")

# ─────────────────────────────────────────
# GRAFICO 3 — Top 10 maior queda
# ─────────────────────────────────────────
if "var_queda" in evolucao_uf.columns:
    top_que = (evolucao_uf["var_queda"]
               .dropna()
               .sort_values(ascending=True)
               .head(10)
               .reset_index()
               .sort_values("var_queda", ascending=False))
    top_que.columns = ["UF","variacao"]

    cores_q = ["#C0392B" if uf == "MG" else "#378ADD"
               for uf in top_que["UF"]]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.barh(top_que["UF"], top_que["variacao"].abs(),
                   color=cores_q, edgecolor="white", height=0.6)
    for bar, val in zip(bars, top_que["variacao"]):
        ax.text(bar.get_width() + 0.3,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1f} p.p.", va="center", fontsize=10)
    ax.set_xlabel("Reducao na taxa de ocupacao (p.p.)")
    ax.set_title(f"Top 10 estados com maior reducao de superlotacao\n"
                 f"{ano_anterior_queda} -> {ano_maior_queda}", fontsize=13)
    ax.set_xlim(0, top_que["variacao"].abs().max() * 1.35)
    plt.tight_layout()
    plt.show()
    print("Grafico 3 salvo.")

# ─────────────────────────────────────────
# GRAFICO 4 — Heatmap UF x Ano
# ─────────────────────────────────────────
heatmap_data = evolucao_uf[anos_disp].copy()
heatmap_data["media"] = heatmap_data.mean(axis=1)
heatmap_data = (heatmap_data
                .sort_values("media", ascending=False)
                .drop("media", axis=1))

fig, ax = plt.subplots(figsize=(11, 10))
sns.heatmap(
    heatmap_data,
    annot=True, fmt=".0f",
    cmap="YlOrRd",
    linewidths=0.5,
    cbar_kws={"label": "Taxa de ocupacao (%)"},
    ax=ax
)

# Destacar linha MG
if "MG" in heatmap_data.index:
    idx_mg = list(heatmap_data.index).index("MG")
    ax.add_patch(plt.Rectangle(
        (0, idx_mg), len(anos_disp), 1,
        fill=False, edgecolor="#C0392B", lw=3
    ))

# Destacar coluna do pico e da maior queda
for i, ano in enumerate(heatmap_data.columns):
    if int(ano) == ano_pico:
        ax.add_patch(plt.Rectangle(
            (i, 0), 1, len(heatmap_data),
            fill=False, edgecolor="#D85A30", lw=2.5
        ))
    if int(ano) == ano_maior_queda:
        ax.add_patch(plt.Rectangle(
            (i, 0), 1, len(heatmap_data),
            fill=False, edgecolor="#378ADD", lw=2.5
        ))

ax.set_title(
    f"Taxa de ocupacao por estado e ano\n"
    f"Pico: {ano_pico} (laranja) | Maior queda: {ano_maior_queda} (azul) | "
    f"MG em vermelho",
    fontsize=12
)
ax.set_xlabel("Ano")
ax.set_ylabel("Estado")
plt.tight_layout()
plt.show()
print("Grafico 4 salvo.")