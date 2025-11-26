"""
Problema de Bin Packing com Pyomo (Modelagem em Programação Matemática)

- Lê itens e pesos do arquivo CSV 'itens_100.csv' (colunas: 'item' e 'peso').
- Capacidade de cada caixa = 10 kg.
- Objetivo: minimizar o número de caixas usadas.

Restrições BÁSICAS (sempre presentes):
  (1) Cada item deve ir exatamente para uma caixa.
  (2) Peso total em cada caixa <= capacidade * y_caixa.

Restrições ADICIONAIS (opcionais):
  (3) No máximo 3 itens por caixa.
  (4) Caixa usada deve ter pelo menos 60% da capacidade (60% de preenchimento).

Modos de execução:
  - python bin_packing.py basico
  - python bin_packing.py adicionais
  - python bin_packing.py ambos      (padrão se não passar nada)
"""

import sys
from typing import Dict, List, Tuple, Optional

import pandas as pd
import pyomo.environ as pyo
from pyomo.opt import TerminationCondition


# =========================================================
# 1) Leitura dos dados (CSV)
# =========================================================

def carregar_itens_csv(caminho_csv: str = "itens_100.csv") -> Tuple[List[int], Dict[int, float]]:
    """
    Lê o arquivo CSV com colunas 'item' e 'peso' e devolve:
    - lista de IDs de itens (inteiros)
    - dicionário {id_item: peso}
    """
    df = pd.read_csv(caminho_csv)

    colunas_esperadas = {"item", "peso"}
    if not colunas_esperadas.issubset(df.columns):
        raise ValueError(
            f"CSV deve conter as colunas {colunas_esperadas}, "
            f"mas encontrei {set(df.columns)}."
        )

    # Garante tipos consistentes
    df["item"] = df["item"].astype(int)
    df["peso"] = df["peso"].astype(float)

    lista_itens = df["item"].tolist()
    pesos = dict(zip(df["item"], df["peso"]))

    return lista_itens, pesos


# =========================================================
# 2) Construção do modelo (básicas + adicionais opcionais)
# =========================================================

def construir_modelo(
    lista_itens: List[int],
    pesos_por_item: Dict[int, float],
    capacidade_caixa: float = 10.0,
    max_itens_por_caixa: Optional[int] = None,
    min_taxa_preenchimento: Optional[float] = None,
) -> pyo.ConcreteModel:
    """
    Constrói e retorna um modelo Pyomo para o problema de bin packing.

    Parâmetros:
    - lista_itens: lista com IDs dos itens (ex.: [1, 2, 3, ...]).
    - pesos_por_item: dicionário {id_item: peso}.
    - capacidade_caixa: capacidade máxima de cada caixa.
    - max_itens_por_caixa: se informado, ativa restrição adicional (máx. itens).
    - min_taxa_preenchimento: se informado, ativa restrição de preenchimento mínimo.

    Retorna:
    - model: objeto pyo.ConcreteModel pronto para ser resolvido.
    """
    model = pyo.ConcreteModel()

    # Conjunto de itens
    model.itens = pyo.Set(initialize=lista_itens)

    # Limite superior de caixas: no pior caso, 1 item por caixa
    numero_itens = len(lista_itens)
    model.caixas = pyo.Set(initialize=list(range(1, numero_itens + 1)))

    # Parâmetro de peso
    model.peso = pyo.Param(
        model.itens,
        initialize=pesos_por_item,
        within=pyo.NonNegativeReals,
        doc="Peso de cada item"
    )

    # Variáveis binárias:
    # x[i,j] = 1 se o item i está na caixa j
    # y[j]   = 1 se a caixa j é usada
    model.x = pyo.Var(model.itens, model.caixas, domain=pyo.Binary)
    model.y = pyo.Var(model.caixas, domain=pyo.Binary)

    # -----------------------------------------------------
    # Objetivo: minimizar o número de caixas usadas
    # -----------------------------------------------------
    def objetivo_regra(m):
        return sum(m.y[j] for j in m.caixas)

    model.objetivo = pyo.Objective(
        rule=objetivo_regra,
        sense=pyo.minimize,
        doc="Minimizar quantidade de caixas usadas"
    )

    # -----------------------------------------------------
    # Restrições BÁSICAS
    # -----------------------------------------------------

    # (1) Cada item deve ir exatamente para uma caixa
    def cada_item_em_uma_caixa_regra(m, i):
        return sum(m.x[i, j] for j in m.caixas) == 1

    model.cada_item_em_uma_caixa = pyo.Constraint(
        model.itens,
        rule=cada_item_em_uma_caixa_regra,
        doc="Cada item é alocado exatamente em uma caixa"
    )

    # (2) Capacidade da caixa
    def capacidade_caixa_regra(m, j):
        return sum(m.peso[i] * m.x[i, j] for i in m.itens) <= capacidade_caixa * m.y[j]

    model.capacidade_caixa = pyo.Constraint(
        model.caixas,
        rule=capacidade_caixa_regra,
        doc="Peso total na caixa não pode ultrapassar a capacidade"
    )

    # -----------------------------------------------------
    # Restrições ADICIONAIS (opcionais)
    # -----------------------------------------------------

    # (3) Máximo de itens por caixa
    if max_itens_por_caixa is not None:
        def max_itens_por_caixa_regra(m, j):
            return sum(m.x[i, j] for i in m.itens) <= max_itens_por_caixa * m.y[j]

        model.max_itens_por_caixa = pyo.Constraint(
            model.caixas,
            rule=max_itens_por_caixa_regra,
            doc="Limite máximo de itens por caixa"
        )

    # (4) Mínima taxa de preenchimento (em peso)
    if min_taxa_preenchimento is not None:
        peso_minimo = min_taxa_preenchimento * capacidade_caixa

        def preenchimento_minimo_regra(m, j):
            # Se y[j] = 0, vira soma >= 0 → sempre satisfeita
            return sum(m.peso[i] * m.x[i, j] for i in m.itens) >= peso_minimo * m.y[j]

        model.preenchimento_minimo = pyo.Constraint(
            model.caixas,
            rule=preenchimento_minimo_regra,
            doc="Caixa usada deve ter preenchimento mínimo"
        )

    # Guardar capacidade só para uso no relatório
    model.capacidade_caixa_valor = capacidade_caixa

    return model


# =========================================================
# 3) Resolução e relatório de resultados
# =========================================================

def resolver_e_exibir(
    model: pyo.ConcreteModel,
    descricao: str,
    solver_name: str = "appsi_highs",
) -> None:
    """
    Resolve o modelo usando o solver especificado e exibe um relatório.

    Parâmetros:
    - model: modelo Pyomo construído.
    - descricao: texto identificando o cenário (ex.: "Básico").
    - solver_name: nome do solver no Pyomo (padrão: 'appsi_highs' para HiGHS).
    """
    print("\n" + "=" * 80)
    print(f"CENÁRIO: {descricao}")
    print("=" * 80)

    solver = pyo.SolverFactory(solver_name)

    if solver is None:
        raise RuntimeError(
            f"Solver '{solver_name}' não encontrado. "
            f"Instale o highspy ou use outro solver (por exemplo, 'highs' ou 'glpk')."
        )

    resultado = solver.solve(model, tee=False)

    print("Status do solver:", resultado.solver.status)
    print("Condição de término:", resultado.solver.termination_condition)

    if resultado.solver.termination_condition not in {
        TerminationCondition.optimal,
        TerminationCondition.feasible,
    }:
        print("Modelo não retornou solução ótima/viável. Interrompendo relatório.")
        return

    capacidade = float(model.capacidade_caixa_valor)

    # Caixas usadas (y[j] ≈ 1)
    caixas_usadas = [
        j for j in model.caixas
        if pyo.value(model.y[j]) > 0.5
    ]

    print(f"\nNúmero de caixas usadas: {len(caixas_usadas)}")

    # Detalhar cada caixa
    for j in caixas_usadas:
        itens_na_caixa = []
        pesos_itens_na_caixa = []
        peso_total = 0.0

        for i in model.itens:
            if pyo.value(model.x[i, j]) > 0.5:
                itens_na_caixa.append(int(i))
                peso_item = float(pyo.value(model.peso[i]))
                pesos_itens_na_caixa.append(peso_item)
                peso_total += peso_item

        taxa_preenchimento = peso_total / capacidade if capacidade > 0 else 0.0

        print(f"\nCaixa {j}:")
        print(f"  Itens: {itens_na_caixa}")
        print(f"  Pesos dos itens: {pesos_itens_na_caixa}")
        print(f"  Peso total: {peso_total:.2f}")
        print(f"  Taxa de preenchimento: {taxa_preenchimento * 100:.1f}%")

    print("\nFim do relatório deste cenário.\n")


# =========================================================
# 4) Função principal (escolha de modo via linha de comando)
# =========================================================

def main():
    # Lê argumento de modo, se existir
    modos_validos = {"basico", "adicionais", "ambos"}

    if len(sys.argv) >= 2:
        modo = sys.argv[1].lower()
        if modo not in modos_validos:
            print(f"Modo inválido: {modo}")
            print("Use: basico | adicionais | ambos")
            return
    else:
        # Se não passar nada, roda os dois cenários
        modo = "ambos"

    # 1) Carregar dados do CSV
    itens, pesos = carregar_itens_csv("itens_100.csv")

    # 2) Montar e resolver conforme modo desejado
    if modo in {"basico", "ambos"}:
        modelo_basico = construir_modelo(
            lista_itens=itens,
            pesos_por_item=pesos,
            capacidade_caixa=10.0,
            max_itens_por_caixa=None,
            min_taxa_preenchimento=None,
        )

        resolver_e_exibir(
            modelo_basico,
            descricao="Apenas restrições BÁSICAS",
            solver_name="appsi_highs",
        )

    if modo in {"adicionais", "ambos"}:
        modelo_com_adicionais = construir_modelo(
            lista_itens=itens,
            pesos_por_item=pesos,
            capacidade_caixa=10.0,
            max_itens_por_caixa=3,
            min_taxa_preenchimento=0.60,
        )

        resolver_e_exibir(
            modelo_com_adicionais,
            descricao="BÁSICAS + ADICIONAIS (máx 3 itens / caixa e ≥ 60% de preenchimento)",
            solver_name="appsi_highs",
        )


if __name__ == "__main__":
    main()
