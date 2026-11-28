"""Follow-on stock offerings (docs/superpowers/specs/2026-11-28-ofertas-acoes-design.md)."""

import numpy as np
import pandas as pd
import pytest

RAIZES = pd.DataFrame({"code_cvm": ["1", "2", "3"], "cnpj_root": ["11111111", "22222222", "33333333"]})
EMISSORES = pd.DataFrame({"issuer": ["AAAA", "BBBB", "CCCC"], "code_cvm": ["1", "2", "3"]})


def _distrib() -> pd.DataFrame:
    base = {"Tipo_Ativo": "AÇÕES ORDINÁRIAS", "Tipo_Oferta": "Primária", "Oferta_Inicial": "N",
            "Rito_Oferta": "ICVM 400 (com registro)", "Data_Registro_Oferta": "2012-03-05",
            "Data_Dispensa_Oferta": None, "Data_Inicio_Oferta": None, "CNPJ_Emissor": "11.111.111/0001-01"}
    linhas = [base,
              {**base, "Tipo_Oferta": "Secundária"},                                    # secondary only: out
              {**base, "Oferta_Inicial": "S"},                                          # IPO flag: out
              {**base, "Tipo_Ativo": "DEBÊNTURES SIMPLES"},                             # not stock: out
              {**base, "Rito_Oferta": "ICVM 476", "Data_Registro_Oferta": None, "Data_Inicio_Oferta": "2019-06-10",
               "Oferta_Inicial": None, "CNPJ_Emissor": "22.222.222/0001-02", "Tipo_Oferta": "Mista"},
              {**base, "Rito_Oferta": "ICVM 400 (dispensada de registro)", "Data_Registro_Oferta": None,
               "Data_Dispensa_Oferta": "2008-01-15", "CNPJ_Emissor": "99.999.999/0001-09"}]   # unmapped: out
    return pd.DataFrame(linhas)


def _r160() -> pd.DataFrame:
    base = {"Valor_Mobiliario": "Ações", "Tipo_requerimento": "OPD Aut Profissional - com bookbuilding",
            "Tipo_Oferta": "PRIMARIA", "Oferta_inicial": "N", "Data_Registro": "2024-02-20",
            "CNPJ_Emissor": "33.333.333/0001-03"}
    return pd.DataFrame([base, {**base, "Tipo_requerimento": "OPA Aut - Ofertante (terceiro) - Pagamento 100% em dinheiro"},
                         {**base, "Valor_Mobiliario": "Debêntures"}])


def test_offerings_keep_new_share_stock_deals_by_their_information_date_and_map_the_issuer():
    from core.ofertas import eventos_de_ofertas
    eventos = eventos_de_ofertas(_distrib(), _r160(), RAIZES, EMISSORES)
    assert eventos.to_dict("records") == [
        {"issuer": "AAAA", "informacao": pd.Timestamp("2012-03-05")},
        {"issuer": "BBBB", "informacao": pd.Timestamp("2019-06-10")},
        {"issuer": "CCCC", "informacao": pd.Timestamp("2024-02-20")}]


def _precos(colunas: dict[str, float], sessoes: int = 700, inicio: str = "2010-01-04") -> pd.DataFrame:
    datas = pd.bdate_range(inicio, periods=sessoes)
    return pd.DataFrame({papel: 10.0 * (1.0 + taxa) ** np.arange(sessoes) for papel, taxa in colunas.items()},
                        index=datas)


def test_the_entry_is_the_next_session_and_needs_a_year_of_listing_and_one_deal_per_63_sessions():
    from core.ofertas import com_entrada
    precos = _precos({"AAAA3": 0.0, "BBBB3": 0.0})
    precos.loc[:precos.index[400], "BBBB3"] = np.nan                    # BBBB listed at session 401
    eventos = pd.DataFrame({"issuer": ["AAAA", "AAAA", "AAAA", "BBBB"],
                            "informacao": [precos.index[300], precos.index[330], precos.index[500],
                                           precos.index[450]]})
    saida = com_entrada(eventos, precos)
    assert saida["entrada"].tolist() == [precos.index[301], precos.index[501]]     # 331 within 63 of 301; BBBB new
    assert saida["issuer"].tolist() == ["AAAA", "AAAA"]


def test_the_abnormal_return_is_the_issuers_return_minus_the_months_equal_weighted_universe():
    from core.ofertas import retornos_anormais
    precos = _precos({"AAAA3": -0.001, "BBBB3": 0.001, "CCCC3": 0.0})
    entrada = precos.index[100]
    universo = pd.DataFrame({"month": entrada.to_period("M").to_timestamp(), "security": ["AAAA3", "BBBB3", "CCCC3"]})
    saida = retornos_anormais(pd.DataFrame({"issuer": ["AAAA"], "entrada": [entrada]}), precos, universo, janela=252)
    a, b = 0.999**252 - 1.0, 1.001**252 - 1.0
    assert saida["anormal"].iloc[0] == pytest.approx(a - (a + b + 0.0) / 3.0)


def test_the_newey_west_t_of_the_mean_matches_statsmodels():
    import statsmodels.api as sm
    from core.ofertas import t_newey_west
    serie = pd.Series(np.random.default_rng(5).normal(0.01, 0.05, 150)).rolling(6, min_periods=1).mean()
    ajuste = sm.OLS(serie.to_numpy(), np.ones(len(serie))).fit(cov_type="HAC", cov_kwds={"maxlags": 12,
                                                                                        "use_correction": False})
    assert t_newey_west(serie, 12) == pytest.approx(float(ajuste.tvalues[0]), rel=1e-9)


def test_the_veto_removes_issuers_with_an_entry_in_the_last_252_sessions_before_the_composite_rule():
    from core.ofertas import estrategia_sem_ofertas
    nomes = [f"{letra * 4}3" for letra in "ABCDEFGH"]
    precos = _precos({papel: 0.0 for papel in nomes}, sessoes=400)
    treino = pd.DataFrame(np.random.default_rng(6).normal(0.0, 0.01, (400, 8)), index=precos.index, columns=nomes)
    notas = dict(zip(nomes, [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0]))
    nota = lambda mes, candidatos: pd.Series(notas).reindex(list(candidatos))      # noqa: E731
    setores = dict(zip(nomes, [f"S{i}" for i in range(8)]))
    eventos = pd.DataFrame({"issuer": ["AAAA", "CCCC"], "entrada": [precos.index[300], precos.index[100]]})
    pesos = estrategia_sem_ofertas(nota, eventos, setores, nomes=6, por_setor=1)(treino)
    # AAAA's entry is inside the 252 sessions before the decision (session 399); CCCC's is older and stays
    assert sorted(pesos.index) == ["BBBB3", "CCCC3", "DDDD3", "EEEE3", "FFFF3", "GGGG3"]
