"""App inteiro via AppTest, SEM rede: os carregadores de ``ui.servicos`` viram dados sintéticos."""

import re
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from assets import BENCHMARK_ACOES, get_tickers_by_setor
from core import market_data
from core.simulador import Painel
from ui import servicos

APP = Path(__file__).resolve().parent.parent / "app.py"
# 35 stocks in 4 sectors: the frontier is feasible with the 30% sector cap and solves in seconds.
SETOR_PEQUENO = "Tecnologia da Informação"
SETORES_DO_TESTE = [SETOR_PEQUENO, "Telecomunicações", "Petróleo, Gás e Biocombustíveis", "Materiais Básicos"]
TIMEOUT_S = 300
CARREGAR_COTACOES_REAL = servicos.carregar_cotacoes      # guardada antes de a fixture trocá-la


def _datas_sinteticas(anos: int, dia: date) -> pd.DatetimeIndex:
    return pd.bdate_range(end=pd.Timestamp(dia), periods=anos * 252 + 10)


def _precos_sinteticos(tickers: tuple[str, ...], anos: int, dia: date, versao_dados: int) -> market_data.DadosPrecos:
    gerador = np.random.default_rng(7)
    datas = _datas_sinteticas(anos, dia)
    retornos = gerador.normal(0.0006, 0.015, size=(len(datas), len(tickers)))
    # Perto de R$ 10, como boa parte das ações da B3: 2 unidades cabem no teto mesmo com R$ 500 a investir.
    precos = pd.DataFrame(10 * np.cumprod(1 + retornos, axis=0), index=datas, columns=list(tickers))
    return market_data.DadosPrecos(precos)


def _cdi_sintetico(anos: int, dia: date) -> pd.Series:
    return pd.Series(0.0005, index=pd.bdate_range(end=pd.Timestamp(dia), periods=900))


def _cotacoes_sinteticas(tickers: tuple[str, ...], precos_recentes: pd.DataFrame) -> pd.DataFrame:
    """Último fechamento como 'negócio do dia', sem rede."""
    ultimos = precos_recentes.ffill().iloc[-1]
    return pd.DataFrame({"preco": ultimos.reindex(list(tickers)),
                         "horario": pd.Timestamp(precos_recentes.index[-1]),
                         "fonte": market_data.FONTE_INTRADIARIA}, index=list(tickers))


def _painel_sem_rede(monkeypatch) -> None:
    """The market panel's live loaders (Focus and BCB series) and the lake's headlines on D:, off."""
    monkeypatch.setattr(servicos, "carregar_focus", lambda dia: None)
    monkeypatch.setattr(servicos, "carregar_indicadores_bcb", lambda dia: None)
    monkeypatch.setattr(servicos, "carregar_manchetes", lambda: (None, None))
    monkeypatch.setattr(servicos, "carregar_ata_copom", lambda dia: None)
    monkeypatch.setattr(servicos, "carregar_dolar", lambda dia, quarto: None)
    monkeypatch.setattr(servicos, "carregar_desempenho", lambda tickers, dia, versao, referencia: None)
    monkeypatch.setattr(servicos, "carregar_precos_da_tabela", lambda tickers, dia, versao: _precos_sinteticos(
        tickers, 3, dia, versao).precos)


def _satelite_sintetico() -> tuple[date, pd.Series]:
    """Um registro do paper com papéis dos 4 setores do teste (Tecnologia com 2 papéis, 30%): soma 90%."""
    por_setor = [get_tickers_by_setor([setor]) for setor in SETORES_DO_TESTE]
    return date(2026, 10, 16), pd.Series({por_setor[0][0]: 0.2, por_setor[0][1]: 0.1, por_setor[1][0]: 0.2,
                                          por_setor[2][0]: 0.2, por_setor[3][0]: 0.2})


def _servicos_sinteticos(monkeypatch) -> None:
    """Every loader of ``ui.servicos`` on synthetic data: registrations, sectors, prices, CDI, Selic and quotes."""
    monkeypatch.setattr(servicos, "carregar_satelite_registrado", _satelite_sintetico)
    monkeypatch.setattr(servicos, "carregar_plano_registrado", _conservadora_sintetica)
    monkeypatch.setattr(servicos, "carregar_simulador", lambda dia, versao: _simulador_sintetico())
    monkeypatch.setattr(servicos, "carregar_conta_mt5", lambda assinatura: None)
    monkeypatch.setattr(servicos, "carregar_liquidez", lambda: None)
    monkeypatch.setattr(servicos, "carregar_precos", _precos_sinteticos)
    monkeypatch.setattr(servicos, "carregar_cdi", _cdi_sintetico)
    monkeypatch.setattr(servicos, "carregar_selic", lambda dia: market_data.TaxaSelic(0.1375, "sintética"))
    monkeypatch.setattr(servicos, "carregar_cotacoes", _cotacoes_sinteticas)
    _painel_sem_rede(monkeypatch)


@pytest.fixture
def app_padrao(monkeypatch) -> AppTest:
    """A tela como o usuário abre (sem escolher objetivo), com os 4 setores do teste."""
    _servicos_sinteticos(monkeypatch)
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT_S)
    at.run()
    return at


# ---------------------------------------------------------------- Alepha: the Conservadora as the default plan

def _conservadora_sintetica() -> tuple[date, pd.Series]:
    """A paper-v2 registration of 5 names at 20% (the per-stock cap), from the test's sectors."""
    por_setor = [get_tickers_by_setor([setor]) for setor in SETORES_DO_TESTE]
    tickers = [por_setor[0][0], por_setor[1][0], por_setor[2][0], por_setor[3][0], por_setor[3][1]]
    return date(2026, 10, 19), pd.Series(0.2, index=tickers)


def _simulador_sintetico() -> Painel:
    """The fictitious account holding the registered portfolio, next to a portfolio that stays off the screen."""
    dias = pd.to_datetime(["2026-11-03", "2026-11-04", "2026-12-16"])
    curvas = pd.DataFrame({"Composto": [9978.53, 10050.0, 10536.4], "DeepSeek": [9980.0, 9000.0, 8000.0],
                           "BOVA11": [10000.0, 9950.0, 9880.0], "Selic": [10000.0, 10005.0, 10153.0]}, index=dias)
    _, alvo = _conservadora_sintetica()
    posicoes = pd.DataFrame({"Qtd.": 73.0, "Fechamento na troca (R$)": 9.0, "Valor (R$)": 700.0, "Desde a troca": 0.05,
                             "Peso": 0.07}, index=[ticker.removesuffix(".SA") for ticker in alvo.index])
    return Painel(curvas, {"Composto": posicoes}, True)


@pytest.fixture
def app_alepha(app_padrao) -> AppTest:
    """The screen as the user opens it: a synthetic Conservadora registration and no liquidity snapshot."""
    return app_padrao


def test_the_page_explains_aleph_quant_instead_of_a_buy_plan(app_alepha):
    assert not app_alepha.exception
    # renamed "Aleph Quant" by the user on 2026-11-04 (was "Aleph Neumann", DECISOES 240 and 250)
    assert any("Aleph Quant" in t.value for t in app_alepha.title)
    # the native theme replaced the injected CSS (the user's design request of 2026-11-04)
    assert not any("<style" in m.value for m in app_alepha.markdown)
    # the user's UI list of 2026-11-04: the buy plan, the held positions and the month's tax are gone (they were empty
    # on every visit); what Aleph Quant is takes their place
    titulos = [m.value for m in app_alepha.markdown]
    assert "## O que é o Aleph Quant" in titulos
    assert not [t for t in titulos if t.startswith("### Plano de compra")]
    assert not [e for e in app_alepha.expander if "Minhas posições" in e.label or "IR do mês" in e.label]
    assert not [df for df in app_alepha.dataframe if "Ordem" in df.value.columns]
    sobre = next(m.value for m in app_alepha.markdown if "ferramenta de decisão" in m.value)
    assert all(palavra in sobre for palavra in ("Composite", "Conservadora", "ETFs", "BDRs", "B3", "dinheiro real"))


def test_no_screen_text_speaks_of_the_lake_paper_v3_decisoes_or_the_cdi(monkeypatch):
    # the user, 2026-11-04: clear words for any investor; the Selic is the only rate on the screen
    _servicos_sinteticos(monkeypatch)
    monkeypatch.setattr(servicos, "carregar_curvas_conservadora", _curvas_sinteticas)
    dias = pd.date_range("2015-01-01", "2026-10-30", freq="D")
    monkeypatch.setattr(servicos, "carregar_juros", lambda: pd.DataFrame({"CDI": 0.0004, "Selic": 0.00041}, index=dias))
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT_S)
    at.run()
    assert not at.exception
    textos = [*(m.value for m in at.markdown), *(c.value for c in at.caption), *(i.value for i in at.info),
              *(w.value for w in at.warning), *(str(df.value.columns.tolist()) for df in at.dataframe),
              *(str(f) for f in _figuras(at)), *(e.label for e in at.expander)]
    proibidas = re.compile(r"lago|paper-v3|DECISOES|CDI", re.IGNORECASE)
    achados = sorted({m.group(0) for texto in textos for m in [proibidas.search(texto)] if m})
    assert achados == []

def test_the_registered_plan_is_the_composites_last_record(tmp_path):
    from ui.servicos import carregar_plano_registrado
    arquivo = tmp_path / "composto.csv"
    arquivo.write_text("data,ticker,peso,preco\n2026-07-27,VALE3,1.0,60\n2026-10-27,PETR4,0.5,52.79\n"
                       "2026-10-27,ITSA4,0.5,13.33\n", encoding="utf-8")
    data, alvo = carregar_plano_registrado(arquivo)
    assert data == date(2026, 10, 27) and alvo.to_dict() == {"PETR4.SA": 0.5, "ITSA4.SA": 0.5}


def test_no_screen_text_call_has_two_bare_dollar_signs():
    # Streamlit renders "$...$" as LaTeX: the live app showed "R$ 10 mil ... R$ 100 mil" and "R$/US$" as math
    # (2026-10-24). Most of these texts only appear on real data, so the source is read: in every st.<text> call
    # of the app and ui/, at most one "$" may be left unescaped
    import ast
    chamadas_de_texto = {"markdown", "caption", "warning", "info", "error", "success", "write"}
    achados = []
    for arquivo in [APP, *sorted((APP.parent / "ui").glob("*.py"))]:
        for no in ast.walk(ast.parse(arquivo.read_text(encoding="utf-8"))):
            if not (isinstance(no, ast.Call) and isinstance(no.func, ast.Attribute)
                    and no.func.attr in chamadas_de_texto and no.args):
                continue
            literais = "".join(c.value for c in ast.walk(no.args[0])
                               if isinstance(c, ast.Constant) and isinstance(c.value, str))
            if len(re.findall(r"(?<!\\)\$", literais)) >= 2:
                achados.append(f"{arquivo.name}:{no.lineno}")
    assert achados == []

def test_the_sidebar_drops_the_efficient_frontier_block(monkeypatch):
    # the user, 2026-11-06: the "Fronteira eficiente" heading leaves the sidebar with the frontier section; its
    # universe and caps (sectors, US assets, cap per asset and per sector) only fed that section, so they go too
    _servicos_sinteticos(monkeypatch)
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT_S)
    at.run()
    assert not at.exception
    assert not [m for m in at.sidebar.markdown if "Fronteira" in m.value]
    chaves = {w.key for w in [*at.sidebar.slider, *at.sidebar.checkbox, *at.sidebar.selectbox,
                              *at.sidebar.segmented_control, *at.sidebar.number_input]}
    assert not chaves and not [p for p in at.pills if p.key == "setores"]
    assert not [m for m in at.sidebar.markdown if m.value == "## Estudo"]


def test_the_page_has_no_sidebar_only_the_logo_in_the_top_left_corner(monkeypatch):
    # the user, 2026-11-06: one screen; the eagle and the gold name stay in the top-left corner (``st.logo``), the
    # sidebar and its repeated "Aleph Quant" go
    _servicos_sinteticos(monkeypatch)
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT_S)
    at.run()
    assert not at.exception
    assert not at.sidebar.children                     # nothing drawn in the sidebar: Streamlit shows none
    # without a sidebar Streamlit shows ``icon_image`` in the corner: the full logo (eagle + gold name), not the icon
    assert 'st.logo(str(LOGO), icon_image=str(LOGO)' in APP.read_text(encoding="utf-8")


def _figuras(at: AppTest) -> list[str]:
    return [str(grafico.proto) for grafico in at.get("plotly_chart")]


def test_the_efficient_frontier_section_is_gone(app_padrao):
    # the user, 2026-11-06: the whole "Composite na fronteira eficiente" section leaves the page; only its weights chart
    # stays, under the Composite's quotes table
    assert not app_padrao.exception
    titulos = [m.value for m in app_padrao.markdown]
    assert "## Composite na fronteira eficiente" not in titulos
    assert not {"## Carteira de hoje", "## Walk-forward fora da amostra (líquido de custos)"} & set(titulos)
    assert not [figura for figura in _figuras(app_padrao) if "Fronteira Eficiente" in figura]
    assert not [c for c in app_padrao.caption if "Como ler" in c.value or "fronteira" in c.value.lower()]
    assert not [e for e in app_padrao.error if e.value.startswith("Fronteira inviável")]
    assert "fronteira" not in next(m.value for m in app_padrao.markdown if "ferramenta de decisão" in m.value)


def test_the_screen_drops_the_crypto_block_and_the_cvm_light_table(app_padrao):
    titulos = [m.value for m in app_padrao.markdown]
    assert "### BOVA11 e os ETFs de cripto da B3" not in titulos
    assert "#### Sinal de cada ação: fatos relevantes da CVM" not in titulos
    assert not [df for df in app_padrao.dataframe if "Fatos da CVM" in df.value.columns]


SECAO_SEM_VIES = "## Backtest sem viés de sobrevivência da Composite (BOVA11 como régua)"
SECAO_COTACOES = "## Cotações de agora: as ações da Composite"


def _curvas_sinteticas() -> pd.DataFrame:
    """The live rerun's file (scripts/curvas_ao_vivo.py): 3 phases, the two arms, BOVA11, two crypto ETFs, the CDI."""
    datas = pd.bdate_range("2019-01-01", "2026-10-29")
    crescimento = np.linspace(1.0, 3.0, len(datas)) * (1 + 0.01 * np.sin(np.arange(len(datas)) / 7))
    cripto = np.where(datas >= "2021-08-05", np.linspace(50.0, 100.0, len(datas)), np.nan)
    return pd.concat([pd.DataFrame({"fase": fase, "date": datas, "Conservadora": crescimento * (1 + fase / 1000),
                                    "Composto": crescimento * (1.1 + fase / 1000),
                                    "BOVA11": np.linspace(1.0, 2.0, len(datas)) * (1 + 0.01 * np.cos(np.arange(
                                        len(datas)) / 5)),
                                    "BITH11": cripto, "QBTC11": cripto / 4, "CDI": 0.0004}).iloc[fase:]
                      for fase in (0, 21, 42)],
                     ignore_index=True)


def test_the_market_panel_shows_news_the_dollar_and_every_stock_without_the_election(monkeypatch):
    # the user's request of 2026-10-23 (news and macro for every stock), trimmed by the UI list of 2026-11-03: no
    # election item, two news numbers, the dollar alone from the Focus survey, no source codes or dates
    _servicos_sinteticos(monkeypatch)
    focus = pd.DataFrame({"data": pd.to_datetime(["2026-09-18", "2026-10-16", "2026-10-16"]),
                          "ano_referencia": [2026, 2026, 2027], "mediana": [5.5, 5.4, 5.6], "desvio": 0.1})
    monkeypatch.setattr(servicos, "carregar_focus", lambda dia: {"Selic": focus, "Câmbio": focus})
    diario = pd.DataFrame({"dia": ["2026-11-02", "2026-11-03"], "itens": [40, 50], "relevantes": [10, 12],
                           "tom": [0.1, -0.2], "eleicao": [0.3, 0.2],
                           **{tema: 0.1 for tema in __import__("core.sentimento", fromlist=["x"]).TOPICOS_DO_PAINEL}})
    monkeypatch.setattr(servicos, "carregar_painel", lambda: (diario, None, None))
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT_S)
    at.run()
    assert not at.exception
    assert any(m.value == "## Mercado agora: notícias, macro e ações" for m in at.markdown)
    assert not [i for i in at.info if "Eleição" in i.value]
    rotulos = [m.label for m in at.metric]
    assert {"Notícias relevantes para a bolsa", "Tom do mercado"} <= set(rotulos)
    assert not {"Itens no dia", "Sobre a eleição", "IPCA 12 meses (%)"} & set(rotulos)
    tom = next(m for m in at.metric if m.label == "Tom do mercado")
    assert "notícias boas" in tom.help
    ano = date.today().year
    assert {f"Projeção Focus para o fim de {ano}", f"Projeção Focus para o fim de {ano + 1}"} <= set(rotulos)
    assert not [df for df in at.dataframe if "Pesquisa" in df.value.columns]          # no Focus table, no dates
    acoes = [df.value for df in at.dataframe if {"Retorno 12m", "Setor"} <= set(df.value.columns)]
    assert len(acoes) == 1 and len(acoes[0]) >= 100
    assert any("nada aqui muda o plano" in c.value for c in at.caption)
    assert not [c for c in at.caption if "DECISOES 112" in c.value or "Log desde" in c.value]


def test_the_market_panel_shows_the_central_bank_indicators_the_risk_measures_and_the_facts_in_portuguese(
        monkeypatch):
    # the user's UI list of 2026-11-04: IBC-Br, IDP, credit, its cost, defaults and the Copom minutes with a "?" each;
    # CAGR, Sharpe, Sortino, Calmar, CVaR, alpha, its t and the information ratio in the table; the facts' tone in
    # Portuguese with each Jev score explained; no "lago" in the captions
    from core import macro_bcb
    from ui import painel
    _servicos_sinteticos(monkeypatch)
    mes = pd.Timestamp("2026-09-01")
    monkeypatch.setattr(servicos, "carregar_indicadores_bcb", lambda dia: {
        macro_bcb.IBC_BR: (mes, 2.1), macro_bcb.INADIMPLENCIA: (mes, 4.98), macro_bcb.JUROS_DO_CREDITO: (mes, 32.4)})
    monkeypatch.setattr(servicos, "carregar_ata_copom", lambda dia: macro_bcb.Ata(
        pd.Timestamp("2026-09-16"), "Ata da 281ª reunião do Copom", "https://www.bcb.gov.br/a.pdf"))
    monkeypatch.setattr(servicos, "carregar_desempenho", lambda tickers, dia, versao, referencia: pd.DataFrame(
        {"Sharpe": [0.8], "t do alfa": [2.3]}, index=["PETR4.SA"]))
    fatos = pd.DataFrame({"ticker": ["PETR4", "VALE3"], "empresa": ["Petrobras", "Vale"],
                          "categoria": ["Fato Relevante"] * 2, "assunto": ["a", "b"],
                          "data": pd.to_datetime(["2026-10-30", "2026-10-29"]), "link": ["https://cvm/1"] * 2,
                          "tom_do_fato": ["bad", None], "p_ruim": [0.9, None], "p_bom": [0.05, None],
                          "p_forte": [0.7, None]})
    monkeypatch.setattr(servicos, "carregar_painel", lambda: (None, fatos, None))
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT_S)
    at.run()
    assert not at.exception
    assert any(m.value == "### Banco Central (ao vivo)" for m in at.markdown)
    inadimplencia = next(m for m in at.metric if m.label == macro_bcb.INADIMPLENCIA)
    assert inadimplencia.value == "4,98%" and inadimplencia.help == macro_bcb.EXPLICACOES[macro_bcb.INADIMPLENCIA]
    assert any("Ata da 281ª reunião do Copom" in m.value for m in at.markdown)
    tabela = [df.value for df in at.dataframe if {"Retorno 12m", "Sharpe"} <= set(df.value.columns)][0]
    assert tabela.set_index("Ticker").loc["PETR4", ["Sharpe", "t do alfa"]].tolist() == [0.8, 2.3]
    datas = tabela.set_index("Ticker")["Data do fato"]                  # a date, so it sorts by day and not by its text
    assert datas["PETR4"] == pd.Timestamp("2026-10-30") and pd.isna(datas["ITUB4"])
    na_tela = [df.value for df in at.dataframe if "tom_do_fato" in df.value.columns][0]
    assert na_tela["tom_do_fato"].tolist() == ["ruim", painel.SEM_NOTA]
    assert not [c for c in at.caption if "lago" in c.value.lower()]


def test_the_central_bank_block_shows_todays_selic_the_inflation_and_the_dollars_bulletin_without_the_theme_chart(
        monkeypatch):
    # the user, 2026-11-05: the dollar was a day behind (the SGS close), show how much the Selic is today, and the
    # "Peso médio do tema" chart goes
    from core import dolar_bcb
    _servicos_sinteticos(monkeypatch)
    monkeypatch.setattr(servicos, "carregar_indicadores_bcb", lambda dia: {
        "IPCA 12 meses (%)": (pd.Timestamp("2026-09-01"), 5.0), "Dólar PTAX (R$)": (pd.Timestamp("2026-11-03"), 5.49)})
    monkeypatch.setattr(servicos, "carregar_dolar", lambda dia, quarto: dolar_bcb.DolarDoDia(
        5.4755, pd.Timestamp("2026-11-05 11:09:10"), "Intermediário"))
    diario = pd.DataFrame({"dia": ["2026-11-02", "2026-11-03"], "itens": [40, 50], "relevantes": [10, 12],
                           "tom": [0.1, -0.2], "eleicao": [0.3, 0.2],
                           **{tema: 0.1 for tema in __import__("core.sentimento", fromlist=["x"]).TOPICOS_DO_PAINEL}})
    monkeypatch.setattr(servicos, "carregar_painel", lambda: (diario, None, None))
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT_S)
    at.run()
    assert not at.exception
    metricas = {m.label: m for m in at.metric}
    assert metricas["Selic hoje (meta do Copom)"].value == "13,75% a.a."
    assert metricas["IPCA em 12 meses"].value == "5,00%"
    assert metricas["Juro real (Selic acima do IPCA)"].value == "8,33% a.a."
    dolar = metricas["Dólar hoje (PTAX do Banco Central)"]
    assert dolar.value == "R$ 5,48" and "05/11 às 11:09" in str(dolar.delta)
    assert "Peso médio do tema" not in str(at._tree)


def _tabela_de_acoes(at: AppTest) -> pd.DataFrame:
    return [df.value for df in at.dataframe if {"P/L", "Retorno 12m"} <= set(df.value.columns)][0]


def test_the_market_panel_lists_bdrs_and_etfs_and_filters_by_type_without_a_type_column(monkeypatch):
    # the user's request of 2026-10-27 (every BDR and ETF of the B3 next to the stocks); the UI list of 2026-11-03
    # took the "Tipo" column off and put a filter per category column in a "Filtros" button
    _servicos_sinteticos(monkeypatch)
    nomes = pd.DataFrame({"security": ["TSMC34", "XINA11"], "name": ["TAIWANSMFAC", "XPETFCHINA"],
                          "asset_type": ["bdr", "fund_etf"], "sector": [None, None]})
    monkeypatch.setattr(servicos, "carregar_ativos_da_tela", lambda: nomes)
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT_S)
    at.run()
    assert not at.exception
    tabela = _tabela_de_acoes(at).set_index("Ticker")
    assert "Tipo" not in tabela.columns
    assert tabela.loc["TSMC34", ["Empresa", "Setor"]].tolist() == ["TAIWANSMFAC", "BDR"]
    assert {"XINA11", "PETR4"} <= set(tabela.index)
    assert any("BDRs: retorno só de preço" in c.value for c in at.caption)
    at.multiselect(key="filtro_acoes_Tipo").set_value(["BDR"]).run()
    assert not at.exception
    so_bdrs = set(_tabela_de_acoes(at)["Ticker"])
    assert "TSMC34" in so_bdrs and not {"XINA11", "PETR4"} & so_bdrs
    assert all(ticker.endswith(("32", "33", "34", "35")) for ticker in so_bdrs)
    at.multiselect(key="filtro_acoes_Tipo").set_value(["ETF"]).run()
    assert "XINA11" in set(_tabela_de_acoes(at)["Ticker"]) and "TSMC34" not in set(_tabela_de_acoes(at)["Ticker"])


def _app_online(monkeypatch, tmp_path, token: str | None) -> AppTest:
    """The deployed app's view: no lake disk, the real headline loader, the private store's download stubbed (it
    answers only to the token "certo")."""
    from core import manchetes_online
    carregar_manchetes = servicos.carregar_manchetes
    _servicos_sinteticos(monkeypatch)
    monkeypatch.setattr(servicos, "carregar_manchetes", carregar_manchetes)
    monkeypatch.setattr(servicos, "PASTA_DO_LOG", tmp_path / "sem-lago")
    publicado = manchetes_online.para_json(pd.DataFrame({
        "quando": pd.to_datetime(["2026-10-26 09:10"]), "fonte": ["valor"], "titulo": ["Copom mantém Selic"],
        "tema": ["Juros e inflação"], "tom": [-0.25], "link": ["https://valor.com.br/a"]}), datetime(2026, 10, 26, 10, 5))
    monkeypatch.setattr(manchetes_online, "baixar", lambda chave: publicado if chave == "certo" else None)
    st.cache_data.clear()
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT_S)
    if token is not None:
        at.secrets["manchetes"] = {"token": token}
    at.run()
    return at


def test_online_the_market_panel_shows_the_headlines_from_the_private_store_with_their_publish_time(monkeypatch,
                                                                                                     tmp_path):
    # the user's pick of 2026-10-24 (option (b), DECISOES 134): public repo, headlines read with a token in secrets
    at = _app_online(monkeypatch, tmp_path, "certo")
    assert not at.exception
    tabelas = [df.value for df in at.dataframe if "titulo" in df.value.columns]
    # the user, 2026-11-04: no "Link" column, the headline itself is the blue link to the article
    assert len(tabelas) == 1 and "link" not in tabelas[0].columns
    from ui import painel
    assert tabelas[0]["titulo"].tolist() == [f"https://valor.com.br/a{painel.MARCA_DA_MANCHETE}Copom mantém Selic"]
    assert re.search(painel.TEXTO_DA_MANCHETE, tabelas[0]["titulo"].iloc[0]).group(1) == "Copom mantém Selic"
    assert not [c for c in at.caption if "publicadas em" in c.value]      # the headline captions are gone


def test_online_without_a_valid_token_the_panel_says_the_headlines_are_unavailable_and_still_renders(monkeypatch,
                                                                                                      tmp_path):
    at = _app_online(monkeypatch, tmp_path, "vencido")          # an expired token and no token read alike
    assert not at.exception
    assert not [df for df in at.dataframe if "titulo" in df.value.columns]
    assert any(c.value == "Manchetes indisponíveis agora." for c in at.caption)


def test_the_us_stocks_screen_is_on_standby_while_the_b3_listed_us_assets_stay(app_alepha):
    # the user's decision of 2026-11-03 (DECISOES 240): B3 only; US stocks off the screen, code and data kept; the
    # B3-listed BDRs and ETFs are in the frontier's universe by default (UI list of 2026-11-03)
    assert not app_alepha.exception
    assert not any(m.value == "## Ações americanas" for m in app_alepha.markdown)


# ---------------------------------------------------------------- appearance (the user's design request, 2026-11-06)

def _estilos(at: AppTest) -> str:
    return "".join(str(bloco.proto) for bloco in at.get("html"))


def test_the_page_opens_with_the_gold_name_the_authors_line_and_the_quote_band(app_padrao):
    # the user, 2026-12-17: one appearance, no picker
    assert not app_padrao.exception
    assert not app_padrao.get("button_group") and not app_padrao.segmented_control
    estilos = _estilos(app_padrao)
    assert "st-key-aq-nome" in estilos and "aq-aurora" in estilos      # the royal stylesheet is on
    assert "aq-vaivem" in estilos and "R$ " in estilos                  # the Composite's prices drift under the name
    assert app_padrao.title[0].value == "Aleph Quant"                    # kept for screen readers
    assert app_padrao.caption[0].value == "Desenvolvido por Gabriel Estrela"


def test_the_explanation_says_how_the_stocks_are_bought_beside_the_four_cards_of_the_validation(app_padrao):
    sobre = next(m.value for m in app_padrao.markdown if "ferramenta de decisão" in m.value)
    assert "fracionário" in sobre and "lote padrão da B3 tem 100 ações" in sobre
    assert [(m.label, m.value) for m in app_padrao.metric][:4] == [
        ("Valorização", "+5,36%"), ("Tempo de validação", "01m 13d"),
        ("Patrimônio inicial (R$)", "10.000,00"), ("Patrimônio atual (R$)", "10.536,40")]


def test_the_composites_table_has_the_quotes_the_weight_and_the_number_of_shares(monkeypatch):
    # quotes back by the user's request of 2026-11-05; weight and quantity on 2026-12-17, the sector chart gone
    _servicos_sinteticos(monkeypatch)
    descartadas = []
    monkeypatch.setattr(servicos, "descartar_cotacoes", lambda tickers, janela: descartadas.append(tickers))
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT_S)
    at.run()
    assert not at.exception
    cotacoes = [df.value for df in at.dataframe if "Variação no dia" in df.value.columns]
    assert len(cotacoes) == 1
    tabela = cotacoes[0].set_index("Ticker")
    _, alvo = _conservadora_sintetica()
    assert sorted(tabela.index) == sorted(ticker.removesuffix(".SA") for ticker in alvo.index)      # BOVA11 stays out
    assert (tabela["Peso na carteira"] == 0.07).all() and (tabela["Quantidade de ações"] == 73).all()
    assert {"Empresa", "Setor", "Horário"} <= set(tabela.columns) and "Fonte" not in tabela.columns
    precos = _precos_sinteticos((*alvo.index, BENCHMARK_ACOES), 1, date.today(), 0).precos
    primeiro = alvo.index[0]
    linha = tabela.loc[primeiro.removesuffix(".SA")]
    assert linha["Cotação (R$)"] == pytest.approx(precos[primeiro].iloc[-1])
    assert linha["Variação no dia"] == pytest.approx(precos[primeiro].iloc[-1] / precos[primeiro].iloc[-2] - 1)
    assert "Peso na Composite" not in str(at._tree)
    at.button(key="atualizar_cotacoes").click().run()
    assert not at.exception and descartadas == [(*alvo.index, BENCHMARK_ACOES)]


def test_the_days_main_headline_explains_the_market(monkeypatch):
    _servicos_sinteticos(monkeypatch)
    alvo = (*_conservadora_sintetica()[1].index, BENCHMARK_ACOES)
    precos = _precos_sinteticos(alvo, 1, date.today(), 0).precos[BENCHMARK_ACOES]
    sobe = precos.iloc[-1] > precos.iloc[-2]
    titulo = f"Ibovespa {'sobe' if sobe else 'cai'} com bancos"
    manchetes = pd.DataFrame({"quando": [pd.Timestamp(precos.index[-1]).normalize() + pd.Timedelta(hours=18)],
                              "fonte": ["valor"], "titulo": [titulo], "tema": ["Outros"],
                              "tom": [0.9 if sobe else -0.9], "link": ["https://valor.com.br/a"]})
    monkeypatch.setattr(servicos, "carregar_manchetes", lambda: (manchetes, None))
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT_S)
    at.run()
    assert not at.exception
    textos = [m.value for m in at.markdown]
    assert [t for t in textos if t.startswith("## Por que a bolsa ")] and f"### [{titulo}](https://valor.com.br/a)" in textos


def test_the_page_keeps_only_the_composite_bova11_and_the_selic_in_its_story_order(monkeypatch):
    # the user's list of 2026-12-17: the tables by period, year and strategy, the second comparison chart, the 28
    # formulas, the options accounts, the Sentinela and every mention of DeepSeek leave the page
    _servicos_sinteticos(monkeypatch)
    monkeypatch.setattr(servicos, "carregar_curvas_conservadora", _curvas_sinteticas)
    monkeypatch.setattr(servicos, "carregar_juros", lambda: None)
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT_S)
    at.run()
    assert not at.exception
    titulos = [m.value for m in at.markdown if m.value.startswith("## ")]
    ordem = ["## O que é o Aleph Quant", SECAO_COTACOES, SECAO_SEM_VIES, "## Simulador: Composite, 12/3, BOVA11 e Selic",
             "## Mercado agora: notícias, macro e ações"]
    assert [t for t in titulos if t in ordem] == ordem
    arvore = str(at._tree)
    assert not re.findall(r"deepseek|sentinela|conta de opções|deep otm|as 28 fórmulas|comparação das estratégias|"
                          r"grafite|padrão do streamlit", arvore, re.IGNORECASE)
    assert not [df for df in at.dataframe if {"Período", "Ano", "Estratégia", "Fórmula"} & set(df.value.columns)]
    assert len(at.get("plotly_chart")) == 1                                # one capital curve: Composite, BOVA11, Selic
    assert all(nome in _figuras(at)[0] for nome in ("Composite", "BOVA11", "Selic"))
    retornos = next(df.value for df in at.dataframe if "Desde o início" in df.value.columns)
    assert list(retornos.index) == ["Composite", "BOVA11", "Selic"]


def test_every_table_has_its_filters(monkeypatch):
    # the user's UI list of 2026-11-03: a "Filtros" button above each table, one multiselect per category column
    from core.sentimento import TOPICOS_DO_PAINEL
    from ui import cotacoes, filtros, painel, simulador
    _servicos_sinteticos(monkeypatch)
    filtradas = []

    def gravar(tabela, chave, so_para_filtro=()):
        saida = filtros.filtrar(tabela, chave, so_para_filtro)
        filtradas.append(tuple(saida.columns))
        return saida

    for modulo in (cotacoes, painel, simulador):
        monkeypatch.setattr(modulo, "filtrar", gravar)
    _, alvo = _conservadora_sintetica()
    hoje = date.today()
    fatos = pd.DataFrame({"ticker": [alvo.index[0].removesuffix(".SA"), "VALE3", "PETR4"],
                          "empresa": ["X", "VALE", "PETROBRAS"],
                          "categoria": ["Fato Relevante", "Comunicado ao Mercado", "Fato Relevante"],
                          "assunto": ["a", "b", "c"], "data": [hoje] * 3,
                          "link": [f"https://www.rad.cvm.gov.br/{n}" for n in "abc"]})
    manchetes = pd.DataFrame({"quando": pd.to_datetime(["2026-11-03 09:00", "2026-11-03 10:00", "2026-11-03 11:00"]),
                              "fonte": ["valor", "infomoney", "valor"], "titulo": ["a", "b", "c"],
                              "tema": ["Juros e inflação", "Empresas", "Empresas"], "tom": [0.1, -0.2, 0.3],
                              "link": ["https://valor.com.br/a", "https://infomoney.com.br/b", "https://valor.com.br/c"]})
    diario = pd.DataFrame({"dia": ["2026-11-02", "2026-11-03"], "itens": [40, 50], "relevantes": [10, 12],
                           "tom": [0.1, -0.2], "eleicao": [0.3, 0.2], **dict.fromkeys(TOPICOS_DO_PAINEL, 0.1)})
    monkeypatch.setattr(servicos, "carregar_painel", lambda: (diario, fatos, None))
    monkeypatch.setattr(servicos, "carregar_manchetes", lambda: (manchetes, None))
    monkeypatch.setattr(servicos, "carregar_curvas_conservadora", _curvas_sinteticas)
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT_S)
    at.run()
    assert not at.exception
    mostradas = [tuple(df.value.columns) for df in at.dataframe]
    sem_filtro = [colunas[:3] for colunas in mostradas if colunas not in filtradas]
    assert mostradas and not sem_filtro, sem_filtro      # every table shown, with or without a category column
    assert {df.proto.placeholder for df in at.dataframe} == {"—"}       # gaps read a dash while the column stays a number
    assert len(at.get("popover")) >= len(mostradas)
    # the user, 2026-11-06: every table of stocks filters by the stock and by sector, always
    assert {"filtro_fatos_categoria", "filtro_manchetes_fonte", "filtro_acoes_Tipo", "filtro_acoes_Setor",
            "filtro_acoes_Ticker", "filtro_cotacoes_Ticker", "filtro_cotacoes_Setor"} <= {m.key for m in at.multiselect}


def test_the_sections_are_panels_not_rules():
    fonte = APP.read_text(encoding="utf-8")
    assert 'st.markdown("---")' not in fonte
    assert set(re.findall(r'aparencia\.painel\("(\w+)"\)', fonte)) == {"sobre", "cotacoes", "bolsa", "backtest",
                                                                      "simulador", "mt5", "eua", "mercado"}
