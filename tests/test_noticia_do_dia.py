"""The main headline behind the market's day (the user, 2026-12-17): ``core.noticia_do_dia`` picks, ``ui.bolsa`` words."""

from datetime import date

import pandas as pd
import pytest

from core.noticia_do_dia import direcao, principal
from ui import bolsa

DIA = date(2026, 12, 16)


def _manchetes(*linhas) -> pd.DataFrame:
    """(time, title, tone, topic) of headlines collected on ``DIA``, or at a full timestamp."""
    return pd.DataFrame([{"quando": pd.Timestamp(q if len(q) > 5 else f"{DIA} {q}"), "fonte": "firecrawl", "titulo": t,
                          "tom": tom, "tema": tema, "link": "https://www.a.com/x"} for q, t, tom, tema in linhas])


def test_a_headline_that_names_the_cause_of_the_days_move_wins():
    achada = principal(_manchetes(
        ("20:10", "Ibovespa fecha em alta de 0,70% e interrompe sequência de quatro quedas", 0.70, "Outros"),
        ("18:10", "Ibovespa sobe 0,70%, com apoio do exterior e Petrobras", 0.45, "Outros"),
        ("20:10", "BC corta projeção do PIB", -1.0, "Juros e inflação")), DIA, 0.0047)
    assert achada.titulo.startswith("Ibovespa sobe 0,70%, com apoio") and achada.explica


def test_the_headline_must_go_the_markets_way():
    manchetes = _manchetes(("20:10", "Ibovespa sobe com bancos", 0.9, "Outros"),
                           ("20:10", "Ibovespa cai com ata do Copom", -1.0, "Outros"))
    assert principal(manchetes, DIA, 0.01).titulo == "Ibovespa sobe com bancos"
    assert principal(manchetes, DIA, -0.01).titulo == "Ibovespa cai com ata do Copom"


@pytest.mark.parametrize("titulo", [
    "Ibovespa Hoje Ao Vivo: Bolsa sobe com exterior", "Day Trade hoje: Ibovespa sobe com bancos",
    "Ibovespa em dólar sobe com Copom", "Por que o Ibovespa sobe com força?", "Ibovespa sobe 3,56% na semana com fiscal",
    "Bolsa de Tóquio sobe com tecnologia", "Bolsa Família sobe com novo reajuste"])
def test_live_pages_questions_other_markets_and_other_windows_do_not_explain_the_day(titulo):
    assert principal(_manchetes(("20:10", titulo, 0.9, "Outros")), DIA, 0.01) is None


def test_a_headline_from_before_the_opening_or_another_day_speaks_of_another_session():
    assert principal(_manchetes(("08:10", "Ibovespa sobe com bancos", 0.9, "Outros"),
                                ("2026-12-15 20:10", "Ibovespa sobe com Vale", 0.9, "Outros")), DIA, 0.01) is None


def test_without_one_about_the_index_the_strongest_macro_headline_comes_marked_as_not_an_explanation():
    achada = principal(_manchetes(("10:10", "BC corta pela metade projeção do PIB", -1.0, "Juros e inflação"),
                                  ("10:10", "Câmara aprova projeto", -0.6, "Fiscal"),
                                  ("10:10", "Ações da Seco despencam", -1.0, "Empresas")), DIA, -0.006)
    assert achada.titulo.startswith("BC corta") and not achada.explica
    assert "Não prova a causa" in bolsa.procedencia(achada)


def test_a_flat_day_and_missing_headlines_have_nothing_to_explain():
    manchetes = _manchetes(("20:10", "Ibovespa sobe com bancos", 0.9, "Outros"))
    assert direcao(0.0005) == direcao(float("nan")) == 0
    assert principal(manchetes, DIA, 0.0005) is None and principal(None, DIA, 0.01) is None
    assert principal(manchetes.iloc[:0], DIA, 0.01) is None


def test_the_heading_says_why_only_over_a_headline_about_the_index():
    assert bolsa.titulo(DIA, 0.01, DIA, True) == "## Por que a bolsa sobe hoje"
    assert bolsa.titulo(DIA, -0.01, date(2026, 12, 17), True) == "## Por que a bolsa caiu em 16/12"
    assert bolsa.titulo(DIA, -0.01, DIA, False) == "## A bolsa cai hoje"
    assert bolsa.titulo(DIA, 0.0, DIA, False) == "## A bolsa está perto da estabilidade hoje"


def test_a_headline_cannot_write_markdown_of_its_own_and_shows_its_site():
    achada = principal(_manchetes(("20:10", "Ibovespa sobe com [JBS](http://x) a R$ 5 e :red[alta]", 0.9, "Outros")), DIA, 0.01)
    texto = bolsa.manchete(achada)
    assert r"\[JBS\]\(http\://x\)" in texto and r"R\$ 5" in texto and r"\:red\[alta\]" in texto
    assert texto.endswith("(https://www.a.com/x)") and bolsa.procedencia(achada).startswith("a.com, ")
