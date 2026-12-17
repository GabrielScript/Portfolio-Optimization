"""Every table in fixed Brazilian decimals (the whole-page finish review of 2026-11-06: "0.38", "R$ 0.82", "10%" beside
"1,1%", "None" cells). Empty cells read "—", not "None" (the user, 2026-11-04), through ``st.dataframe``'s placeholder:
every column stays a number, so a click on its header sorts it by value."""

import numpy as np
import pandas as pd

from ui import formato
from ui.formato import TRACO


def test_a_column_with_gaps_stays_a_number_so_it_sorts_by_value_and_reads_a_dash_in_the_gap():
    # seen by the user on 2026-12-17: "Retorno 12m" has gaps, was text, and sorted 98,78% ... 90,10%, 9,97%, with 125,55% lost
    tabela = pd.DataFrame({"Ticker": ["A", "B", "C", "D"], "Retorno 12m": [0.0997, np.nan, 1.2555, 0.9878]})
    estilo, _ = formato.br(tabela, {"Retorno 12m": formato.percentual})
    assert estilo.data["Retorno 12m"].dtype == float
    assert estilo.data.sort_values("Retorno 12m", ascending=False)["Ticker"].tolist() == ["C", "D", "A", "B"]
    html = estilo.to_html()
    assert "125,55%" in html and TRACO in html and "nan" not in html and "None" not in html


def test_numbers_kept_as_objects_become_numbers_too():
    estilo, _ = formato.br(pd.DataFrame({"P/L": pd.Series([107.2, None, 4.1], dtype=object)}), {"P/L": formato.uma_casa})
    assert estilo.data["P/L"].dtype == float and estilo.data["P/L"].isna().tolist() == [False, True, False]


def test_every_kind_keeps_fixed_decimals_and_a_thousands_dot():
    tabela = pd.DataFrame({"DSR": [0.38, 1.0], "Preço (R$)": [0.82, 1234.5], "P/L": [7.25, 12.0], "Tom": [-0.14, 0.45]})
    estilo, _ = formato.br(tabela, {"DSR": formato.decimal, "Preço (R$)": formato.decimal, "P/L": formato.uma_casa,
                                    "Tom": formato.com_sinal})
    html = estilo.to_html()
    for texto in ("0,38", "1,00", "0,82", "1.234,50", "7,2", "12,0", "−0,14", "+0,45"):
        assert texto in html, texto
    assert "0.38" not in html and "0.82" not in html


def test_the_help_rides_on_each_formatted_column_without_a_format_that_would_override_the_styler():
    tabela = pd.DataFrame({"Sharpe": [1.234, 0.5], "Beta": [0.5, None]})
    _, config = formato.br(tabela, dict.fromkeys(["Sharpe", "Beta"], formato.decimal), ajuda={"Sharpe": "Retorno/risco"})
    assert config["Sharpe"]["help"] == "Retorno/risco"
    assert config["Sharpe"]["type_config"].get("format") is None
    assert "Beta" not in config                                      # nothing to say about it, gaps or not


def test_a_missing_number_outside_a_table_is_a_dash():
    assert formato.percentual(None) == TRACO and formato.decimal(float("nan")) == TRACO
    assert formato.percentual(-0.1234, casas=1) == "−12,3%"


def test_the_year_column_is_wide_enough_for_a_partial_years_label():
    # "2010 (desde 09/0" was cut in both per-year tables
    assert formato.COLUNA_DO_ANO["width"] == "medium"
