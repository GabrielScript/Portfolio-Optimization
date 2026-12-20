"""The MT5 executor's run (spec 2026-11-12-mt5-demo, plan step 3), on a fake terminal and temporary files."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from core.mt5_corretora import MAGIC, MAGIC_12_3
from scripts import mt5_executor as ex

DIA = datetime(2026, 11, 13)
NA_CHAMADA = DIA.replace(hour=17, minute=56)
PRECOS = {"AAAA3": 10.0, "BBBB3": 20.0, "CCCC3": 5.0, "DDDD3": 8.0, "EEEE3": 40.0}
SEM_FRACIONARIO = {"US1A34": 60.0, "BITH11": 58.0}


class Terminal:
    ACCOUNT_TRADE_MODE_DEMO = 0
    TRADE_ACTION_PENDING, ORDER_TYPE_BUY_LIMIT, ORDER_TYPE_SELL_LIMIT = 5, 2, 3
    ORDER_TIME_DAY, ORDER_FILLING_RETURN = 1, 2
    TRADE_RETCODE_PLACED, TRADE_RETCODE_DONE = 10008, 10009
    DEAL_TYPE_BUY, DEAL_TYPE_SELL, POSITION_TYPE_BUY = 0, 1, 0

    def __init__(self, agora: datetime, mode: int = 0, positions=(), deals=(), zero: str = "") -> None:
        self.agora, self.mode, self.zero = agora, mode, zero
        self.positions, self.deals, self.sent = list(positions), list(deals), []

    def initialize(self, path, timeout):
        return True

    def last_error(self):
        return (0, "")

    def shutdown(self):
        pass

    def account_info(self):
        return NS(trade_mode=self.mode, server="XPMT5-DEMO", login=1, balance=1e6)

    def symbol_select(self, symbol, enable):
        return True

    def symbol_info_tick(self, symbol):
        nome = symbol.removesuffix("F")
        preco = 0.0 if nome == self.zero else {**PRECOS, **SEM_FRACIONARIO}[nome]
        return NS(bid=preco, ask=preco, last=preco, time=int(pd.Timestamp(self.agora).timestamp()))

    def positions_get(self):
        return tuple(self.positions)

    def order_send(self, request):
        self.sent.append(request)
        return NS(retcode=10008, order=len(self.sent), comment="placed")

    def history_deals_get(self, date_from, date_to):
        return tuple(self.deals)


@pytest.fixture
def pastas(tmp_path):
    registro = tmp_path / "composto.csv"
    linhas = [("2026-10-27", "AAAA3", 0.6, 9.0), ("2026-10-27", "BBBB3", 0.4, 19.0),
              ("2026-11-12", "AAAA3", 0.2, 10.0), ("2026-11-12", "BBBB3", 0.2, 20.0), ("2026-11-12", "CCCC3", 0.2, 5.0),
              ("2026-11-12", "DDDD3", 0.2, 8.0), ("2026-11-12", "EEEE3", 0.2, 40.0)]
    pd.DataFrame(linhas, columns=["data", "ticker", "peso", "preco"]).to_csv(registro, index=False)
    return ex.Pastas(registro=registro, livro=tmp_path / "paper-mt5", runs=tmp_path / "runs.csv")


def rodar(pastas, terminal, agora=NA_CHAMADA, simular=False, esperas=None):
    return ex.rodar(terminal, pastas, lambda: agora, (esperas if esperas is not None else []).append, simular=simular)


def test_a_new_record_is_bought_in_the_closing_call_with_the_books_100k(pastas) -> None:
    terminal = Terminal(NA_CHAMADA)
    r = rodar(pastas, terminal)
    assert r.desfecho == "enviado" and r.ordens == len(terminal.sent) > 0
    comprado = sum(p["volume"] * PRECOS[p["symbol"].removesuffix("F")] for p in terminal.sent)
    assert 99_000 < comprado <= 100_000
    assert {p["symbol"].removesuffix("F") for p in terminal.sent} == set(PRECOS)
    assert all(p["magic"] == MAGIC and p["comment"] == "aleph 2026-11-12" for p in terminal.sent)
    assert all(p["price"] == pytest.approx(PRECOS[p["symbol"].removesuffix("F")] * 1.005, abs=0.01) for p in terminal.sent)
    alvos = pd.read_csv(pastas.livro / "alvos.csv")
    assert set(alvos["registro"]) == {"2026-11-12"} and len(alvos) == 5


def test_the_same_record_is_not_traded_twice_the_same_day(pastas) -> None:
    rodar(pastas, Terminal(NA_CHAMADA))
    terminal = Terminal(NA_CHAMADA)
    assert rodar(pastas, terminal).desfecho == "nada" and terminal.sent == []


def test_before_the_call_it_waits_and_after_it_sends_nothing(pastas) -> None:
    tarde = Terminal(DIA.replace(hour=18, minute=5))
    r = rodar(pastas, tarde, agora=DIA.replace(hour=18, minute=5))
    assert r.desfecho == "fora da chamada" and tarde.sent == []
    esperas: list = []
    rodar(pastas, Terminal(DIA.replace(hour=17, minute=50)), agora=DIA.replace(hour=17, minute=50), esperas=esperas)
    assert esperas == [DIA.replace(hour=17, minute=55, second=15)]


def test_the_stop_file_and_a_real_account_send_nothing(pastas) -> None:
    pastas.livro.mkdir(parents=True)
    (pastas.livro / "PARAR").touch()
    terminal = Terminal(NA_CHAMADA)
    assert rodar(pastas, terminal).desfecho == "parado" and terminal.sent == []
    (pastas.livro / "PARAR").unlink()
    real = Terminal(NA_CHAMADA, mode=2)
    assert rodar(pastas, real).desfecho == "recusado" and real.sent == []


def test_a_record_name_without_a_quote_refuses_the_run_and_it_is_due_again(pastas) -> None:
    terminal = Terminal(NA_CHAMADA, zero="CCCC3")
    r = rodar(pastas, terminal)
    assert r.desfecho == "recusado" and "CCCC3" in r.nota and terminal.sent == []
    assert rodar(pastas, Terminal(NA_CHAMADA)).desfecho == "enviado"


def test_the_next_session_resends_only_what_did_not_fill_and_never_a_third_time(pastas) -> None:
    rodar(pastas, Terminal(NA_CHAMADA))
    alvos = pd.read_csv(pastas.livro / "alvos.csv").set_index("nome")["acoes"]
    cheio = [NS(symbol=n, volume=float(q), type=0, magic=MAGIC) for n, q in alvos.items() if n != "EEEE3"]
    deals = [NS(symbol=n, type=0, volume=float(q), price=PRECOS[n], commission=0.0,
                time=int(pd.Timestamp(NA_CHAMADA).timestamp()), order=1, magic=MAGIC) for n, q in alvos.items()
             if n != "EEEE3"]
    amanha = NA_CHAMADA.replace(day=16)
    terminal = Terminal(amanha, positions=cheio, deals=deals)
    r = rodar(pastas, terminal, agora=amanha)
    assert r.desfecho == "enviado"
    assert {p["symbol"].removesuffix("F") for p in terminal.sent} == {"EEEE3"}
    depois = NA_CHAMADA.replace(day=17)
    assert rodar(pastas, Terminal(depois, positions=cheio, deals=deals), agora=depois).desfecho == "nada"


def test_a_dry_run_prints_the_orders_and_writes_nothing(pastas) -> None:
    terminal = Terminal(DIA.replace(hour=11))
    r = rodar(pastas, terminal, agora=DIA.replace(hour=11), simular=True)
    assert r.desfecho == "simulado" and r.ordens > 0 and terminal.sent == []
    assert not (pastas.livro / "alvos.csv").exists() and not (pastas.livro / "execucoes.csv").exists()


def test_the_books_cash_comes_from_its_fills() -> None:
    fills = pd.DataFrame({"side": ["buy", "sell"], "volume": [100, 50], "price": [10.0, 12.0], "commission": [1.0, 0.5]})
    assert ex.caixa(fills) == pytest.approx(100_000 - 1_000 - 1.0 + 600 - 0.5)


def test_options_ignore_the_launchers_own_arguments(monkeypatch) -> None:
    monkeypatch.setattr("sys.argv", ["scripts/rodar_paper.py", "mt5_executor"])     # how the Windows task calls it
    opcoes = ex.ler_opcoes(None)
    assert not opcoes.simular and not opcoes.leitura
    assert ex.ler_opcoes(["--simular"]).simular


# ---------------------------------------------------------------- the live-path review (2026-11-14)
def _limite(p) -> float:
    return p["volume"] * p["price"]


def test_a_stop_file_created_during_the_wait_for_the_call_sends_nothing(pastas) -> None:
    terminal = Terminal(DIA.replace(hour=17, minute=50))
    pastas.livro.mkdir(parents=True)
    r = ex.rodar(terminal, pastas, lambda: DIA.replace(hour=17, minute=50),
                 lambda ate: (pastas.livro / "PARAR").touch())
    assert r.desfecho == "parado" and terminal.sent == []


class ParaNoMeio(Terminal):
    """The user creates paper-mt5/PARAR right after the first order went out."""

    def __init__(self, agora, livro) -> None:
        super().__init__(agora)
        self.livro = livro

    def order_send(self, request):
        resposta = super().order_send(request)
        (self.livro / "PARAR").touch()
        return resposta


def test_a_stop_file_created_between_two_orders_stops_the_rest(pastas) -> None:
    pastas.livro.mkdir(parents=True)
    terminal = ParaNoMeio(NA_CHAMADA, pastas.livro)
    r = rodar(pastas, terminal)
    assert r.desfecho == "parado" and len(terminal.sent) == 1


class MorreNoMeio(Terminal):
    def order_send(self, request):
        if len(self.sent) == 2:
            raise RuntimeError("the process died here")
        return super().order_send(request)


def test_a_run_killed_between_orders_keeps_one_target_and_the_next_runs_still_work(pastas) -> None:
    with pytest.raises(RuntimeError):
        rodar(pastas, MorreNoMeio(NA_CHAMADA))
    assert rodar(pastas, Terminal(NA_CHAMADA)).desfecho == "enviado"
    alvos = pd.read_csv(pastas.livro / "alvos.csv")
    assert len(alvos) == 5 and not alvos.duplicated(["registro", "nome"]).any()
    amanha = NA_CHAMADA.replace(day=16)
    assert rodar(pastas, Terminal(amanha), agora=amanha).desfecho in ("enviado", "nada")


class Velho(Terminal):
    """Quotes from 10 minutes ago: a B3 holiday on a weekday (the terminal shows the last session's prices)."""

    def symbol_info_tick(self, symbol):
        tick = super().symbol_info_tick(symbol)
        return NS(bid=tick.bid, ask=tick.ask, last=tick.last, time=tick.time - 600)


def test_runs_that_sent_nothing_do_not_use_up_the_two_attempts(pastas) -> None:
    for dia in (13, 16):
        momento = NA_CHAMADA.replace(day=dia)
        assert rodar(pastas, Velho(momento), agora=momento).ordens == 0
    depois = NA_CHAMADA.replace(day=17)
    terminal = Terminal(depois)
    assert rodar(pastas, terminal, agora=depois).desfecho == "enviado" and terminal.sent


def test_positions_the_fills_do_not_explain_refuse_the_run(pastas) -> None:
    rodar(pastas, Terminal(NA_CHAMADA))
    alvos = pd.read_csv(pastas.livro / "alvos.csv").set_index("nome")["acoes"]
    detidas = [NS(symbol=n, volume=float(q), type=0, magic=MAGIC) for n, q in alvos.items() if n != "EEEE3"]
    amanha = NA_CHAMADA.replace(day=16)
    terminal = Terminal(amanha, positions=detidas, deals=())        # the deals history came back empty
    r = rodar(pastas, terminal, agora=amanha)
    assert r.desfecho == "recusado" and "fills" in r.nota and terminal.sent == []


def test_the_first_buy_fits_the_books_money_at_the_limit_prices_it_pays(pastas) -> None:
    terminal = Terminal(NA_CHAMADA)
    rodar(pastas, terminal)
    assert sum(_limite(p) for p in terminal.sent) <= ex.INICIAL


# ---------------------------------------------------------------- the negative cash (2026-11-18)
def test_a_resend_on_a_negative_cash_sells_what_it_needs_instead_of_being_refused(pastas) -> None:
    rodar(pastas, Terminal(NA_CHAMADA))
    alvos = pd.read_csv(pastas.livro / "alvos.csv").set_index("nome")["acoes"]
    detidas = {n: int(q) - (10 if n == "EEEE3" else 0) for n, q in alvos.items()}     # 10 EEEE3 did not fill
    cheio = [NS(symbol=n, volume=float(q), type=0, magic=MAGIC) for n, q in detidas.items()]
    deals = [NS(symbol=n, type=0, volume=float(q), price=PRECOS[n] * 1.03, commission=0.0,    # paid 3% over: cash < 0
                time=int(pd.Timestamp(NA_CHAMADA).timestamp()), order=1, magic=MAGIC) for n, q in detidas.items()]
    amanha = NA_CHAMADA.replace(day=16)
    terminal = Terminal(amanha, positions=cheio, deals=deals)
    r = rodar(pastas, terminal, agora=amanha)
    caixa = ex.caixa(pd.read_csv(pastas.livro / "fills.csv"))
    assert caixa < -1_000
    assert r.desfecho == "enviado" and "trimmed" in r.nota
    vendas = sum(_limite(p) for p in terminal.sent if p["type"] == Terminal.ORDER_TYPE_SELL_LIMIT)
    compras = sum(_limite(p) for p in terminal.sent if p["type"] == Terminal.ORDER_TYPE_BUY_LIMIT)
    assert vendas > 0 and compras <= caixa + vendas + 1e-6
    ultimo = pd.read_csv(pastas.livro / "alvos.csv").drop_duplicates("nome", keep="last").set_index("nome")["acoes"]
    enviado = {n: 0 for n in PRECOS}
    for p in terminal.sent:
        enviado[p["symbol"].removesuffix("F")] += int(p["volume"]) * (1 if p["type"] == Terminal.ORDER_TYPE_BUY_LIMIT
                                                                        else -1)
    assert {n: detidas.get(n, 0) + enviado[n] for n in PRECOS} == ultimo.reindex(list(PRECOS), fill_value=0).to_dict()
    depois = NA_CHAMADA.replace(day=17)
    assert rodar(pastas, Terminal(depois, positions=cheio, deals=deals), agora=depois).desfecho == "nada"


# ---------------------------------------------------------------- two books in one netting account (2026-12-20)
PESOS_12_3 = {"AAAA3": 0.2, "CCCC3": 0.2, "DDDD3": 0.2, "EEEE3": 0.2, "US1A34": 0.19, "BITH11": 0.01}


def _deal(simbolo: str, volume: int, magic: int, tipo: int = 0):
    return NS(symbol=simbolo, type=tipo, volume=float(volume), price=PRECOS[simbolo.removesuffix("F")], commission=0.0,
              time=int(pd.Timestamp(DIA).timestamp()), order=1, magic=magic)


def _posicao(simbolo: str, volume: int, magic: int = MAGIC):
    return NS(symbol=simbolo, volume=float(volume), type=0, magic=magic)


@pytest.fixture
def mista(tmp_path):
    registro = tmp_path / "mista.csv"
    pd.DataFrame([("2026-11-13", nome, peso) for nome, peso in PESOS_12_3.items()],
                 columns=["data", "ticker", "peso"]).to_csv(registro, index=False)
    return ex.Pastas(registro, tmp_path / "paper-mt5" / "12-3", tmp_path / "runs.csv", "12/3", MAGIC_12_3, 50_000.0)


def _ordens_de(terminal) -> dict[str, float]:
    sinal = {Terminal.ORDER_TYPE_BUY_LIMIT: 1, Terminal.ORDER_TYPE_SELL_LIMIT: -1}
    soma: dict[str, float] = {}
    for p in terminal.sent:
        nome = p["symbol"].removesuffix("F")
        soma[nome] = soma.get(nome, 0) + sinal[p["type"]] * p["volume"]
    return soma


def test_the_second_book_buys_its_own_shares_with_its_own_money_and_mark(mista) -> None:
    """The account nets positions: the Composite's 1,000 AAAA3 are in the same position, but are not the 12/3's."""
    terminal = Terminal(NA_CHAMADA, positions=[_posicao("AAAA3", 1000)], deals=[_deal("AAAA3", 1000, MAGIC)])
    r = rodar(mista, terminal)
    assert r.desfecho == "enviado" and {p["magic"] for p in terminal.sent} == {MAGIC_12_3}
    comprado = _ordens_de(terminal)
    assert comprado["AAAA3"] == pytest.approx(10_000 / 10.0, rel=0.02)
    assert 48_500 < sum(_limite(p) for p in terminal.sent) <= 50_000


def test_each_book_sells_only_what_it_bought(pastas, mista) -> None:
    """BBBB3 leaves the 12/3's record while the Composite holds it too: only the 12/3's 30 shares are sold."""
    deals = [_deal("BBBB3", 100, MAGIC), _deal("BBBB3F", 30, MAGIC_12_3)]
    terminal = Terminal(NA_CHAMADA, positions=[_posicao("BBBB3", 100), _posicao("BBBB3F", 30)], deals=deals)
    assert rodar(mista, terminal).desfecho == "enviado"
    assert _ordens_de(terminal)["BBBB3"] == -30
    terminal = Terminal(NA_CHAMADA, positions=[_posicao("BBBB3", 130)], deals=deals)    # one position, either mark
    rodar(pastas, terminal)
    alvo = pd.read_csv(pastas.livro / "alvos.csv").set_index("nome")["acoes"]
    assert _ordens_de(terminal)["BBBB3"] == alvo["BBBB3"] - 100


def test_positions_the_two_books_do_not_add_up_to_refuse_both(pastas, mista) -> None:
    deals = [_deal("BBBB3", 100, MAGIC), _deal("BBBB3F", 30, MAGIC_12_3)]
    for livro in (pastas, mista):
        terminal = Terminal(NA_CHAMADA, positions=[_posicao("BBBB3", 129)], deals=deals)
        r = rodar(livro, terminal)
        assert r.desfecho == "recusado" and "BBBB3" in r.nota and terminal.sent == []


def test_a_record_is_not_traded_before_its_session(mista) -> None:
    """The 12/3's record is dated the session it trades at: written on the 20th for the 21st."""
    vespera = NA_CHAMADA.replace(day=12)
    terminal = Terminal(vespera)
    assert rodar(mista, terminal, agora=vespera).desfecho == "nada" and terminal.sent == []
    assert not (mista.livro / "alvos.csv").exists()


class BDRParada(Terminal):
    """A thin BDR: its quote did not change for hours (S1TX34 on 18/12: bid 61.90, ask 63.10, last 61.91)."""

    def __init__(self, agora, horas: float) -> None:
        super().__init__(agora)
        self.horas = horas

    def symbol_info_tick(self, symbol):
        if symbol != "US1A34":
            return super().symbol_info_tick(symbol)
        return NS(bid=59.9, ask=61.0, last=60.0, time=int(pd.Timestamp(self.agora).timestamp() - self.horas * 3600))


def test_a_thin_bdr_is_bought_whole_at_the_sellers_price_on_a_quote_of_the_same_session(mista) -> None:
    terminal = BDRParada(NA_CHAMADA, horas=3)
    rodar(mista, terminal)
    bdr = [p for p in terminal.sent if p["symbol"].startswith("US1A34")]
    assert [p["symbol"] for p in bdr] == ["US1A34"] and bdr[0]["volume"] > 100        # no fractional symbol, one order
    assert bdr[0]["price"] == pytest.approx(61.0 * 1.005, abs=0.011)
    assert {p["symbol"] for p in terminal.sent if p["symbol"].startswith("BITH")} == {"BITH11"}


def test_a_bdr_quote_of_another_session_is_still_refused(mista) -> None:
    terminal = BDRParada(NA_CHAMADA, horas=24)
    rodar(mista, terminal)
    assert not [p for p in terminal.sent if p["symbol"] == "US1A34"]


def test_the_general_stop_file_stops_the_second_book_too(mista) -> None:
    mista.livro.mkdir(parents=True)
    (mista.livro.parent / "PARAR").touch()
    terminal = Terminal(NA_CHAMADA)
    assert rodar(mista, terminal).desfecho == "parado" and terminal.sent == []


def test_one_books_failure_does_not_stop_the_other_and_is_still_raised(pastas, mista) -> None:
    quebrado = ex.Pastas(pastas.registro.with_name("nao-existe.csv"), pastas.livro, pastas.runs)
    terminal = Terminal(NA_CHAMADA)
    with pytest.raises(FileNotFoundError):
        ex.rodar_livros(terminal, (quebrado, mista), lambda: NA_CHAMADA, [].append)
    assert terminal.sent and {p["magic"] for p in terminal.sent} == {MAGIC_12_3}
    linhas = pd.read_csv(pastas.runs)
    assert linhas["desfecho"].tolist() == ["enviado"] and linhas["nota"].iloc[0].startswith("12/3: ")


def test_the_second_book_starts_at_the_composites_value_of_the_18th() -> None:
    assert ex.LIVRO_12_3.inicial == 95_336.53 and ex.LIVRO_12_3.magic != ex.PASTAS.magic
    assert ex.LIVRO_12_3.livro == ex.PASTAS.livro / "12-3"
    assert ex.LIVRO_12_3.registro.name == "mista_12_3_bitcoin.csv"
