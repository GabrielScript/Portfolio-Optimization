# Follow-on offering events (frozen 2026-11-28)

Built by `scripts/ofertas_congelar.py` from the CVM open data (`dados.cvm.gov.br/dados/OFERTA/DISTRIB`) downloaded on 28/11/2026, with the rules of `docs/superpowers/specs/2026-11-28-ofertas-acoes-design.md`.

Inputs (sha256): oferta_distribuicao.csv d27ae9651c33f8a355f109e14d79b731c0feb545d2a31d9bfc29abfa71026fa2, oferta_resolucao_160.csv 3c1f396058062041a77d8569cd0d25c5ca4fbcb27592dfa9007209377a1e0df2, issuer_roots.parquet 38e0f3a30475fea9759898fba58dbe46d21f1e5244788b4e7923b66dc6f9429f.

`eventos.parquet`: 278 rows (issuer, informacao), 182 issuers, 1992-02-14 to 2026-07-24. Entries, the one-year listing rule and the 63-session de-duplication are applied at read time (`core.ofertas.com_entrada`).

Rows by year of the information date: 1992 1, 1995 1, 1996 1, 1997 1, 1999 2, 2002 1, 2003 2, 2004 4, 2005 6, 2006 15, 2007 13, 2008 7, 2009 14, 2010 13, 2011 13, 2012 10, 2013 10, 2014 1, 2015 4, 2016 8, 2017 13, 2018 3, 2019 28, 2020 20, 2021 32, 2022 15, 2023 18, 2024 6, 2025 9, 2026 7.
