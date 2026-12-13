"""Deprecated aliases for the old ``method="conv"`` probability inversion.

Historically this module held a trapezoid-rule Gil-Pelaez inversion of the
risk-neutral share and cash probabilities, exposed as ``method="conv"``. That
name now belongs to the true CONV method of Lord, Fang, Bervoets & Oosterlee
(2008) (:mod:`foureng.pricers.conv_lord`, ``method="conv"``). The renamed,
behaviourally identical implementation lives in
:mod:`foureng.pricers.gil_pelaez` (``method="gil_pelaez"``); the names below
are thin aliases kept importable for existing callers.
"""

from __future__ import annotations

from ..utils.grids import GilPelaezGrid
from .gil_pelaez import gil_pelaez_price_at_strikes

# Deprecated aliases: identical behaviour to the renamed objects, so no
# runtime warning is needed (see foureng/utils/grids.py for the CONVGrid
# alias). Use ``gil_pelaez_price_at_strikes`` / ``GilPelaezGrid`` directly,
# or ``method="gil_pelaez"``, in new code.
conv_price_at_strikes = gil_pelaez_price_at_strikes
CONVGrid = GilPelaezGrid

__all__ = ["conv_price_at_strikes", "CONVGrid"]
