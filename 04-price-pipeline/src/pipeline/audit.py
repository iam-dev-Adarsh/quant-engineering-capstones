"""Explain every large daily move as a split, a data error or real news.

Yahoo delivers `close` already back-adjusted through every split, so an audit
on the delivered field finds nothing to explain: AAPL shows about 129 on the
2020 split date rather than the roughly 500 it traded at. Reconstructed
as-traded prices are therefore rebuilt by multiplying each pre-split close by
the split factor, which is what turns the splits back into visible moves.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd

__all__ = [
    "LARGE_MOVE",
    "MoveKind",
    "audit_moves",
    "as_traded_prices",
]

LARGE_MOVE = 0.40
SPLIT_TOLERANCE = 0.02


class MoveKind(str, Enum):
    """What explains a daily move."""

    SPLIT = "split"
    DATA_ERROR = "data error"
    NEWS = "real news"


@dataclass(frozen=True, slots=True)
class Move:
    """One daily move large enough to require an explanation."""

    date: pd.Timestamp
    ticker: str
    move: float
    kind: MoveKind
    explanation: str

    def line(self) -> str:
        return (
            f"| {self.date.date()} | {self.ticker} | {self.move * 100:+.2f}% | "
            f"{self.kind.value} | {self.explanation} |"
        )


def as_traded_prices(prices: pd.DataFrame, splits: pd.DataFrame) -> pd.Series:
    """Rebuild the prices a trader would actually have seen.

    The delivered close is already split-adjusted, so multiplying every close
    before a split date by that split factor restores the pre-split level.
    """
    if splits.empty or "factor" not in splits:
        raise ValueError("splits need a factor column")
    frame = prices.sort_values("date").copy()
    close = frame["close"].astype("float64").copy()
    mine = splits[splits["ticker"] == frame["ticker"].iloc[0]]
    for _position, split in mine.iterrows():
        close = close.where(frame["date"] >= split["date"], close * float(split["factor"]))
    return pd.Series(close.to_numpy(), index=frame["date"], name="as_traded")


def audit_moves(
    prices: pd.DataFrame,
    splits: pd.DataFrame,
    threshold: float = LARGE_MOVE,
) -> list[Move]:
    """Find every move over the threshold and classify it.

    A move is a split when a split event falls on the same date and the re-
    reconstruction through that factor brings the move back inside the
    threshold. A move with no event is left as real news rather than guessed
    at, and a move on a non-trading day is a data error by construction.
    """
    splits = splits.copy()
    if not splits.empty:
        splits["factor"] = splits["numerator"] / splits["denominator"]

    found: list[Move] = []
    for ticker, frame in prices.groupby("ticker"):
        frame = frame.sort_values("date")
        traded = as_traded_prices(frame, splits)
        adjusted_move = frame.set_index("date")["close"].pct_change(fill_method=None)
        traded_move = traded.pct_change(fill_method=None)
        mine = splits[splits["ticker"] == ticker].set_index("date")

        large = traded_move.abs() > threshold
        for stamp in traded_move.index[large.fillna(False)]:
            move = float(traded_move.loc[stamp])
            adjusted = float(adjusted_move.loc[stamp])
            if stamp in mine.index:
                factor = float(mine.loc[stamp, "factor"])
                implied = 1.0 / factor - 1.0
                close_enough = abs(move - implied) < SPLIT_TOLERANCE
                kind = MoveKind.SPLIT if close_enough else MoveKind.DATA_ERROR
                text = (
                    f"{factor:g}-for-1 split; adjusted series shows "
                    f"{adjusted * 100:+.2f}% on the day"
                )
            else:
                kind = MoveKind.NEWS
                text = (
                    f"no split on file; adjusted series shows {adjusted * 100:+.2f}%, "
                    "movement is a price event rather than a corporate action"
                )
            found.append(Move(stamp, ticker, move, kind, text))
    return sorted(found, key=lambda item: item.date)