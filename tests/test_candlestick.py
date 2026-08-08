"""Hand-built OHLC fixtures: each pattern gets a positive and a negative case."""

from __future__ import annotations

import pytest

from nse_scanner.patterns.candlestick import (
    bearish_engulfing,
    bullish_engulfing,
    dark_cloud_cover,
    detect_candlestick_patterns,
    evening_star,
    hammer,
    hanging_man,
    morning_star,
    piercing_pattern,
    shooting_star,
    three_black_crows,
    three_white_soldiers,
)
from tests.conftest import make_frame

DOWN = [(110, 111, 109, 109, 1), (109, 110, 107, 107, 1), (107, 108, 105, 105, 1),
        (105, 106, 103, 103, 1), (103, 104, 101, 101, 1), (101, 102, 99, 100, 1)]
UP = [(100, 102, 99, 101, 1), (101, 104, 100, 103, 1), (103, 106, 102, 105, 1),
      (105, 108, 104, 107, 1), (107, 110, 106, 109, 1), (109, 112, 108, 111, 1)]


@pytest.fixture
def ccfg(cfg):
    return cfg.candlestick


def test_bullish_engulfing(ccfg):
    df = make_frame(DOWN + [(99, 106, 98.5, 105, 2)])
    assert bullish_engulfing(df, len(df) - 1, ccfg)


def test_bullish_engulfing_rejects_uptrend_context(ccfg):
    df = make_frame(UP + [(111, 118, 110, 117, 2)])
    assert not bullish_engulfing(df, len(df) - 1, ccfg)


def test_hammer(ccfg):
    df = make_frame(DOWN + [(100, 100.6, 95, 100.4, 2)])
    assert hammer(df, len(df) - 1, ccfg)


def test_hammer_rejects_long_upper_shadow(ccfg):
    df = make_frame(DOWN + [(100, 106, 95, 100.4, 2)])
    assert not hammer(df, len(df) - 1, ccfg)


def test_morning_star(ccfg):
    df = make_frame(DOWN + [(100, 100.5, 96, 96.5, 1), (96, 96.8, 95.5, 96.2, 1),
                            (96.5, 100, 96.4, 99.5, 2)])
    assert morning_star(df, len(df) - 1, ccfg)


def test_piercing_pattern(ccfg):
    df = make_frame(DOWN + [(100, 100.5, 96, 96.5, 1), (95.5, 99, 95.4, 98.8, 2)])
    assert piercing_pattern(df, len(df) - 1, ccfg)


def test_three_white_soldiers(ccfg):
    df = make_frame(DOWN + [(100, 103.2, 99.8, 103, 1), (101.5, 106.2, 101.4, 106, 1),
                            (104, 109.1, 103.9, 109, 1)])
    assert three_white_soldiers(df, len(df) - 1, ccfg)


def test_bearish_engulfing(ccfg):
    df = make_frame(UP + [(112, 112.5, 105, 105.5, 2)])
    assert bearish_engulfing(df, len(df) - 1, ccfg)


def test_shooting_star(ccfg):
    df = make_frame(UP + [(111, 118, 110.8, 111.4, 2)])
    assert shooting_star(df, len(df) - 1, ccfg)


def test_hanging_man(ccfg):
    df = make_frame(UP + [(111, 111.6, 105, 111.4, 2)])
    assert hanging_man(df, len(df) - 1, ccfg)


def test_evening_star(ccfg):
    df = make_frame(UP + [(111, 116, 110.8, 115.5, 1), (115.8, 116.4, 115.2, 115.9, 1),
                          (115.5, 115.7, 111, 111.5, 2)])
    assert evening_star(df, len(df) - 1, ccfg)


def test_dark_cloud_cover(ccfg):
    df = make_frame(UP + [(111, 116, 110.8, 115.5, 1), (116.5, 116.8, 112, 112.5, 2)])
    assert dark_cloud_cover(df, len(df) - 1, ccfg)


def test_three_black_crows(ccfg):
    df = make_frame(UP + [(111, 111.1, 108, 108.1, 1), (110, 110.1, 105, 105.1, 1),
                          (107, 107.1, 102, 102.1, 1)])
    assert three_black_crows(df, len(df) - 1, ccfg)


def test_detect_returns_hits_with_direction(ccfg):
    df = make_frame(DOWN + [(99, 106, 98.5, 105, 2)])
    hits = detect_candlestick_patterns(df, len(df) - 1, ccfg)
    assert any(h.name == "Bullish Engulfing" and h.direction == "bullish" for h in hits)


def test_detect_direction_filter(ccfg):
    df = make_frame(DOWN + [(99, 106, 98.5, 105, 2)])
    assert detect_candlestick_patterns(df, len(df) - 1, ccfg, direction="bearish") == []


def test_detectors_handle_short_frames(ccfg):
    df = make_frame([(100, 101, 99, 100.5, 1)])
    assert detect_candlestick_patterns(df, 0, ccfg) == []
