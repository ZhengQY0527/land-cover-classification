"""Resolve a Chinese typeface for the manuscript figures using installed fonts."""
from matplotlib import font_manager


def chinese_family():
    available = {entry.name for entry in font_manager.fontManager.ttflist}
    for family in ('Microsoft YaHei', 'Noto Sans CJK SC', 'Source Han Sans SC', 'PingFang SC', 'SimHei'):
        if family in available:
            return family
    raise RuntimeError('Install a Chinese font such as Noto Sans CJK SC or Microsoft YaHei before drawing the figures.')
