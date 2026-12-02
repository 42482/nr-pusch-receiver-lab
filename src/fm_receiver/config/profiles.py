"""Validation for named experiment profiles."""

from .schema import DMRSConfig, LinkConfig


def validate_profile(config: LinkConfig):
    if config.profile is None:
        return
    if config.profile != "round1":
        raise ValueError(f"Unknown system profile: {config.profile!r}")
    s, r = config.system, config.baseline
    if s.layout_version != 1:
        raise ValueError("round1 requires layout_version=1")
    if (s.mcs_table, s.mcs_index, s.n_size_bwp) != (1, 9, 4):
        raise ValueError("round1 requires MCS table 1, index 9 and 4 PRB")
    if config.dmrs != DMRSConfig():
        raise ValueError("round1 requires the frozen DMRS layout")
    if (r.interpolation, r.equalizer, r.demapping, r.precision) != ("lin", "lmmse", "maxlog", "single"):
        raise ValueError("round1 requires lin/lmmse/maxlog/single baseline settings")
