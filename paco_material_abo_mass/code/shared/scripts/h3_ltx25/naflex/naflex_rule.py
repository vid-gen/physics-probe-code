"""Apply the subset protocol to LTX-2.5 and MiniMax-H3 material readouts.

Remove each model's invalid instances from the fixed evaluation set. Report
scores on its resulting pair set separately from the shared-set ranking.
"""
NEW_ROWS = frozenset({"ltx25_22b", "minimax_h3"})


def apply():
    import mass_probe.v2_fair.readout.config as C
    import mass_probe.v2_fair.readout.invalid_union as IU
    C.MATERIAL_UNRANKED_DEFAULT = frozenset(C.MATERIAL_UNRANKED_DEFAULT | NEW_ROWS)
    C.UNION_EXCLUDE_DEFAULT = frozenset(C.UNION_EXCLUDE_DEFAULT | NEW_ROWS)
    IU.UNION_EXCLUDE_DEFAULT = C.UNION_EXCLUDE_DEFAULT
    print(f"[naflex_rule] MATERIAL_UNRANKED_DEFAULT={sorted(C.MATERIAL_UNRANKED_DEFAULT)} "
          f"UNION_EXCLUDE_DEFAULT={sorted(IU.UNION_EXCLUDE_DEFAULT)}", flush=True)
