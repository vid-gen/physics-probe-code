"""Apply the existing name-based fallback rule of the siglip2_so400m_naflex row unchanged to the two new rows
(no existing file is modified; the two name sets are only extended inside this process).

Existing rule (read-only references):
  config.py:62  MATERIAL_UNRANKED_DEFAULT = frozenset({"siglip2_so400m_naflex"})   -> summary.is_ranked (summary.py:62-71): not ranked on material
  config.py:63  UNION_EXCLUDE_DEFAULT     = frozenset({"siglip2_so400m_naflex"})   -> invalid_union.union_eligibility (invalid_union.py:28-46): not added to the global drop set
  pipeline.py:155-169  not in the union and has its own invalid instances -> its own invalid instances are removed on top of the frozen drop set (pair_set_differs=True, 'different pair set')
  summary.py:185-186 / 192-212  rows with pair_set_differs are never ranked and are bootstrapped separately on their own pair set
The mass leaderboard is unaffected (the naflex mass row has ranked=True; MASS_UNRANKED_DEFAULT is unchanged)."""
NEW_ROWS = frozenset({"ltx25_22b", "minimax_h3"})


def apply():
    import mass_probe.v2_fair.readout.config as C
    import mass_probe.v2_fair.readout.invalid_union as IU
    C.MATERIAL_UNRANKED_DEFAULT = frozenset(C.MATERIAL_UNRANKED_DEFAULT | NEW_ROWS)
    C.UNION_EXCLUDE_DEFAULT = frozenset(C.UNION_EXCLUDE_DEFAULT | NEW_ROWS)
    IU.UNION_EXCLUDE_DEFAULT = C.UNION_EXCLUDE_DEFAULT
    print(f"[naflex_rule] MATERIAL_UNRANKED_DEFAULT={sorted(C.MATERIAL_UNRANKED_DEFAULT)} "
          f"UNION_EXCLUDE_DEFAULT={sorted(IU.UNION_EXCLUDE_DEFAULT)}", flush=True)
