#!/bin/bash
S=${SUPP_CODE}/ltx/smoke_extract.sh
bash $S v2f_nofb nofb L29; echo "[chain] nofb rc=$?"
bash $S v2f fb L29; echo "[chain] fb rc=$?"
bash $S lw_s0.420 lwfb L29 L31; echo "[chain] lwfb rc=$?"
echo "[chain] END"
