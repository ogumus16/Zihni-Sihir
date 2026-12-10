#!/usr/bin/env bash
# T2 sürüm 2: GTX 1650 (WSL) sınamaları (§24.50 D). Çalıştırma: bash wsl_sinama.sh
set -e
KAYNAK="/mnt/c/Users/gumus/Documents/YZ_Deney/özet/T2_istila_v2"
HEDEF="$HOME/o6/T2_istila_v2"
mkdir -p "$HEDEF" && cp "$KAYNAK"/*.py "$HEDEF"/ && cd "$HEDEF"
echo "== kod özetleri (KOD_LISTESI: o6_istila 863504fb7d8eb381, test e254df3ad74a3f68, jax_e feddeaec49eec69c, degerC 3e72c2be3898b961, kademe1 1cbec5d3da7f0aa3)"
for f in o6_istila.py test_o6_istila.py o6_jax_e.py o6_degerC.py o6_kademe1.py; do echo "$(sha256sum $f | cut -c1-16) $f"; done
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python3 -c "import jax; print('jax', jax.__version__, jax.devices())"
python3 test_o6_istila.py 2>&1 | grep --line-buffered -v "denge .* bitti" | tee sinama_gtx1650.log
echo "== bitti; sonuç: $HEDEF/sinama_gtx1650.log"
