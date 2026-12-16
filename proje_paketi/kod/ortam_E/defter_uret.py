"""colab_tani.py -> o6_colab_tani.ipynb üreticisi (yardımcı; veri üretmez; §24.92).
Hücreler `# ---- Hücre` satırlarından bölünür; ilk blok açıklama (markdown), öbürleri kod hücresi; sondaki boş satırlar atılır.
Sürüm 5 defterini (`20ffd30e307ba302`) colab_tani.py sürüm 5'ten bayt bayt yeniden üretti (önceki üretici depoda değildi).
python3 defter_uret.py colab_tani.py ../defterler/o6_colab_tani.ipynb"""
import json, sys


def satirlar(b, son_nl):
    while b and b[-1] == '':
        b = b[:-1]
    out = [x + '\n' for x in b]
    if out and not son_nl:
        out[-1] = out[-1][:-1]
    return out


def uret(src, hedef):
    bloklar, cur = [], []
    for s in open(src, encoding='utf-8').read().split('\n'):
        if s.startswith('# ---- Hücre'):
            bloklar.append(cur); cur = [s]
        else:
            cur.append(s)
    bloklar.append(cur)
    cells = [dict(cell_type='markdown', metadata={}, source=satirlar(bloklar[0], True))]
    for b in bloklar[1:]:
        cells.append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=satirlar(b, False)))
    nb = dict(cells=cells, metadata=dict(accelerator='GPU', colab=dict(gpuType='T4'),
                                         kernelspec=dict(name='python3', display_name='Python 3')), nbformat=4, nbformat_minor=0)
    with open(hedef, 'w', encoding='utf-8') as f:
        f.write(json.dumps(nb, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    uret(sys.argv[1], sys.argv[2])
