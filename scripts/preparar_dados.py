#!/usr/bin/env python3
"""Monta os conjuntos de treino, validação e teste a partir dos dois datasets.

Entradas (não são alteradas):
  datasets/ppe               Hard Hat Workers v2 (Roboflow, formato YOLOv8)
  datasets/construction-ppe  Construction-PPE (Ultralytics)

Saída: datasets/epi, com as classes head (0) e helmet (1).
"""

import argparse
import csv
import random
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
CLASSES = ["head", "helmet"]
HHW_CLASSES = {0: 0, 1: 1}   # head, helmet; person é descartada
CPPE_CLASSES = {6: 0, 0: 1}  # no_helmet, helmet
PROPORCAO_CAPACETE = 1.18    # mediana altura/largura do capacete no Hard Hat Workers
DISTANCIA_MAXIMA = 20        # bits diferentes, em 256, para considerar quase duplicata
LADO_MAXIMO = 1280


def assinatura(caminho):
    """Hash perceptual de 256 bits (gradiente horizontal)."""
    with Image.open(caminho) as imagem:
        cinza = np.asarray(imagem.convert("L").resize((17, 16)), dtype=int)
    return np.packbits(cinza[:, 1:] > cinza[:, :-1])


def distancias(assinaturas, alvo):
    return np.bitwise_count(assinaturas ^ alvo).sum(axis=1) if hasattr(np, "bitwise_count") \
        else np.unpackbits(assinaturas ^ alvo, axis=1).sum(axis=1)


def agrupar(assinaturas):
    """Atribui o mesmo grupo a imagens quase iguais, inclusive em cadeia."""
    pai = list(range(len(assinaturas)))

    def raiz(i):
        while pai[i] != i:
            pai[i] = pai[pai[i]]
            i = pai[i]
        return i

    for i in range(len(assinaturas) - 1):
        for j in np.flatnonzero(distancias(assinaturas[i + 1:], assinaturas[i]) <= DISTANCIA_MAXIMA):
            pai[raiz(i + 1 + int(j))] = raiz(i)
    return [raiz(i) for i in range(len(assinaturas))]


def ajustar_capacete(caixa, largura, altura):
    """Estende a caixa que cobre só o casco até cobrir também o rosto.

    O Hard Hat Workers marca capacete e rosto; o Construction-PPE, só o casco.
    O topo e a largura são mantidos.
    """
    cx, cy, w, h = caixa
    topo = cy - h / 2
    nova = max(h, PROPORCAO_CAPACETE * w * largura / altura)
    base = min(topo + nova, 1.0)
    return cx, (topo + base) / 2, w, base - topo


def ler_rotulos(arquivo, mapa, tamanho=None):
    linhas = []
    for linha in arquivo.read_text().splitlines():
        partes = linha.split()
        if not partes or int(partes[0]) not in mapa:
            continue
        classe = mapa[int(partes[0])]
        caixa = tuple(float(v) for v in partes[1:5])
        if tamanho and classe == 1:
            caixa = ajustar_capacete(caixa, *tamanho)
        linhas.append((classe, *caixa))
    return linhas


def dividir(itens, fracao, semente):
    """Separa validação por grupo, mantendo a proporção de imagens com head."""
    grupos = defaultdict(list)
    for item in itens:
        grupos[item["grupo"]].append(item)
    estratos = defaultdict(list)
    for chave in sorted(grupos):
        com_head = any(r[0] == 0 for item in grupos[chave] for r in item["rotulos"])
        estratos[com_head].append(grupos[chave])
    treino, validacao = [], []
    sorteio = random.Random(semente)
    for estrato in (False, True):
        lista = estratos[estrato]
        sorteio.shuffle(lista)
        meta = fracao * sum(map(len, lista))
        separados = 0
        for grupo in lista:
            destino = validacao if separados < meta else treino
            separados += len(grupo) if destino is validacao else 0
            destino.extend(grupo)
    return treino, validacao


def carregar(imagens, rotulos, mapa, origem, ajustar):
    itens = []
    for imagem in sorted(imagens.iterdir()):
        with Image.open(imagem) as aberta:
            tamanho = aberta.size
        itens.append({"imagem": imagem, "origem": origem,
                      "rotulos": ler_rotulos(rotulos / f"{imagem.stem}.txt", mapa,
                                             tamanho if ajustar else None)})
    with ThreadPoolExecutor() as pool:
        for item, valor in zip(itens, pool.map(assinatura, [i["imagem"] for i in itens])):
            item["assinatura"] = valor
    return itens


def sem_vazamento(itens, teste):
    """Retira do treino o que é quase igual a alguma imagem de teste."""
    base = np.stack([t["assinatura"] for t in teste])
    return [i for i in itens if distancias(base, i["assinatura"]).min() > DISTANCIA_MAXIMA]


def gravar(itens, saida, conjunto):
    (saida / conjunto / "images").mkdir(parents=True)
    (saida / conjunto / "labels").mkdir(parents=True)
    for item in itens:
        nome = f"{item['origem']}_{item['imagem'].stem}"
        with Image.open(item["imagem"]) as imagem:
            if max(imagem.size) > LADO_MAXIMO:
                imagem = imagem.convert("RGB")
                imagem.thumbnail((LADO_MAXIMO, LADO_MAXIMO))
                imagem.save(saida / conjunto / "images" / f"{nome}.jpg", quality=92)
            else:
                shutil.copy2(item["imagem"], saida / conjunto / "images" / f"{nome}{item['imagem'].suffix}")
        (saida / conjunto / "labels" / f"{nome}.txt").write_text(
            "".join("{} {:.6f} {:.6f} {:.6f} {:.6f}\n".format(*r) for r in item["rotulos"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hhw", type=Path, default=RAIZ / "datasets/ppe")
    parser.add_argument("--cppe", type=Path, default=RAIZ / "datasets/construction-ppe")
    parser.add_argument("--saida", type=Path, default=RAIZ / "datasets/epi")
    parser.add_argument("--manifesto", type=Path, default=RAIZ / "docs/divisao_dados.csv")
    parser.add_argument("--validacao", type=float, default=0.15)
    parser.add_argument("--semente", type=int, default=0)
    args = parser.parse_args()
    if args.saida.exists():
        parser.error(f"{args.saida} já existe; escolha outra pasta com --saida")

    hhw = carregar(args.hhw / "train/images", args.hhw / "train/labels", HHW_CLASSES, "hhw", False)
    interno = carregar(args.hhw / "test/images", args.hhw / "test/labels", HHW_CLASSES, "hhw", False)
    cppe = carregar(args.cppe / "images/train", args.cppe / "labels/train", CPPE_CLASSES, "cppe", True)
    externo = carregar(args.cppe / "images/val", args.cppe / "labels/val", CPPE_CLASSES, "cppe", True)

    conjuntos = {"teste_interno": interno, "teste_externo": externo}
    for nome, itens in (("hhw", hhw), ("cppe", cppe)):
        limpos = sem_vazamento(itens, interno + externo)
        print(f"{nome}: {len(itens) - len(limpos)} imagens retiradas por serem quase iguais ao teste")
        for item, grupo in zip(limpos, agrupar(np.stack([i["assinatura"] for i in limpos]))):
            item["grupo"] = grupo
        conjuntos[f"{nome}_treino"], conjuntos[f"{nome}_validacao"] = \
            dividir(limpos, args.validacao, args.semente)

    args.manifesto.parent.mkdir(parents=True, exist_ok=True)
    with args.manifesto.open("w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.writer(arquivo, lineterminator="\n")
        escritor.writerow(["conjunto", "imagem", "head", "helmet"])
        for conjunto, itens in sorted(conjuntos.items()):
            gravar(itens, args.saida, conjunto)
            contagem = [sum(r[0] == c for i in itens for r in i["rotulos"]) for c in (0, 1)]
            print(f"{conjunto:15} {len(itens):5} imagens  head={contagem[0]:5}  helmet={contagem[1]:5}")
            for item in sorted(itens, key=lambda i: i["imagem"].name):
                escritor.writerow([conjunto, item["imagem"].name,
                                   *(sum(r[0] == c for r in item["rotulos"]) for c in (0, 1))])

    nomes = "names: [head, helmet]\n"
    validacao = "val: [hhw_validacao/images, cppe_validacao/images]\n"
    (args.saida / "hhw.yaml").write_text(
        "train: hhw_treino/images\nval: hhw_validacao/images\n" + nomes)
    (args.saida / "completo.yaml").write_text(
        "train: [hhw_treino/images, cppe_treino/images]\n" + validacao + nomes)


if __name__ == "__main__":
    main()
