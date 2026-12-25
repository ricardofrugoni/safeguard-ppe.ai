#!/usr/bin/env python3
"""Avalia um detector por classe, em confiança fixa, com intervalo de 95%."""

import argparse
import json
from pathlib import Path

import numpy as np

CLASSES = ["head", "helmet"]
EXTENSOES = {".jpg", ".jpeg", ".png", ".webp"}


def iou(caixa, caixas):
    inicio = np.maximum(caixa[:2], caixas[:, :2])
    fim = np.minimum(caixa[2:], caixas[:, 2:])
    intersecao = np.clip(fim - inicio, 0, None).prod(axis=1)
    areas = (caixas[:, 2:] - caixas[:, :2]).prod(axis=1)
    return intersecao / ((caixa[2:] - caixa[:2]).prod() + areas - intersecao)


def associar(predicoes, reais, minimo=0.5):
    """Liga cada predição a no máximo uma caixa real.

    predicoes: (n, 5) com x1, y1, x2, y2, confiança. reais: (m, 4).
    Retorna, por predição em ordem de confiança, (confiança, índice real ou -1).
    """
    usadas, saida = set(), []
    for predicao in predicoes[np.argsort(-predicoes[:, 4], kind="stable")]:
        escolhida = -1
        if len(reais):
            valores = iou(predicao[:4], reais)
            for j in np.argsort(-valores):
                if valores[j] < minimo:
                    break
                if int(j) not in usadas:
                    escolhida = int(j)
                    usadas.add(escolhida)
                    break
        saida.append((float(predicao[4]), escolhida))
    return saida


def metricas(confianca, acerto, imagem, reais_por_imagem, corte, pesos=None):
    """AP50, precisão e recall; pesos repete imagens no bootstrap."""
    pesos = np.ones(len(reais_por_imagem)) if pesos is None else pesos
    total = float((reais_por_imagem * pesos).sum())
    if total == 0:
        return np.nan, np.nan, np.nan
    ordem = np.argsort(-confianca, kind="stable")
    peso = pesos[imagem[ordem]]
    acumulado = np.cumsum(acerto[ordem] * peso)
    previstas = np.cumsum(peso)
    recall = acumulado / total
    precisao = np.divide(acumulado, previstas, out=np.zeros_like(acumulado), where=previstas > 0)
    envelope = np.maximum.accumulate(precisao[::-1])[::-1]
    ap = float(np.mean([envelope[recall >= r].max(initial=0) for r in np.linspace(0, 1, 101)]))
    dentro = int((confianca >= corte).sum())
    if dentro == 0:
        return ap, np.nan, 0.0
    return ap, float(precisao[dentro - 1]), float(recall[dentro - 1])


def arredondar(valor):
    """JSON não aceita NaN: métrica indefinida vira None."""
    return None if np.isnan(valor) else round(float(valor), 4)


def coletar(modelo, pasta, imgsz):
    """Executa o modelo e associa as predições às anotações."""
    dados = {c: {"conf": [], "acerto": [], "imagem": [], "reais": [], "lados": [], "vistos": []}
             for c in range(len(CLASSES))}
    imagens = sorted(p for p in (Path(pasta) / "images").iterdir() if p.suffix.lower() in EXTENSOES)
    for i, caminho in enumerate(imagens):
        resultado = modelo.predict(str(caminho), conf=0.01, imgsz=imgsz, verbose=False)[0]
        altura, largura = resultado.orig_shape
        caixas = np.c_[resultado.boxes.xyxy.cpu().numpy(), resultado.boxes.conf.cpu().numpy()]
        classes = resultado.boxes.cls.cpu().numpy().astype(int)
        texto = (Path(pasta) / "labels" / f"{caminho.stem}.txt").read_text().split()
        rotulos = np.array(texto, dtype=float).reshape(-1, 5)
        for c, d in dados.items():
            r = rotulos[rotulos[:, 0] == c][:, 1:] * [largura, altura, largura, altura]
            reais = np.c_[r[:, :2] - r[:, 2:] / 2, r[:, :2] + r[:, 2:] / 2]
            pares = associar(caixas[classes == c], reais)
            melhor = np.zeros(len(reais))
            for confianca, j in pares:
                d["conf"].append(confianca)
                d["acerto"].append(j >= 0)
                d["imagem"].append(i)
                if j >= 0:
                    melhor[j] = confianca
            d["reais"].append(len(reais))
            d["vistos"].extend(melhor)
            d["lados"].extend(np.sqrt(r[:, 2] * r[:, 3]) * 640 / max(largura, altura))
    return {c: {k: np.array(v) for k, v in d.items()} for c, d in dados.items()}


def escolher_corte(dados, beta=2.0):
    """Confiança que maximiza F2 de head: perder alguém sem capacete custa mais."""
    d = dados[0]
    melhor, corte_escolhido = -1.0, 0.4
    for corte in np.arange(0.10, 0.81, 0.05):
        _, p, r = metricas(d["conf"], d["acerto"], d["imagem"], d["reais"], corte)
        if np.isnan(p) or p + r == 0:
            continue
        f = (1 + beta**2) * p * r / (beta**2 * p + r)
        if f > melhor:
            melhor, corte_escolhido = f, float(round(corte, 2))
    return corte_escolhido


def resumir(dados, corte, repeticoes=500):
    gerador, saida = np.random.default_rng(0), {}
    for c, nome in enumerate(CLASSES):
        d = dados[c]
        n = len(d["reais"])
        entrada = (d["conf"], d["acerto"], d["imagem"].astype(int), d["reais"], corte)
        amostras = np.array([
            metricas(*entrada, np.bincount(gerador.integers(0, n, n), minlength=n).astype(float))
            for _ in range(repeticoes)])
        faixa = [np.percentile(coluna[~np.isnan(coluna)], [2.5, 97.5]) if (~np.isnan(coluna)).any()
                 else (np.nan, np.nan) for coluna in amostras.T]
        saida[nome] = {"objetos": int(d["reais"].sum())}
        for k, (metrica, valor) in enumerate(zip(("ap50", "precisao", "recall"), metricas(*entrada))):
            saida[nome][metrica] = {"valor": arredondar(valor),
                                    "ic95": [arredondar(v) for v in faixa[k]]}
        saida[nome]["recall_por_tamanho_640px"] = {
            rotulo: {"objetos": int(m.sum()),
                     "recall": round(float((d["vistos"][m] >= corte).mean()), 4) if m.any() else None}
            for rotulo, m in (("ate_32", d["lados"] < 32),
                              ("32_a_64", (d["lados"] >= 32) & (d["lados"] < 64)),
                              ("acima_64", d["lados"] >= 64))}
    return saida


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pesos")
    parser.add_argument("--dados", type=Path, default=Path("datasets/epi"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--escolher-corte", metavar="CONJUNTO",
                        help="escolhe a confiança neste conjunto, ex.: hhw_validacao")
    parser.add_argument("--conjuntos", nargs="+", default=["teste_interno", "teste_externo"])
    parser.add_argument("--saida", type=Path)
    args = parser.parse_args()

    from ultralytics import YOLO
    modelo = YOLO(args.pesos)
    nomes = [modelo.names[i] for i in sorted(modelo.names)]
    if nomes != CLASSES:
        parser.error(f"o modelo tem as classes {nomes}; esperado {CLASSES}")

    corte = args.conf
    if args.escolher_corte:
        corte = escolher_corte(coletar(modelo, args.dados / args.escolher_corte, args.imgsz))
    relatorio = {"pesos": Path(args.pesos).name, "imgsz": args.imgsz, "confianca": corte, "iou": 0.5}
    for conjunto in args.conjuntos:
        relatorio[conjunto] = resumir(coletar(modelo, args.dados / conjunto, args.imgsz), corte)
    texto = json.dumps(relatorio, ensure_ascii=False, indent=2)
    print(texto)
    if args.saida:
        args.saida.write_text(texto + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
