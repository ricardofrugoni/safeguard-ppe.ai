"""Testes da preparação dos dados e da avaliação."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import avaliar
import preparar_dados as dados


def test_ajuste_do_capacete_mantem_topo_e_largura():
    cx, cy, w, h = dados.ajustar_capacete((0.5, 0.5, 0.1, 0.08), 1000, 1000)
    assert (cx, w) == (0.5, 0.1)
    assert cy - h / 2 == pytest.approx(0.46)
    assert h == pytest.approx(0.118)


def test_ajuste_do_capacete_respeita_a_borda_e_nao_encolhe():
    _, cy, _, h = dados.ajustar_capacete((0.5, 0.97, 0.2, 0.06), 100, 100)
    assert cy + h / 2 == pytest.approx(1.0)
    assert dados.ajustar_capacete((0.5, 0.5, 0.1, 0.3), 100, 100)[3] == pytest.approx(0.3)


def test_pessoa_e_descartada(tmp_path):
    arquivo = tmp_path / "a.txt"
    arquivo.write_text("2 0.5 0.5 0.2 0.8\n0 0.5 0.2 0.1 0.1\n")
    assert dados.ler_rotulos(arquivo, dados.HHW_CLASSES) == [(0, 0.5, 0.2, 0.1, 0.1)]


def test_quase_duplicatas_ficam_no_mesmo_lado():
    base = np.random.default_rng(0).integers(0, 256, (40, 32), dtype=np.uint8)
    copia = base[:10].copy()
    copia[:, 0] ^= 1
    grupos = dados.agrupar(np.concatenate([base, copia]))
    assert grupos[:10] == grupos[40:]
    itens = [{"grupo": g, "rotulos": [(i % 2, 0, 0, 0, 0)], "id": i} for i, g in enumerate(grupos)]
    treino, validacao = dados.dividir(itens, 0.2, 0)
    assert len(treino) + len(validacao) == 50 and validacao
    assert not {i["grupo"] for i in treino} & {i["grupo"] for i in validacao}
    assert [i["id"] for i in dados.dividir(itens, 0.2, 0)[1]] == [i["id"] for i in validacao]


def test_cada_objeto_real_conta_uma_vez():
    reais = np.array([[0, 0, 10, 10.0]])
    previstas = np.array([[0, 0, 10, 10, 0.9], [0, 0, 10, 9, 0.8], [50, 50, 60, 60, 0.7]])
    assert avaliar.associar(previstas, reais) == [(0.9, 0), (0.8, -1), (0.7, -1)]


def test_metricas_conferidas_a_mao():
    conf, acerto = np.array([0.9, 0.8, 0.3]), np.array([True, False, True])
    imagem, reais = np.array([0, 0, 1]), np.array([1, 1])
    ap, precisao, recall = avaliar.metricas(conf, acerto, imagem, reais, 0.4)
    assert (precisao, recall) == (0.5, 0.5)
    assert ap == pytest.approx((51 * 1 + 50 * 2 / 3) / 101)
    assert avaliar.metricas(conf, acerto, imagem, reais, 0.95)[2] == 0


def test_resumo_sem_deteccoes_gera_json_valido():
    import json

    vazio = {c: {"conf": np.array([]), "acerto": np.array([], dtype=bool), "imagem": np.array([]),
                 "reais": np.array([1, 2]), "lados": np.array([10, 40, 90.0]), "vistos": np.zeros(3)}
             for c in (0, 1)}
    resumo = avaliar.resumir(vazio, 0.4, repeticoes=5)
    json.dumps(resumo, allow_nan=False)
    assert resumo["head"]["recall"]["valor"] == 0
    assert resumo["head"]["precisao"]["valor"] is None


def test_validacao_local_nao_depende_da_ordem_dos_arquivos(tmp_path):
    from src.config import DatasetConfig
    from src.dataset_manager import DatasetManager

    escolhidas = []
    for nome, ordem in (("a", range(50)), ("b", reversed(range(50)))):
        config = DatasetConfig(base_path=str(tmp_path / nome))
        config.train_images_path.mkdir(parents=True)
        config.train_labels_path.mkdir(parents=True)
        for i in ordem:
            (config.train_images_path / f"{i:03d}.jpg").touch()
        DatasetManager(config).create_validation_split()
        escolhidas.append(sorted(p.name for p in config.valid_images_path.iterdir()))
    assert escolhidas[0] == escolhidas[1]
    assert escolhidas[0] != [f"{i:03d}.jpg" for i in range(10)]
