"""Testes de regressão das falhas encontradas na auditoria."""

import json
import sys
import re
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.config import AppConfig, DatasetConfig, VisualizationConfig
from src.dataset_manager import DatasetManager
from src.detector import PPEDetector
from src.visualizer import Visualizer

ROOT = Path(__file__).resolve().parent.parent


def test_api_key_vem_do_ambiente(monkeypatch):
    monkeypatch.setenv("ROBOFLOW_API_KEY", "chave-de-teste")
    assert DatasetConfig().api_key == "chave-de-teste"


def test_download_sem_chave_explica_o_problema(monkeypatch, tmp_path):
    monkeypatch.delenv("ROBOFLOW_API_KEY", raising=False)
    manager = DatasetManager(DatasetConfig(base_path=str(tmp_path)))
    with pytest.raises(RuntimeError, match="ROBOFLOW_API_KEY"):
        manager.download_dataset()


@pytest.mark.parametrize("arquivo", ["src/config.py", "Visao_segura.ipynb"])
def test_sem_chave_fixa_no_codigo(arquivo):
    texto = (ROOT / arquivo).read_text(encoding="utf-8")
    assert not re.search(r'api_key(: str)?\s*=\s*\\?"[A-Za-z0-9]{16,}', texto)


def test_caminhos_padrao_ficam_no_projeto():
    config = AppConfig()
    assert Path(config.dataset.base_path) == ROOT / "datasets" / "ppe"
    assert Path(config.best_model_path) == ROOT / "runs/ppe_model/weights/best.pt"


@pytest.mark.parametrize("cuda,lote,cache", [(False, 8, False), (True, 64, True)])
def test_treino_se_adapta_ao_hardware(monkeypatch, cuda, lote, cache):
    recebido = {}

    class ModeloFalso:
        names = {0: "head"}

        def train(self, **kwargs):
            recebido.update(kwargs)

    monkeypatch.setattr("torch.cuda.is_available", lambda: cuda)
    detector = PPEDetector(AppConfig().model)
    detector._model = ModeloFalso()
    detector.train("data.yaml", "runs", "teste")

    assert recebido["device"] == (0 if cuda else "cpu")
    assert (recebido["batch"], recebido["cache"]) == (lote, cache)


def test_src_entrega_bgr_ao_modelo():
    vermelho = Image.new("RGB", (4, 4), (255, 0, 0))
    visualizer = Visualizer(VisualizationConfig())
    bgr = visualizer.pil_to_numpy(vermelho)
    assert tuple(bgr[0, 0]) == (0, 0, 255)
    assert np.array_equal(np.array(visualizer.numpy_to_pil(bgr)), np.array(vermelho))


def test_notebook_entrega_bgr_ao_modelo():
    """Executa detect_ppe do notebook com um modelo que registra a entrada."""
    notebook = json.loads((ROOT / "Visao_segura.ipynb").read_text(encoding="utf-8"))
    fonte = next(
        "".join(c["source"]) for c in notebook["cells"]
        if "def detect_ppe" in "".join(c["source"])
    )
    funcao = fonte[fonte.index("def detect_ppe"):fonte.index("with gr.Blocks")]
    recebido = {}

    class ModeloFalso:
        names = {}

        def predict(self, imagem, **kwargs):
            recebido["imagem"] = imagem
            return [type("Resultado", (), {"boxes": []})()]

    import cv2
    escopo = {"np": np, "cv2": cv2, "Image": Image, "model_cache": ModeloFalso()}
    exec(funcao, escopo)
    saida, _ = escopo["detect_ppe"](Image.new("RGB", (4, 4), (255, 0, 0)), 0.4, True, True)

    assert tuple(recebido["imagem"][0, 0]) == (0, 0, 255)
    assert saida.getpixel((0, 0)) == (255, 0, 0)


@pytest.mark.parametrize("args,esperado", [([], False), (["--share"], True)])
def test_link_publico_so_quando_pedido(monkeypatch, args, esperado):
    import main

    chamada = {}

    class AppFalso:
        def __init__(self, config):
            pass

        def get_system_info(self):
            return ""

        def run_full_pipeline(self, **kwargs):
            chamada.update(kwargs)

    monkeypatch.setattr(main, "PPEDetectionApp", AppFalso)
    monkeypatch.setattr(sys, "argv", ["main.py", "--skip-training", "--model-path", "x.pt", *args])
    main.main()

    assert chamada["share"] is esperado
    assert chamada["model_path"] == "x.pt"


def test_servidor_local_por_padrao():
    import inspect

    from src.app import PPEDetectionApp
    from src.gradio_interface import GradioInterface

    assert inspect.signature(PPEDetectionApp.launch_interface).parameters["share"].default is False
    parametros = inspect.signature(GradioInterface.launch).parameters
    assert parametros["share"].default is False
    assert parametros["server_name"].default == "127.0.0.1"
