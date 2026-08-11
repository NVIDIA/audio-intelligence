import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULES = [
    REPO_ROOT / "A2SB" / "A2SB_lightning_module.py",
    REPO_ROOT / "A2SB" / "A2SB_lightning_module_api.py",
]


def _predict_step_has_breakpoint(class_node: ast.ClassDef) -> bool:
    for item in class_node.body:
        if isinstance(item, ast.FunctionDef) and item.name == "predict_step":
            for node in ast.walk(item):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "breakpoint"
                ):
                    return True
    return False


def test_stft_bridge_model_predict_step_no_breakpoint():
    """Ensure STFTBridgeModel.predict_step does not contain debugger calls."""
    for module_path in MODULES:
        source = module_path.read_text()
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ClassDef)
                and node.name == "STFTBridgeModel"
                and _predict_step_has_breakpoint(node)
            ):
