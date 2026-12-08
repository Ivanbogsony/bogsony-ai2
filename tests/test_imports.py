import ast
from graphlib import TopologicalSorter
from importlib import import_module
from importlib.util import resolve_name
from pathlib import Path


def test_project_modules_import_without_cycles():
    root = Path(__file__).resolve().parents[1]
    sources = {path.stem: path for path in root.glob("*.py")}
    for path in (root / "models_catalog").glob("*.py"):
        name = "models_catalog" if path.stem == "__init__" else f"models_catalog.{path.stem}"
        sources[name] = path

    graph = TopologicalSorter()
    for name, path in sources.items():
        graph.add(name)
        for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
            if isinstance(node, ast.Import):
                references = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                package = name if path.stem == "__init__" else name.rpartition(".")[0]
                module = resolve_name("." * node.level + (node.module or ""), package) if node.level else node.module
                references = [f"{module}.{alias.name}" if f"{module}.{alias.name}" in sources else module
                              for alias in node.names]
            else:
                continue
            graph.add(name, *(reference for reference in references if reference in sources))

    for name in reversed(tuple(graph.static_order())):
        import_module(name)
