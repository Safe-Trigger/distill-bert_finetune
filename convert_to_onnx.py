from pathlib import Path

import onnx
from optimum.exporters.onnx import main_export
from transformers import AutoTokenizer


def _prepare_output_dir(path: Path) -> None:
    """Create a clean output directory for the ONNX artefacts."""
    if path.exists():
        for item in path.iterdir():
            if item.is_dir():
                # Remove leftover folders from previous exports.
                import shutil

                shutil.rmtree(item)
            else:
                item.unlink()
    else:
        path.mkdir(parents=True, exist_ok=True)


def convert_with_optimum(
    model_dir: str = "./fine_tuned_model_optimized",
    onnx_model_dir: str = "./onnx_model",
    opset: int = 18,
) -> None:
    """Converts the fine-tuned model to ONNX format and validates the graph."""

    model_path = Path(model_dir)
    output_path = Path(onnx_model_dir)

    if not model_path.exists():
        raise FileNotFoundError(f"Model directory not found: {model_path}")

    _prepare_output_dir(output_path)

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    print("Exporting to ONNX with Optimum (monolith graph)...")
    main_export(
        model_name_or_path=str(model_path),
        output=str(output_path),
        task="text-classification",
        opset=opset,
        monolith=True,
        do_validation=False,
        no_post_process=True,
    )

    tokenizer.save_pretrained(output_path)

    onnx_model_path = output_path / "model.onnx"

    print("Validating exported ONNX graph...")
    onnx_model = onnx.load(onnx_model_path, load_external_data=True)
    onnx.checker.check_model(onnx_model)

    print(f"Model successfully converted to ONNX and saved in: {onnx_model_path}")


if __name__ == "__main__":
    convert_with_optimum()
