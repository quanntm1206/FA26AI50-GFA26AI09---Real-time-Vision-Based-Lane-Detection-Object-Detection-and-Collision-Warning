from pathlib import Path
from contextlib import redirect_stdout
import tempfile

from adas_baselines.notebook_smoke import run_notebook


class AsciiWriter:
    def write(self, value: str) -> int:
        value.encode("ascii")
        return len(value)

    def flush(self) -> None:
        return None


def test_run_notebook_executes_code_cells_in_order() -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "smoke.ipynb"
        path.write_text(
            '{"cells":['
            '{"cell_type":"code","source":["value = 40\\n"]},'
            '{"cell_type":"markdown","source":["ignored"]},'
            '{"cell_type":"code","source":["assert value + 2 == 42\\n"]}'
            '],"nbformat":4,"nbformat_minor":5,"metadata":{}}',
            encoding="utf-8",
        )

        result = run_notebook(path)

    assert result.code_cells == 2
    assert result.path == path


def test_run_notebook_captures_unicode_output_independent_of_console_encoding() -> None:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "unicode.ipynb"
        path.write_text(
            '{"cells":[{"cell_type":"code","source":["print(\\"bỏ qua\\")"]}],'
            '"nbformat":4,"nbformat_minor":5,"metadata":{}}',
            encoding="utf-8",
        )
        with redirect_stdout(AsciiWriter()):
            result = run_notebook(path)

    assert result.code_cells == 1
