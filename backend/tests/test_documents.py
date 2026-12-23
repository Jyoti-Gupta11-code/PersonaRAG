"""Offline tests with disposable files only."""
import sys
from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject
import pytest
from pydantic import ValidationError

from app.config import Settings
from app.services.document_loader import load_documents
from app.services.document_processor import process_documents
from app.utils.text_cleaner import clean_text
from scripts.inspect_documents import main


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(_env_file=None, knowledge_base_path=tmp_path, chunk_size=20, chunk_overlap=5)


@pytest.mark.parametrize("extension", ["txt", "md", "markdown"])
def test_text_loader(settings, extension):
    root = settings.knowledge_base_path
    path = root / "notes" / f"sample.{extension}"
    path.parent.mkdir()
    path.write_text("# C++ and café", encoding="utf-8-sig")
    doc, = load_documents(path, root)
    assert doc.page_content == "# C++ and café"
    assert doc.metadata == dict(source=f"notes/{path.name}", file_name=path.name, file_type=extension)


def test_pdf(settings, caplog):
    pdf = PdfWriter()
    pdf.add_blank_page(300, 300)
    page = pdf.add_blank_page(300, 300)
    font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                             NameObject("/Subtype"): NameObject("/Type1"),
                             NameObject("/BaseFont"): NameObject("/Helvetica")})
    page["/Resources"][NameObject("/Font")] = DictionaryObject({NameObject("/F1"): font})
    stream = DecodedStreamObject()
    stream.set_data(b"BT /F1 12 Tf 70 70 Td (Sample page) Tj ET")
    page.replace_contents(stream)
    pdf.write(settings.knowledge_base_path / "demo.pdf")
    result = process_documents(settings)
    chunk, = result.chunks
    assert chunk.page_content == "Sample page"
    assert chunk.metadata == dict(source="demo.pdf", file_name="demo.pdf", file_type="pdf",
                                  page_number=2, chunk_index=0)
    assert "OCR" in caplog.text


def test_cleaning():
    assert clean_text("# Title  \r\n\r\n \r\n  - C++ C# 25%\x00  ") == "# Title\n\n  - C++ C# 25%"


@pytest.mark.parametrize("size,overlap", [(0, 0), (-1, 0), (10, -1), (10, 10), (10, 11)])
def test_invalid_settings(size, overlap):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=size, chunk_overlap=overlap)


def test_pipeline(settings):
    root = settings.knowledge_base_path
    assert process_documents(settings).discovered == 0
    (root / ".hidden.txt").write_text("hidden")
    (root / "empty.txt").write_text("  \n")
    (root / "ignored.csv").write_text("ignored")
    (root / "broken.pdf").write_bytes(b"invalid")
    (root / "encoding.txt").write_bytes(b"\xff")
    (root / "valid.md").write_text("abcdefghijklmnopqrstuvwxyz")
    result = process_documents(settings)
    assert (result.discovered, result.loaded, result.failed, result.skipped) == (5, 1, 2, 2)
    first, second = result.chunks
    assert len(first.page_content) == 20
    assert first.page_content[-5:] == second.page_content[:5] == "pqrst"
    assert second.metadata["chunk_index"] == 1
    assert second.metadata["source"] == "valid.md"


def test_missing(settings):
    settings.knowledge_base_path = settings.knowledge_base_path / "missing"
    with pytest.raises(FileNotFoundError):
        process_documents(settings)


def test_preview(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("KNOWLEDGE_BASE_PATH", str(tmp_path))
    monkeypatch.setenv("CHUNK_SIZE", "500")
    monkeypatch.setenv("CHUNK_OVERLAP", "100")
    (tmp_path / "example.txt").write_text("sample-content")
    monkeypatch.setattr(sys, "argv", ["inspect_documents"])
    assert main() == 0
    assert "sample-content" not in capsys.readouterr().out
    monkeypatch.setattr(sys, "argv", ["inspect_documents", "--preview"])
    assert main() == 0
    assert "sample-content" in capsys.readouterr().out

