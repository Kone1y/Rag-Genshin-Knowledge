import pytest
from pathlib import Path


class TestDocumentParser:
    def test_parse_txt_file(self, tmp_path):
        from app.services.document_parser import DocumentParser
        parser = DocumentParser()
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("Hello world. This is a test document.\nSecond paragraph here.", encoding="utf-8")
        result = parser.parse(txt_file)
        assert len(result) > 0
        assert "Hello world" in result[0]

    def test_parse_md_file(self, tmp_path):
        from app.services.document_parser import DocumentParser
        parser = DocumentParser()
        md_file = tmp_path / "test.md"
        md_file.write_text("# Title\n\nSome markdown content.\n\n## Section 2\nMore content.", encoding="utf-8")
        result = parser.parse(md_file)
        assert len(result) > 0
        assert "Title" in result[0]

    def test_parse_html_file(self, tmp_path):
        from app.services.document_parser import DocumentParser
        parser = DocumentParser()
        html_file = tmp_path / "test.html"
        html_file.write_text("<html><body><h1>Hello</h1><p>Content paragraph.</p></body></html>", encoding="utf-8")
        result = parser.parse(html_file)
        assert len(result) > 0
        assert "Hello" in result[0]

    def test_unsupported_format_raises(self, tmp_path):
        from app.services.document_parser import DocumentParser, UnsupportedFormatError
        parser = DocumentParser()
        bad_file = tmp_path / "test.xyz"
        bad_file.write_text("nothing", encoding="utf-8")
        with pytest.raises(UnsupportedFormatError):
            parser.parse(bad_file)

    def test_nonexistent_file_raises(self):
        from app.services.document_parser import DocumentParser, FileNotFoundError_
        parser = DocumentParser()
        with pytest.raises(FileNotFoundError_):
            parser.parse(Path("nonexistent.pdf"))
