from pathlib import Path
import re

SUPPORTED_EXTENSIONS = {".txt", ".md", ".html", ".htm", ".pdf", ".docx"}


class UnsupportedFormatError(ValueError):
    pass


class FileNotFoundError_(FileNotFoundError):
    pass


class DocumentParser:
    """Parse multiple document formats into plain text paragraphs."""

    def parse(self, file_path: Path) -> list[str]:
        if not file_path.exists():
            raise FileNotFoundError_(f"File not found: {file_path}")

        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            raise UnsupportedFormatError(f"Unsupported format: {ext}")

        text = file_path.read_text(encoding="utf-8")

        if ext in {".html", ".htm"}:
            text = self._strip_html(text)
        elif ext == ".md":
            pass  # markdown split by paragraphs
        elif ext == ".pdf":
            text = self._parse_pdf(file_path)
        elif ext == ".docx":
            text = self._parse_docx(file_path)

        return self._split_paragraphs(text)

    def _strip_html(self, html: str) -> str:
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "html.parser")
        return soup.get_text(separator="\n")

    def _parse_pdf(self, file_path: Path) -> str:
        import pypdf
        reader = pypdf.PdfReader(str(file_path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)

    def _parse_docx(self, file_path: Path) -> str:
        from docx import Document
        doc = Document(str(file_path))
        return "\n\n".join(p.text for p in doc.paragraphs if p.text.strip())

    def _split_paragraphs(self, text: str) -> list[str]:
        raw = re.split(r"\n{2,}", text.strip())
        cleaned = [re.sub(r"\s+", " ", p.strip()) for p in raw]
        return [p for p in cleaned if p]
