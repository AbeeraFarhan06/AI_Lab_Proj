from pathlib import Path
import sys

sys.path.insert(0, str(Path("tmp/pdf_inspection").resolve()))
import pymupdf as fitz
from PIL import Image, ImageDraw

OUT = Path("tmp/pdfs")
OUT.mkdir(parents=True, exist_ok=True)
FILES = [
    Path("output/pdf/oel_delivery_report.pdf"),
    Path("output/pdf/autonomous_delivery_lab_study_guide.pdf"),
]

for path in FILES:
    document = fitz.open(path)
    thumbnails = []
    for number, page in enumerate(document, start=1):
        pixmap = page.get_pixmap(matrix=fitz.Matrix(0.35, 0.35), alpha=False)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        ImageDraw.Draw(image).text((4, 4), str(number), fill="red")
        thumbnails.append(image)

    columns = 4
    gap = 8
    cell_width = max(image.width for image in thumbnails)
    cell_height = max(image.height for image in thumbnails)
    rows = (len(thumbnails) + columns - 1) // columns
    sheet = Image.new(
        "RGB",
        (columns * cell_width + (columns + 1) * gap,
         rows * cell_height + (rows + 1) * gap),
        "white",
    )
    for index, image in enumerate(thumbnails):
        x = gap + (index % columns) * (cell_width + gap)
        y = gap + (index // columns) * (cell_height + gap)
        sheet.paste(image, (x, y))

    contact = OUT / f"{path.stem}_contact.png"
    sheet.save(contact)
    print(path.name, "pages", len(document), "contact", contact)
    inspect_pages = [len(document)] if "report" in path.stem else [18, 19, 20, 22]
    for page_number in inspect_pages:
        if page_number <= len(document):
            pixmap = document[page_number - 1].get_pixmap(
                matrix=fitz.Matrix(1.25, 1.25), alpha=False
            )
            pixmap.save(OUT / f"{path.stem}_page_{page_number}.png")
    starts = [page.get_text()[:80].replace("\n", " | ") for page in document]
    print("Page starts:", starts)
