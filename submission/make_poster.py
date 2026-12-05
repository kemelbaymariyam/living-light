"""Poster PDF for Living Light (KAIST version), drawn on the course template's geometry.

Template: kaist-aic313-2026-poster-template.pptx (48 x 24 in). Positions, colours, rule weights and
font sizes of the header, the four section boxes and the references box are copied from its
slide XML; Source Sans Pro (embedded, MTX-compressed in the template) is replaced by Liberation Sans.

  python make_poster.py            -> out/Team_{ID}_poster.pdf
"""
import os
from reportlab.pdfgen import canvas
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Frame, Paragraph, Image, Spacer, Table, TableStyle
from reportlab.graphics.barcode.qr import QrCodeWidget
from reportlab.graphics.shapes import Drawing
from reportlab.graphics import renderPDF
from PIL import Image as PImage
from refs import REFS, TEAM, IDX

HERE = os.path.dirname(os.path.abspath(__file__))
A, FIG = os.path.join(HERE, "assets"), os.path.join(os.path.dirname(HERE), "writeup", "figures")
LIB = "/usr/share/fonts/truetype/liberation"
for n, f in [("Sans", "LiberationSans-Regular"), ("Sans-B", "LiberationSans-Bold"), ("Sans-I", "LiberationSans-Italic"),
             ("Sans-BI", "LiberationSans-BoldItalic"), ("Mono", "LiberationMono-Regular")]:
    pdfmetrics.registerFont(TTFont(n, os.path.join(LIB, f + ".ttf")))
pdfmetrics.registerFontFamily("Sans", normal="Sans", bold="Sans-B", italic="Sans-I", boldItalic="Sans-BI")

PW, PH = 48 * inch, 24 * inch
NAVY, BLUE, GREY = colors.HexColor("#004191"), colors.HexColor("#1487C8"), colors.HexColor("#7C7C7C")
INK = colors.HexColor("#1A1A1A")
X = lambda x: x * inch
Y = lambda y: PH - y * inch            # template coordinates are from the top

body = ParagraphStyle("b", fontName="Sans", fontSize=31, leading=38, textColor=INK, spaceAfter=10)
bul = ParagraphStyle("bul", parent=body, leftIndent=40, bulletIndent=4, spaceAfter=10, bulletFontName="Sans-B", bulletFontSize=31)
sub = ParagraphStyle("s", fontName="Sans-B", fontSize=38, leading=44, textColor=NAVY, spaceBefore=10, spaceAfter=8)
small = ParagraphStyle("sm", fontName="Sans", fontSize=26, leading=31, textColor=INK, spaceAfter=8)
cap = ParagraphStyle("c", fontName="Sans-I", fontSize=24, leading=29, textColor=colors.HexColor("#444444"), spaceBefore=6, spaceAfter=12)
big = ParagraphStyle("big", fontName="Sans-B", fontSize=50, leading=54, textColor=NAVY, spaceAfter=0)
bigl = ParagraphStyle("bigl", fontName="Sans", fontSize=26, leading=30, textColor=INK, spaceAfter=16)


def img(path, w=None, h=None):
    W, H = PImage.open(path).size
    if w is not None:
        return Image(path, w, w * H / W)
    return Image(path, h * W / H, h)


def B(t):
    return Paragraph(t, bul, bulletText="•")


def frame(cv, x, y, w, h, flow, name):
    f = Frame(X(x), Y(y + h), X(w), X(h), leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0, showBoundary=0)
    todo = list(flow)
    f.addFromList(todo, cv)                       # draws what fits and removes it from todo
    if todo:
        hs = [round(fl.wrap(X(w), X(h))[1] / inch, 2) for fl in flow]
        raise SystemExit(f"overflow in {name}: {len(todo)} flowable(s) did not fit; heights (in) {hs}, frame {h}")
    print(f"{name:12s} free space {(f._y - f._y1p) / inch:5.2f} in")


def header_box(cv, x, y, text):
    cv.setFillColor(NAVY); cv.setStrokeColor(colors.black); cv.setLineWidth(0.75)
    cv.rect(X(x), Y(y + 1.09), X(14.61), X(1.09), fill=1, stroke=1)
    cv.setFillColor(colors.white); cv.setFont("Sans-B", 54)
    cv.drawCentredString(X(x + 14.61 / 2), Y(y + 1.09 / 2) - 19, text)


def fit_font(text, font, size, width_in, min_size):
    while pdfmetrics.stringWidth(text, font, size) > X(width_in) and size > min_size:
        size -= 1
    return size


def build():
    tid = TEAM["team_id"]
    out = os.path.join(HERE, f"Team_{tid}_poster.pdf")
    cv = canvas.Canvas(out, pagesize=(PW, PH))
    cv.setTitle("Living Light: a stained-glass chapel lit by the real sun and moon over KAIST")
    cv.setAuthor(", ".join(m["name"] for m in TEAM["members"]))

    # ------------------------------------------------------------ header (template geometry)
    cv.setFont("Sans-B", 54)
    for i, (t, col) in enumerate((("KAIST", NAVY), ("AIC313 Project", NAVY), ("Fall 2026", BLUE))):
        cv.setFillColor(col); cv.drawCentredString(X(1.06 + 4.94 / 2), Y(0.59 + 0.62 + i * 0.75 * 1.0), t)
    title = "Living Light: A Stained-Glass Chapel Lit by the Real Sun and Moon"
    ts = fit_font(title, "Sans-B", 80, 28.6, 60)
    cv.setFillColor(colors.black); cv.setFont("Sans-B", ts); cv.drawCentredString(PW / 2, Y(1.62), title)
    authors = ",  ".join(f"{m['id']} {m['name']}" for m in TEAM["members"])
    asz = fit_font(authors, "Sans-B", 54, 29.6, 36)
    cv.setFillColor(BLUE); cv.setFont("Sans-B", asz); cv.drawCentredString(PW / 2, Y(2.78), authors)
    cv.setFillColor(NAVY); cv.setFont("Sans-B", 60); cv.drawCentredString(X(39.08 + 4.61 / 2), Y(1.30 + 0.70), f"Team ID: {tid}")

    cv.setStrokeColor(GREY); cv.setLineWidth(6)
    cv.line(0, Y(3.68), PW, Y(3.68)); cv.line(X(16), Y(3.68), X(16), 0); cv.line(X(32), Y(3.68), X(32), 0)
    for x, y, t in ((0.69, 4.31, "Problem Definition"), (16.69, 4.31, "Method"), (32.69, 4.31, "Results"), (0.69, 13.21, "Key Ideas")):
        header_box(cv, x, y, t)

    # ------------------------------------------------------------ column 1: problem
    frame(cv, 0.75, 5.60, 14.5, 7.50, [
        Paragraph("Stained glass exists to be lit: a warm, sharp pattern at noon, long rays at dusk, a faint cool "
                  "image under the moon.", body),
        B("Diffusion models paint convincing glass but do not know <b>where its light lands</b>. Re-generating each "
          "hour lets the room drift and erodes the coloured projection (right)."),
        B("<b>Goal:</b> a window painted by SDXL from text and detailed with <b>our own ControlNet</b>, whose light is "
          "<b>computed</b> from the real sun and moon over KAIST on a real date, explorable live in a browser."),
        Table([[img(os.path.join(FIG, "fig_refine.png"), w=X(4.8)),
                Paragraph("Baseline test: SDXL img2img refinement of a physical frame keeps only <b>87% → 25%</b> of "
                          "the projected pattern as strength grows (0.22 → 0.60). So we generate the <b>design</b>, "
                          "not the light.", small)]],
              colWidths=[X(5.3), X(9.2)], style=TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                                            ("LEFTPADDING", (0, 0), (-1, -1), 0)])),
    ], "problem")

    # ------------------------------------------------------------ column 1: key ideas
    frame(cv, 0.75, 14.55, 14.5, 5.10, [
        B("<b>Generate what is seen, compute what moves:</b> SDXL paints; ray tracing places every coloured beam."),
        B("<b>Our ControlNet holds the lines.</b> Trained by us on 104k CC BY photos, it keeps the lead while SDXL adds "
          "×4 detail."),
        B("<b>No photo, no fine-tuning.</b> The window starts from text; the ControlNet sees only the window's own edges."),
        B("<b>A real date is a design choice:</b> 1 Feb 2026, low sun by day, full moon in the glass."),
    ], "key ideas")

    # ------------------------------------------------------------ column 1: references + acknowledgements
    cv.setStrokeColor(GREY); cv.setLineWidth(6); cv.rect(X(0.69), Y(19.84 + 3.72), X(14.61), X(3.72), fill=0, stroke=1)
    short = {"sdxl": "Podell+ SDXL '23", "controlnet": "Zhang+ ControlNet, ICCV'23",
             "teamcn": "our SDXL line/sketch ControlNet (selim-hk)", "openimages": "Open Images, IJCV'20",
             "multidiff": "Bar-Tal+ MultiDiffusion '23", "sdedit": "Meng+ SDEdit '22", "ilvr": "Choi+ ILVR '21",
             "meeus": "Meeus; NOAA", "kasten": "Kasten & Young '89", "hart": "Hart, sphere tracing '96",
             "goral": "Goral+ radiosity '84", "hg": "Henyey & Greenstein '41", "larson": "Larson+ night vision '97",
             "livinglight": "Living Light repo", "claude": "Claude Code"}
    reftxt = "  ".join(f"[{IDX[k]}] {v}" for k, v in short.items())
    rs = ParagraphStyle("r", fontName="Sans", fontSize=19, leading=23, textColor=INK)
    frame(cv, 0.95, 20.02, 14.1, 3.40, [
        Paragraph("<b>References</b> <font size=19>(numbering and full list as in the write-up)</font>",
                  ParagraphStyle("rh", fontName="Sans-B", fontSize=30, leading=34, spaceAfter=4)),
        Paragraph(reftxt, rs),
        Paragraph("<b>Acknowledgements</b>", ParagraphStyle("ah", fontName="Sans-B", fontSize=30, leading=34, spaceBefore=8, spaceAfter=2)),
        Paragraph("; ".join(TEAM["acknowledgements"]) + ". The team decided the scene design; Claude Code [%d] implemented it "
                  "and proposed exact values, which the team accepted or rejected. Images only from SDXL [%d] + our "
                  "ControlNet [%d]." % (IDX["claude"], IDX["sdxl"], IDX["teamcn"]), rs),
    ], "references")

    # ------------------------------------------------------------ column 2: method
    cn = img(os.path.join(FIG, "fig_cn.jpg"), w=X(5.6))
    win = img(os.path.join(FIG, "fig_window.jpg"), w=X(12.3))
    frame(cv, 16.75, 5.70, 14.5, 17.85, [
        Paragraph("1 · Our line/sketch ControlNet", sub),
        Table([[cn, [Paragraph("Full SDXL ControlNet (<b>1.25 B</b> params) cloned from the SDXL UNet and <b>trained by "
                               "our team</b>; SDXL stays frozen", small),
                     Paragraph("<b>104k</b> images: 38k Open Images photos (CC BY 2.0) + human captions", small),
                     Paragraph("Conditions: Canny 40% · XDoG 30% · sketch-like 30%", small),
                     Paragraph("Locked probes: control score <b>+0.333</b> vs −0.002 for plain SDXL", small)]]],
              colWidths=[X(6.0), X(8.5)], style=TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                                            ("LEFTPADDING", (0, 0), (-1, -1), 0)])),
        Paragraph("2 · Window: from text to glass", sub),
        win,
        Paragraph("(a) SDXL from text, seed 3 of 4 · (b) its own Canny edges → our ControlNet holds the lead in ×2, ×4 "
                  "SDEdit + MultiDiffusion detail (2816×5632) · (c) detail · (d) cropped to the arch; dark paint → lead; "
                  "colour → transmittance", cap),
        Paragraph("3 · Chapel: code geometry, SDXL paintings", sub),
        Paragraph("Sphere-traced SDF chapel (11.2 × 6.4 m) with a carved frame, altar, candlesticks and sconces. Every "
                  "surface is painted by SDXL from text: a seamless 12288×1024 fresco, starry vault, floor, stone, "
                  "bronze, altar cloths.", small),
        Paragraph("4 · Light: real sky, physical transport", sub),
        Paragraph("E(x) = E<sub>sun|moon</sub> · T<sub>glass</sub>(x<sub>w</sub>) · max(0, n·l) · V(x)",
                  ParagraphStyle("eq", parent=small, fontName="Sans-B", alignment=TA_CENTER, leading=40, spaceAfter=8)),
        Paragraph("NOAA/Meeus sun, idealised full moon, Kasten–Young air mass • rays traced back through the glass and "
                  "the 0.6 m reveal • radiosity • coloured shafts in candle smoke (Henyey–Greenstein) • candles on a prayer "
                  "schedule • rod (night) vision. Same scene in PyTorch and WebGL2.", small),
    ], "method")

    # ------------------------------------------------------------ column 3: results
    qr = QrCodeWidget("https://github.com/kemelbaymariyam/living-light"); b = qr.getBounds()
    d = Drawing(X(2.5), X(2.5), transform=[X(2.5) / (b[2] - b[0]), 0, 0, X(2.5) / (b[3] - b[1]), 0, 0]); d.add(qr)
    frame(cv, 32.75, 5.70, 14.5, 17.85, [
        img(os.path.join(FIG, "fig_four.jpg"), w=X(12.2)),
        Paragraph("KAIST, 1 Feb 2026: morning rays, noon pool, evening prayer, the full moon at 00:30.", cap),
        Paragraph("Why our ControlNet is needed", sub),
        img(os.path.join(FIG, "fig_ablation.jpg"), w=X(12.6)),
        Paragraph("SDXL alone is too soft (A); tiled repainting adds detail but repaints the figure (B); with our ControlNet "
                  "the design stays (C): lead kept <b>78% → 85%</b>, new lines <b>30% → 24%</b>.", cap),
        Table([[d, [Paragraph("<b>Try it live.</b> Open <font name='Mono'>viewer2/index.html</font>: a time slider drives "
                              "the sun, the moon and every coloured beam in real time (WebGL2, no install).", small),
                    Paragraph("github.com/kemelbaymariyam/living-light", ParagraphStyle("u", parent=small, fontName="Sans-B", textColor=NAVY))]]],
              colWidths=[X(2.9), X(11.6)], style=TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                                            ("LEFTPADDING", (0, 0), (-1, -1), 0)])),
    ], "results")
    cv.showPage(); cv.save()
    return out


if __name__ == "__main__":
    print(build())
