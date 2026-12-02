"""Build the Vietnamese PSO covariance report and PowerShell walkthrough."""
import argparse
from pathlib import Path
import html
import json
import re

import matplotlib
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Preformatted, PageBreak, KeepTogether

HERE = Path(__file__).resolve().parent
WIDTH = 174 * mm
BLUE = colors.HexColor("#205977")


def build(results, output):
    # Doc ket qua duoc chi dinh; mac dinh la ban tham chieu di kem goi ZIP.
    data = json.loads((results / "summary.json").read_text(encoding="utf-8-sig"))
    if not data.get("completed") or data.get("mode") != "full":
        raise ValueError("Build the main report from a completed full pilot")
    # Nhung font Unicode de tieng Viet hien dung tren may Windows/Overleaf.
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    for name, file in (("PSans", "DejaVuSans.ttf"), ("PBold", "DejaVuSans-Bold.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
    pdfmetrics.registerFontFamily("PSans", normal="PSans", bold="PBold", italic="PSans", boldItalic="PBold")
    styles = {
        "body": ParagraphStyle("body", fontName="PSans", fontSize=9.3, leading=14.1, spaceAfter=7),
        "small": ParagraphStyle("small", fontName="PSans", fontSize=8, leading=11.6, spaceAfter=5),
        "title": ParagraphStyle("title", fontName="PBold", fontSize=17, leading=23, textColor=BLUE, spaceAfter=13),
        "head": ParagraphStyle("head", fontName="PBold", fontSize=11, leading=16, textColor=BLUE, spaceBefore=10, spaceAfter=8, keepWithNext=True),
        "cell": ParagraphStyle("cell", fontName="PSans", fontSize=8.1, leading=11.5),
        "th": ParagraphStyle("th", fontName="PBold", fontSize=8.1, leading=11.5, textColor=colors.white),
        "code": ParagraphStyle("code", fontName="Courier", fontSize=7.1, leading=10.5, spaceAfter=9),
    }
    story = []

    def para(text, style="body"):
        story.append(Paragraph(html.escape(text), styles[style]))

    def table(headers, rows, widths):
        cells = [[Paragraph(html.escape(str(x)), styles["th"]) for x in headers]]
        cells += [[Paragraph(html.escape(str(x)), styles["cell"]) for x in row] for row in rows]
        block = Table(cells, colWidths=[WIDTH * w for w in widths], repeatRows=1)
        block.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), BLUE),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#EDF3F7"), colors.white]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.extend([block, Spacer(1, 3 * mm)])

    para("PSO: đối chiếu covariance khi tìm nghiệm", "title")
    para("Báo cáo kết quả tham chiếu và hướng dẫn chạy trên dự án Active RIS - NOMA")
    para("Lần thử này thực sự chạy lại PSO. Hai phiên bản dùng cùng dữ liệu tìm kiếm, khởi tạo, chuỗi số ngẫu nhiên và ngân sách; chỉ biểu thức phương sai Gamma trong hàm đánh giá khác nhau. Toàn bộ nghiệm được khóa trước khi chấm bằng bank audit mới.")
    table(["Nội dung", "Kết quả"], [
        ["Phạm vi", "16 tình huống; 4 bố trí development; K=2..5"],
        ["Lượt PSO / cặp so sánh", f"{data['new_pso_runs']} / {data['paired_comparisons']}"],
        ["Số lần đánh giá objective", f"{data['objective_evaluations']:,}"],
        ["Bank tìm kiếm / audit", "10.000 / 100.000 mẫu; audit dùng stream mới"],
        ["Khởi tạo giống nhau", str(data["same_initial_swarm_all_pairs"])],
        ["Cặp đổi quỹ đạo / đổi đầu ra >1e-10", f"{data['trajectory_changed_pairs']} / {data['allocation_changed_pairs_above_1e_10']}"],
        ["Thay đổi một hệ số phân bổ lớn nhất", f"{data['max_allocation_change']:.9g}"],
        ["Cặp đổi kết luận vật lý", data["physical_pass_changed_pairs"]],
        ["Thay đổi rate Bob lớn nhất", f"{data['max_abs_bob_rate_change']:.9g} bit/s/Hz"],
        ["Tái lập phân bổ PSO baseline: sai lệch lớn nhất", f"{data['max_archived_baseline_replay_allocation_error']:.9g}"],
        ["File đầu vào được kiểm tra không đổi", data["original_files_verified_unchanged"]],
        ["Thời gian lần gọi", f"{data['seconds']:.2f} giây; phụ thuộc máy và cache"],
    ], [.53, .47])
    env = data["preflight"]
    para(f"Môi trường tạo kết quả này: Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}. Kết quả trên máy bạn cần được đối chiếu riêng; không coi đây là lượt đã chạy trên Windows của bạn.", "small")
    story.append(PageBreak())
    para("Đọc kết quả đúng phạm vi", "title")
    table(["Phương sai", "B", "Đạt / lượt", "Rate tính trượt", "Rate chỉ ca đạt"], [
        ["Không covariance" if r["variant"] == "baseline" else "Có covariance", r["budget"],
         f"{r['passed']}/{r['runs']}", f"{r['mean_gated_bob_rate']:.9f}",
         "N/A" if r["mean_rate_passed"] is None else f"{r['mean_rate_passed']:.9f}"]
        for r in data["by_variant_budget"]
    ], [.26, .09, .15, .25, .25])
    para("Các rate có đơn vị bit/s/Hz. Rate tính trượt là trung bình trên mọi lượt, gán 0 cho nghiệm không qua kiểm định; cột cuối chỉ trung bình trên các lượt đạt. Đây là bảng pilot trên development, không thay bảng sáu phương pháp của final test40.")
    para(f"Có {data['trajectory_changed_pairs']}/{data['paired_comparisons']} cặp đi qua quỹ đạo khác nhau; {data['allocation_changed_pairs_above_1e_10']} cặp có phân bổ cuối khác trên ngưỡng 1e-10. Do đó không được kết luận covariance hoàn toàn không ảnh hưởng quá trình tìm kiếm.")
    para(f"Tuy nhiên, số cặp đổi kết luận vật lý bằng {data['physical_pass_changed_pairs']}; thay đổi rate Bob lớn nhất chỉ {data['max_abs_bob_rate_change']:.9g} bit/s/Hz trong phạm vi đã chạy. Phân bổ có thể khác nhiều hơn rate vì nhiều cách chia public power hoặc s cho giá trị mục tiêu rất gần nhau.")
    para("Số cặp đổi đầu ra có thể lớn hơn số cặp đổi quỹ đạo: gbest có thể thay đổi ở lần đánh giá cuối cùng, khi không còn bước cập nhật vị trí particle tiếp theo. Các hash vị trí pbest/gbest được ghi riêng để kiểm tra hiện tượng này.")
    para("Bộ chấm chung áp dụng Gamma đầy đủ covariance, empirical DEP kèm DKW, các kiểm tra QoS/outage và cận thống kê cũ cho cả hai phiên bản. Cột passed_original_checker lưu thêm kết luận theo Gamma cũ. Như vậy hai thuật toán không được hưởng hai tiêu chuẩn kiểm định khác nhau.")
    para("Kết luận hiện tại: covariance có thể đổi quỹ đạo hoặc nhãn PSO, nhưng pilot chưa cho thấy tác động đáng kể tới rate hoặc đạt/trượt. Chưa có căn cứ yêu cầu tạo lại toàn bộ nhãn và train lại benchmark cũ chỉ từ kết quả này. Đây không phải chứng minh tương đương trên mọi bố trí, seed hay chế độ nhiễu.")
    story.append(PageBreak())
    para("Hướng dẫn PowerShell từng bước", "title")
    guide = (HERE / "huong_dan_pso.txt").read_text(encoding="utf-8-sig")
    lines = guide.splitlines()[2:]
    paragraph, code, in_code = [], [], False

    def flush_paragraph():
        if paragraph:
            if paragraph[0].startswith("Dự án hiện tại:"):
                # Tach moi nhan/duong dan thanh dong rieng de tranh chep nham thu muc.
                story.append(Paragraph("<br/>".join(html.escape(x) for x in paragraph), styles["small"]))
            else:
                para(" ".join(paragraph))
            paragraph.clear()

    for line in lines:
        if line == "[CODE]":
            flush_paragraph()
            in_code = True
            code = []
        elif line == "[/CODE]":
            # Giu nguyen lenh va ky tu backtick de nguoi doc copy duoc.
            story.append(KeepTogether([Preformatted("\n".join(code), styles["code"])]))
            in_code = False
        elif in_code:
            code.append(line)
        elif re.match(r"^\d+\. ", line):
            flush_paragraph()
            if line.startswith(("3. ", "6. ", "8. ", "9. ")):
                story.append(PageBreak())
            para(line, "head")
        elif not line.strip():
            flush_paragraph()
        else:
            paragraph.append(line.strip())
    flush_paragraph()

    def footer(canvas, doc):
        canvas.setFillColor(colors.HexColor("#53636D"))
        canvas.setFont("PSans", 7)
        canvas.drawString(18 * mm, 10 * mm, "Active RIS - NOMA | PSO covariance pilot")
        canvas.drawRightString(192 * mm, 10 * mm, str(doc.page))

    # Tao thu muc dau ra chi cho bao cao, khong ghi vao du lieu thi nghiem goc.
    output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(output), pagesize=(210 * mm, 297 * mm),
        leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
        title="PSO covariance comparison", author="")
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "pso_reference")
    parser.add_argument("--output", type=Path, default=HERE / "output/pdf/pso_report.pdf")
    args = parser.parse_args()
    build(args.results, args.output)
