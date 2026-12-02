"""Build the Vietnamese report from completed Bob-power-bound pilot results."""
import argparse
import html
import json
from pathlib import Path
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
LABELS = {"legacy": "Miền cũ", "qos_bound": "Cận QoS 0.20", "search_bound": "Cận tìm kiếm 0.21"}


def build(results, output):
    data = json.loads((results / "summary.json").read_text(encoding="utf-8-sig"))
    if not data.get("completed") or data.get("mode") != "full":
        raise ValueError("Use a completed full bounds pilot")
    # Nhung font Unicode de PDF giu dung dau tieng Viet tren cac may khac nhau.
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    for name, file in (("PSans", "DejaVuSans.ttf"), ("PBold", "DejaVuSans-Bold.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
    pdfmetrics.registerFontFamily("PSans", normal="PSans", bold="PBold", italic="PSans", boldItalic="PBold")
    styles = {
        "body": ParagraphStyle("body", fontName="PSans", fontSize=9.1, leading=13.6, spaceAfter=7),
        "small": ParagraphStyle("small", fontName="PSans", fontSize=7.9, leading=11.5, spaceAfter=5),
        "title": ParagraphStyle("title", fontName="PBold", fontSize=16.2, leading=22, textColor=BLUE, spaceAfter=12),
        "head": ParagraphStyle("head", fontName="PBold", fontSize=10.7, leading=15.5, textColor=BLUE, spaceBefore=9, spaceAfter=7, keepWithNext=True),
        "cell": ParagraphStyle("cell", fontName="PSans", fontSize=7.8, leading=11.1),
        "th": ParagraphStyle("th", fontName="PBold", fontSize=7.8, leading=11.1, textColor=colors.white),
        "code": ParagraphStyle("code", fontName="Courier", fontSize=8.2, leading=11.8, spaceAfter=9),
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

    para("PSO với cận công suất Bob", "title")
    para("Kết quả pilot development và hướng dẫn thực hiện trong dự án Active RIS - NOMA")
    para("Mục đích là đo tác động của cận trên m_b theo QoS khi thật sự chạy lại PSO. Cả ba phương án dùng Gamma có covariance và cùng bộ chấm. Miền cũ được so với cận theo QoS gốc 0.20 và cận theo mức tìm kiếm 0.21; yêu cầu kiểm định gốc vẫn là 0.20.")
    table(["Nội dung", "Kết quả"], [
        ["Dữ liệu", "4 bố trí mới 8100-8103; K=2..6; 20 case"],
        ["Seed / ngân sách", "101,202,303 / 150 và 1800"],
        ["Lượt PSO / số lần đánh giá", f"{data['new_pso_runs']} / {data['objective_evaluations']:,}"],
        ["Cặp so với miền cũ", data["paired_comparisons_vs_legacy"]],
        ["Đối chứng cận không chặt hơn", f"{data['nonbinding_control_pairs']} cặp; giống nhau: {data['nonbinding_controls_identical']}"],
        ["Cặp có cận chặt hơn", data["binding_pairs"]],
        ["Cặp đổi kết luận vật lý", f"{data['physical_pass_changed_pairs']}; đạt thêm {data['passes_gained']}, mất đạt {data['passes_lost']}"],
        ["File development kiểm tra không đổi", data["original_files_verified_unchanged"]],
        ["Train mới / dùng final test", f"{data['new_training_runs']} / {data['final_test_used']}"],
    ], [.5, .5])
    table(["Miền", "B", "Đạt / lượt", "Rate tính trượt", "Rate chỉ ca đạt"], [
        [LABELS[r["variant"]], r["budget"], f"{r['passed']}/{r['runs']}",
         f"{r['mean_gated_bob_rate']:.6f}", "N/A" if r["mean_rate_passed"] is None else f"{r['mean_rate_passed']:.6f}"]
        for r in sorted(data["by_domain_budget"], key=lambda r: (r["budget"], list(LABELS).index(r["variant"])))
    ], [.27, .09, .15, .245, .245])
    env = data["preflight"]
    para(f"Rate có đơn vị bit/s/Hz. Nguồn: {results.name}/summary.json. Môi trường: Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}. Khi đọc bản đi kèm ZIP, đây là lượt tham chiếu đã chạy; không phải xác nhận lượt chạy trên máy Windows của bạn.", "small")
    story.append(PageBreak())

    para("Công thức cận và ý nghĩa", "title")
    para("Với stream công khai j, A_j = m_b + tổng m_l ở các hạng SIC sau j + kappa². Mỗi decoder có SINR = m_j U/(A_j U+1), vì vậy rate không vượt c_j = log2(1+m_j/A_j). Lấy decoder yếu nhất rồi trung bình qua fading vẫn không vượt cùng c_j.")
    para("Đặt S_j = m_b + tổng từ l=j đến K của m_l. Khi đó m_j = S_j-S_(j+1), A_j = S_(j+1)+kappa². Do tổng tỷ phần bằng 1, S_1=1 và S_(K+1)=m_b. Ta có:")
    para("1 + m_j/A_j = (S_j+kappa²)/(S_(j+1)+kappa²).")
    para("Cộng log2 của các tỷ số, những hạng giữa triệt tiêu. Vì vậy tổng trần public là log2[(1+kappa²)/(m_b+kappa²)]. Muốn mỗi mean rate đạt QoS tương ứng thì tổng QoS không thể lớn hơn tổng trần. Biến đổi thu được:")
    story.append(Paragraph("m<sub>b</sub> ≤ (1+κ<super>2</super>) × 2<super>-Σ<sub>j</sub> R<sub>j</sub><super>QoS</super></super> - κ<super>2</super>.", styles["head"]))
    para("Trong mã, lấy giao với miền m_b cũ [0.05,0.49]. Đây là cận cần: nằm dưới cận vẫn có thể chia sai từng public share, thiếu kênh hữu hạn, trượt DEP hoặc trượt outage. Tại đúng trần lý tưởng cũng không tự bảo đảm rate yêu cầu ở chất lượng kênh hữu hạn.")
    table(["K", "Miền cũ", "Cận theo QoS 0.20", "Cận theo tìm kiếm 0.21"], [
        ["2-4", "0.490000000", "0.490000000", "0.490000000"],
        ["5", "0.490000000", "0.490000000", "0.477797846"],
        ["6", "0.490000000", "0.429628034", "0.411719399"],
    ], [.08, .24, .33, .35])
    para("Các số trong bảng là cận trên sau khi giao miền, dùng kappa=0.1. Với K=5, cận lý thuyết theo QoS gốc là 0.495, còn rộng hơn 0.49; vì vậy không thay miền hiện tại. K=6 mới làm cận theo QoS gốc chặt hơn. Cận theo 0.21 bắt đầu có tác dụng từ K=5.")
    para("0.21 = 0.20 + biên tìm kiếm 0.01 đã có trong evaluator của PSO. Dùng cận này chỉ bỏ các miền không thể thỏa yêu cầu tìm kiếm có biên dự phòng; không được nói rằng nó giữ mọi nghiệm chỉ thỏa QoS gốc 0.20. Hai bản có cận đều giữ nguyên quy tắc chấm cuối với QoS gốc.")
    story.append(PageBreak())

    para("Kết quả ở nơi cận có tác dụng", "title")
    for k in (5, 6):
        para(f"K={k}: 12 lượt mỗi miền/ngân sách", "head")
        table(["Miền", "B", "Đạt / lượt", "Rate tính trượt", "Rate chỉ ca đạt"], [
            [LABELS[r["variant"]], r["budget"], f"{r['passed']}/{r['runs']}",
             f"{r['mean_gated_bob_rate']:.6f}", "N/A" if r["mean_rate_passed"] is None else f"{r['mean_rate_passed']:.6f}"]
            for r in sorted((r for r in data["by_k_domain"] if r["n_public"] == k), key=lambda r: (r["budget"], list(LABELS).index(r["variant"])))
        ], [.27, .09, .15, .245, .245])
    para("Đạt/trượt nghĩa là qua kiểm định vật lý. Rate tính trượt lấy 0 cho nghiệm trượt rồi trung bình trên mọi lượt; rate chỉ ca đạt là trung bình có điều kiện trên các lượt qua kiểm định. Không gọi rate tính trượt là goodput của từng block hay rate vật lý trung bình của các nghiệm đạt.")
    para("K=2..4 là đối chứng vì cả ba miền có cùng cận 0.49. Ở K=5, miền theo QoS gốc cũng chưa đổi. Đọc riêng các trường hợp này giúp phát hiện lỗi triển khai: khi ánh xạ không đổi, PSO phải cho cùng quỹ đạo và đầu ra.")
    story.append(PageBreak())

    para("Đọc tốc độ và chất lượng đúng cách", "title")
    table(["Miền", "B", "Đánh giá khả thi", "Đánh giá vượt cận QoS", "PSO + observer (s)"], [
        [LABELS[r["variant"]], r["budget"], f"{100*r['mean_feasible_evaluation_fraction']:.2f}%",
         r["evaluations_above_qos_cap"], f"{r['mean_pso_seconds_with_observer']:.6f}"]
        for r in sorted(data["by_domain_budget"], key=lambda r: (r["budget"], list(LABELS).index(r["variant"])))
    ], [.27, .09, .22, .22, .2])
    para("Tỷ lệ đánh giá khả thi dùng evaluator tìm kiếm có biên dự phòng, khác tỷ lệ đạt ở audit. Thời gian bảng có passive observer ghi hash/quỹ đạo, không gồm tạo bank và audit. Ngân sách cố định giữ số lần đánh giá bằng nhau; pilot này không tự đo thời gian tối thiểu để đạt cùng chất lượng mục tiêu.")
    para("Tác động của giới hạn miền gồm cả thay đổi phân bố khởi tạo vật lý. Mã giữ cùng z và cùng chuỗi ngẫu nhiên, nhưng m_b = 0.05 + (cận_trên-0.05)z_b thay đổi khi cận khác. Không gọi đây là cùng khởi tạo vật lý. Đây là so sánh ba cách thiết kế miền PSO, không tách riêng tác động của một phép loại nghiệm trên cùng quỹ đạo cố định.")
    k6 = {r["variant"]: r for r in data["by_k_domain"] if r["n_public"] == 6 and r["budget"] == 150}
    para(f"Ở K=6, B=150: miền cũ đạt {k6['legacy']['passed']}/{k6['legacy']['runs']}, cận QoS gốc đạt {k6['qos_bound']['passed']}/{k6['qos_bound']['runs']}, cận tìm kiếm đạt {k6['search_bound']['passed']}/{k6['search_bound']['runs']}. Toàn pilot có {data['passes_gained']} cặp từ trượt sang đạt và {data['passes_lost']} cặp từ đạt sang trượt. Cận toán học hợp lệ không bảo đảm PSO với ngân sách hữu hạn sẽ tìm được nghiệm tốt hơn.")
    para("Chỉ có bốn bố trí phát triển độc lập, dùng chung qua các K và seed. Không coi hàng trăm lượt là hàng trăm mẫu hình học độc lập; chưa có căn cứ tuyên bố tăng tốc tổng quát, tối ưu toàn cục hay ưu thế GNN từ phép thử chỉ chạy PSO này.")
    para("Đề xuất sau pilot", "head")
    para("Giữ bộ kết quả gốc làm mốc. Dùng kết quả này để quyết định có đưa cận vào phương pháp chính hay chỉ ghi là cận cần hỗ trợ giải thích. Nếu đổi thiết kế chính, áp dụng công bằng cho baseline và mạng; rà soát lại nhãn, head và kế hoạch train/fine-tune. Chưa cần train lại toàn bộ chỉ để thực hiện pilot.")
    para("Giới hạn công suất Alice/RIS và gain RIS là thay đổi riêng, cần căn cứ giả định phần cứng và link budget. Không chọn các mức tùy ý chỉ để làm s bớt lệch. s vẫn ở [0.05,0.95] trong phép thử hiện tại.")
    story.append(PageBreak())

    para("Hướng dẫn từng bước trên Windows", "title")
    guide = (HERE / "huong_dan.txt").read_text(encoding="utf-8-sig")
    # Hai muc dau da duoc giai thich trong bao cao; phan sau giu nguyen lenh.
    lines = guide[guide.index("3. KIỂM TRA DỰ ÁN"):].splitlines()
    paragraph, code, in_code = [], [], False

    def flush():
        if paragraph:
            # Giu moi duong dan tren mot dong de tranh nham vi tri folder.
            if any(re.match(r"^[A-Z]:\\", x) for x in paragraph):
                story.append(Paragraph("<br/>".join(html.escape(x) for x in paragraph), styles["small"]))
            else:
                para(" ".join(paragraph))
            paragraph.clear()

    for line in lines:
        if line == "[CODE]":
            flush()
            in_code, code = True, []
        elif line == "[/CODE]":
            story.append(KeepTogether([Preformatted("\n".join(code), styles["code"])]))
            in_code = False
        elif in_code:
            code.append(line)
        elif re.match(r"^\d+\. ", line):
            flush()
            if line.startswith(("5. ", "7. ", "9. ", "10. ")):
                story.append(PageBreak())
            para(line, "head")
        elif not line.strip():
            flush()
        else:
            paragraph.append(line.strip())
    flush()

    def footer(canvas, doc):
        canvas.setFillColor(colors.HexColor("#53636D"))
        canvas.setFont("PSans", 7)
        canvas.drawString(18 * mm, 10 * mm, "Active RIS - NOMA | Bob power bounds pilot")
        canvas.drawRightString(192 * mm, 10 * mm, str(doc.page))

    output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(output), pagesize=(210 * mm, 297 * mm),
        leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
        title="PSO with Bob power bounds", author="")
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "reference")
    parser.add_argument("--output", type=Path, default=HERE / "output/pdf/bounds_report.pdf")
    args = parser.parse_args()
    build(args.results, args.output)
