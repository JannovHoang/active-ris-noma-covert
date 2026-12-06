"""Build a Vietnamese report and figures from a completed frozen-hybrid pilot."""
import argparse
import html
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Preformatted, PageBreak, KeepTogether, Image

HERE = Path(__file__).resolve().parent
WIDTH = 174 * mm
BLUE = colors.HexColor("#205977")
METHODS = ["full_pso", "random_short_pso", "mlp_direct", "gnn_direct", "mlp_short_pso", "gnn_short_pso"]
LABELS = {"full_pso": "Full PSO", "random_short_pso": "Random short PSO", "mlp_direct": "Direct MLP",
          "gnn_direct": "Direct GNN", "mlp_short_pso": "MLP + PSO", "gnn_short_pso": "GNN + PSO"}


def figures(data, directory):
    directory.mkdir(parents=True, exist_ok=True)
    # Do thi chi dung so lieu that da cham, khong noi suy case chua duoc chay.
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.65))
    for method in METHODS:
        rows = sorted((r for r in data["by_k_method"] if r["variant"] == "qos_bound" and r["method"] == method), key=lambda r: r["n_public"])
        axes[0].plot([r["n_public"] for r in rows], [r["mean_gated_bob_rate"] for r in rows], marker="o", ms=4, label=LABELS[method])
        axes[1].plot([r["n_public"] for r in rows], [100*r["pass_rate"] for r in rows], marker="o", ms=4)
    for ax in axes:
        ax.set_xlabel("Public users K")
        ax.set_xticks([2, 3, 4, 5, 6])
        ax.set_xlim(1.8, 6.2)
        ax.axvspan(5.5, 6.2, color="#EEF1F4", zorder=-5)
        ax.grid(alpha=.25)
    axes[0].set_ylabel("Gated Bob rate (bit/s/Hz)")
    axes[1].set_ylabel("Physical pass rate (%)")
    axes[1].set_ylim(-2, 102)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, frameon=False)
    fig.subplots_adjust(left=.08, right=.99, top=.95, bottom=.26, wspace=.28)
    fig.savefig(directory / "performance.png", dpi=180)
    fig.savefig(directory / "performance.pdf")
    plt.close(fig)
    return directory / "performance.png"


def build(results, output):
    data = json.loads((results / "summary.json").read_text(encoding="utf-8-sig"))
    if not data.get("completed") or data.get("mode") != "full":
        raise ValueError("Build this report from a completed full frozen-hybrid pilot")
    # Nhung font Unicode; nguoi doc khong can cai font de xem tieng Viet.
    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    for name, file in (("PSans", "DejaVuSans.ttf"), ("PBold", "DejaVuSans-Bold.ttf")):
        pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
    pdfmetrics.registerFontFamily("PSans", normal="PSans", bold="PBold", italic="PSans", boldItalic="PBold")
    styles = {
        "body": ParagraphStyle("body", fontName="PSans", fontSize=9.1, leading=13.6, spaceAfter=7),
        "small": ParagraphStyle("small", fontName="PSans", fontSize=7.9, leading=11.5, spaceAfter=5),
        "title": ParagraphStyle("title", fontName="PBold", fontSize=16.2, leading=22, textColor=BLUE, spaceAfter=12),
        "head": ParagraphStyle("head", fontName="PBold", fontSize=10.7, leading=15.5, textColor=BLUE, spaceBefore=9, spaceAfter=7, keepWithNext=True),
        "cell": ParagraphStyle("cell", fontName="PSans", fontSize=7.7, leading=11),
        "th": ParagraphStyle("th", fontName="PBold", fontSize=7.7, leading=11, textColor=colors.white),
        "code": ParagraphStyle("code", fontName="Courier", fontSize=8.1, leading=11.6, spaceAfter=9),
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
            ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.extend([block, Spacer(1, 3 * mm)])

    def comparison(rows):
        index = {(r["variant"], r["method"]): r for r in rows}
        return [[LABELS[method], index[("legacy", method)]["budget"],
            f"{index[('legacy', method)]['passed']}/{index[('legacy', method)]['runs']}",
            f"{index[('qos_bound', method)]['passed']}/{index[('qos_bound', method)]['runs']}",
            f"{index[('legacy', method)]['mean_gated_bob_rate']:.6f}",
            f"{index[('qos_bound', method)]['mean_gated_bob_rate']:.6f}"] for method in METHODS]

    para("GNN/MLP khởi tạo PSO có cận công suất", "title")
    para("Kết quả development với checkpoint giữ nguyên và hướng dẫn chạy trên Windows")
    para("Phép thử đánh giá cận trên m_b từ QoS công khai trong sáu phương pháp. Mạng vẫn dùng checkpoint, head và normalizer đã chọn; chỉ xử lý đầu ra bằng quy tắc cắt cận được ghi rõ và thay miền tìm kiếm PSO. Không có lượt huấn luyện mới.")
    table(["Nội dung", "Giá trị"], [
        ["Phạm vi", f"{data['preflight']['layouts']} bố trí mới; K=2..6; {data['preflight']['cases']} case"],
        ["Miền / phương pháp / replicate", "2 / 6 / 3; training seeds 7,17,27 ghép PSO seeds 101,202,303"],
        ["Lượt PSO / dòng direct / tổng dòng chấm", f"{data['new_pso_runs']} / {data['direct_prediction_rows']} / {data['physical_rows']}"],
        ["Objective calls / cặp so miền", f"{data['objective_evaluations']:,} / {data['domain_comparisons']}"],
        ["Đối chứng miền không đổi", f"{data['nonbinding_controls']} cặp; giống hệt: {data['nonbinding_controls_identical']}"],
        ["Cặp đổi pass", f"{data['physical_pass_changed_pairs']}; đạt thêm {data['passes_gained']}, mất đạt {data['passes_lost']}"],
        ["File development kiểm tra không đổi", data["original_files_verified_unchanged"]],
        ["Train mới / dùng final test", f"{data['new_training_runs']} / {data['final_test_used']}"],
    ], [.47, .53])
    table(["Phương pháp", "B", "Đạt cũ", "Đạt cận", "Rate cũ", "Rate cận"], comparison(data["by_method"]), [.26, .07, .13, .13, .205, .205])
    para("Rate trong bảng là rate tính trượt: lấy0 cho nghiệm không qua kiểm định rồi trung bình mọi lượt, đơn vị bit/s/Hz. Cột mean_rate_passed trong CSV báo riêng rate chỉ trên nghiệm đạt. Đạt là kiểm định vật lý, không phải giống nhãn.", "small")
    env = data["preflight"]
    para(f"Nguồn: {results.name}/summary.json; Python {env['python']}, NumPy {env['numpy']}, SciPy {env['scipy']}, Torch {env['torch']}. Bản đi kèm ZIP là kết quả môi trường tham chiếu, không phải xác nhận kết quả trên máy Windows của bạn.", "small")
    story.append(PageBreak())

    para("K=6 và đóng góp của khởi tạo mạng", "title")
    para("Với QoS gốc0.20 và kappa=0.1, cận tổng public chỉ thu hẹp miền cũ từ K=6: m_b tối đa khoảng0.429628. Ở K=2..5, cận sau giao miền vẫn0.49. Vì vậy cần đọc riêng K=6 thay vì chỉ nhìn bảng gộp.")
    table(["Phương pháp", "B", "Đạt cũ", "Đạt cận", "Rate cũ", "Rate cận"],
        comparison([r for r in data["by_k_method"] if r["n_public"] == 6]), [.26, .07, .13, .13, .205, .205])
    k6 = {(r["variant"], r["method"]): r for r in data["by_k_method"] if r["n_public"] == 6}
    para(f"Ở K=6, GNN+PSO đạt {k6[('legacy','gnn_short_pso')]['passed']}/{k6[('legacy','gnn_short_pso')]['runs']} ở miền cũ và {k6[('qos_bound','gnn_short_pso')]['passed']}/{k6[('qos_bound','gnn_short_pso')]['runs']} ở miền có cận; MLP+PSO lần lượt {k6[('legacy','mlp_short_pso')]['passed']}/{k6[('legacy','mlp_short_pso')]['runs']} và {k6[('qos_bound','mlp_short_pso')]['passed']}/{k6[('qos_bound','mlp_short_pso')]['runs']}. Cận cần đúng không bảo đảm PSO ngân sách hữu hạn tìm được nghiệm tốt hơn. Chưa nên thay đồng loạt phương pháp hoặc train lại chỉ từ phép thử này.")
    para("Chênh lệch giữa các phương pháp trong miền có cận", "head")
    contrasts = [r for r in data["method_contrasts"] if r["variant"] == "qos_bound" and r["regime"] == "unseen_k"]
    table(["Phép so A - B", "Chênh rate tính trượt", "Khoảng bootstrap95%"], [
        [LABELS[r["method_a"]] + " - " + LABELS[r["method_b"]], f"{r['mean_gated_rate_difference']:.6f}",
         "N/A" if r["gated_difference_ci_lower"] is None else f"[{r['gated_difference_ci_lower']:.6f}, {r['gated_difference_ci_upper']:.6f}]"]
        for r in contrasts], [.43, .24, .33])
    para("Bootstrap lấy mẫu có hoàn lại theo cụm bố trí, giữ các K/seed trong cùng cụm. Khoảng chứa0 chưa cho thấy rõ dấu chênh lệch theo ước lượng này; không chứng minh tương đương. Đây là khoảng thăm dò trên development, không là kết luận đã điều chỉnh đồng thời cho mọi phép so sánh.")
    para("Số dòng nhiều hơn số bố trí: các replicate và các K dùng chung hình học. GNN cần được đối chiếu cả với pooled MLP cùng quy mô, không chỉ với random short PSO. Full PSO là mốc nghiệm tìm được với ngân sách lớn, chưa là chứng minh tối ưu toàn cục.")
    story.append(PageBreak())

    para("Cận, mạng giữ nguyên và kiểm định", "title")
    para("Trần tổng rate public cho điều kiện cần m_b ≤ (1+kappa²)×2^(-tổng QoS công khai)-kappa². Mã lấy giao cận này với [0.05,0.49]. Cận chỉ loại miền không thể đạt QoS; không cung cấp ngay cách chia từng public share hoặc chọn s để thỏa mọi điều kiện.")
    para("Các checkpoint vẫn dùng head m_b trong [0.05,0.49], s trong [0.05,0.95], softmax cho public shares. Graph giữ các feature bounds cũ và normalizer chỉ fit trên train trước đây. Hai miền nhận đúng cùng graph và dự đoán, tránh lẫn tác động đổi đầu vào với tác động cận.")
    table(["Khối", "Cấu hình được giữ"], [
        ["GNN", "3 checkpoint seeds7,17,27; 24.387 tham số mỗi mạng; hai lớp message passing"],
        ["Pooled MLP", "3 checkpoint seeds7,17,27; 24.291 tham số mỗi mạng; hai residual blocks"],
        ["Hiệu chỉnh đã chọn", "delta=0.005, giảm m_b và tăng public shares cùng tỷ lệ; s giữ nguyên"],
        ["Tìm kiếm", "Gamma đầy đủ covariance, QoS0.21 và DEP mục tiêu +0.03; cùng quy tắc khả thi trước"],
        ["Kiểm định", "Gamma đầy đủ + empirical DEP/DKW; QoS gốc0.20 và outage/cận thống kê gốc"],
    ], [.28, .72])
    para("Với miền có cận, đặt M là cận trên; sau hiệu chỉnh delta, dùng m_b mới=min(m_b,M). Public shares được nhân (1-m_b mới)/(1-m_b cũ); s giữ nguyên. Nếu đã trong cận, đầu ra giữ nguyên. Các vector trước/sau được lưu để kiểm tra.")
    para("Đây là quy tắc xử lý đầu ra công khai cho cả GNN và MLP, chưa phải head đã được train theo cận mới. Đặt đúng cận cần vẫn có thể trượt mean QoS tại kênh hữu hạn. Direct bị chấm theo kết quả thật; hybrid chỉ được tinh chỉnh bằng search bank, không được sửa sau khi xem audit.")
    para("Trong hybrid, dự đoán thay particle0; 29 particle ngẫu nhiên còn lại có cùng tọa độ chuẩn hóa và RNG. Khi miền thay đổi, ánh xạ sang công suất vật lý thay đổi; tọa độ nghịch đảo của particle dự đoán cũng có thể đổi. Những cận không chặt hơn phải giữ nguyên quỹ đạo và allocation; mã kiểm tra trực tiếp.")
    para("Mọi nhóm search được khóa bằng hash trước khi sinh bank audit mới. Không chọn checkpoint,delta,seed hay fallback dựa vào audit. Pool288 và alpha/bank gốc được giữ bảo thủ, dù mỗi bank full chỉ có36 ứng viên và toàn pilot có60 bank.")
    story.append(PageBreak())

    para("Đồ thị và thời gian phân bổ", "title")
    picture = figures(data, output.parent / "figures")
    story.append(Image(str(picture), width=WIDTH, height=WIDTH * 3.65 / 9.2))
    para("Hình1. Kết quả sáu phương pháp trong miền có cận QoS.", "small")
    para("Vùng tô nhạt đánh dấu K=6 chưa có trong train checkpoint. Đường nối chỉ giúp đọc các giá trị K rời rạc, không là nội suy hiệu năng cho mọi số người dùng. Các ảnh PNG và PDF vector được xuất cùng báo cáo.")
    index = {(r["variant"], r["method"]): r for r in data["by_method"]}
    table(["Phương pháp", "Cũ, chưa bank (ms)", "Cận, chưa bank (ms)", "Cận, có bank (ms)"], [
        [LABELS[m], f"{1000*index[('legacy', m)]['mean_allocation_seconds_excluding_input_bank']:.3f}",
         f"{1000*index[('qos_bound', m)]['mean_allocation_seconds_excluding_input_bank']:.3f}",
         f"{1000*index[('qos_bound', m)]['mean_allocation_seconds_with_input_bank']:.3f}"] for m in METHODS], [.30, .23, .23, .24])
    para("Thời gian gồm CPU warm inference và PSO có passive observer; loại cold load,warm-up và audit. Cột có bank cộng chi phí tạo một input bank cho tình huống, không chia cho sáu phương pháp. Đây không phải đo độ trễ triển khai gồm CSI và điều khiển phần cứng, cũng không thay trực tiếp bảng timing của paper cũ.")
    para("Cần xem đồng thời pass rate và rate. Gated rate có thể tăng chủ yếu do giảm số nghiệm trượt. Nếu GNN và MLP gần nhau, giữ kết luận đúng mức; nếu cận làm mất pass ở một vài seed, giữ nguyên các dòng đó. Ngân sách cố định không tự chứng minh hội tụ nhanh hơn.")
    story.append(PageBreak())

    para("Hướng dẫn thực hiện trên Windows", "title")
    guide = (HERE / "huong_dan.txt").read_text(encoding="utf-8-sig")
    lines = guide[guide.index("4. KIỂM TRA GIT"):].splitlines()
    paragraph, code, in_code = [], [], False

    def flush():
        if paragraph:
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
            if line.startswith(("6. ", "8. ", "9. ")):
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
        canvas.drawString(18 * mm, 10 * mm, "Active RIS - NOMA | Frozen GNN/MLP and PSO bounds")
        canvas.drawRightString(192 * mm, 10 * mm, str(doc.page))

    output.parent.mkdir(parents=True, exist_ok=True)
    document = SimpleDocTemplate(str(output), pagesize=(210 * mm, 297 * mm),
        leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=18 * mm,
        title="Frozen GNN MLP guided PSO with Bob power bounds", author="")
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    print(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "reference")
    parser.add_argument("--output", type=Path, default=HERE / "output/pdf/hybrid_report.pdf")
    args = parser.parse_args()
    build(args.results, args.output)
