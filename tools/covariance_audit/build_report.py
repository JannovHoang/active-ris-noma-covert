"""Create the Vietnamese covariance audit report and Windows walkthrough."""
from pathlib import Path
from collections import defaultdict
import csv,json,html,hashlib,re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.mathtext import math_to_image
from matplotlib.font_manager import FontProperties
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,PageBreak,Table,TableStyle,Image,Preformatted

# Lay duong dan tu chinh file nay de co the chay sau khi chuyen ca thu muc.
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'output/pdf';OUT.mkdir(parents=True,exist_ok=True)
ASSETS=ROOT/'assets';ASSETS.mkdir(exist_ok=True)
# Bao cao doc ket qua da tinh; file nay khong chay PSO hay train mo hinh.
DATA=json.loads((ROOT/'results/summary.json').read_text())
# Nhung font DejaVu de PDF hien dung tieng Viet tren may khac.
FONT=Path(matplotlib.get_data_path())/'fonts/ttf'
for name,file in [('Body','DejaVuSerif.ttf'),('Bold','DejaVuSerif-Bold.ttf'),('Sans','DejaVuSans.ttf'),('SansBold','DejaVuSans-Bold.ttf')]:pdfmetrics.registerFont(TTFont(name,str(FONT/file)))
pdfmetrics.registerFontFamily('Body',normal='Body',bold='Bold',italic='Body',boldItalic='Bold')
BLUE=colors.HexColor('#245A7A');GREEN=colors.HexColor('#176A5A');WIDTH=174*mm
# Kieu chu dung chung giu cho bang, cong thuc va huong dan nhat quan.
STYLE={
 'body':ParagraphStyle('body',fontName='Body',fontSize=10.1,leading=15,spaceAfter=8),
 'title':ParagraphStyle('title',fontName='SansBold',fontSize=17,leading=23,textColor=BLUE,spaceAfter=13),
 'sub':ParagraphStyle('sub',fontName='SansBold',fontSize=11.1,leading=16,textColor=GREEN,spaceBefore=4,spaceAfter=7),
 'small':ParagraphStyle('small',fontName='Body',fontSize=8.7,leading=12.5,spaceAfter=7),
 'cell':ParagraphStyle('cell',fontName='Sans',fontSize=8.3,leading=11.6),
 'head':ParagraphStyle('head',fontName='SansBold',fontSize=8.3,leading=11.6,textColor=colors.white),
 'code':ParagraphStyle('code',fontName='Courier',fontSize=7.4,leading=11.3,spaceAfter=9)}
story=[]
def p(t,s='body'):return Paragraph(t,STYLE[s])
def para(t,s='body'):story.append(p(t,s))
def page(t):
 # Moi noi dung chinh bat dau o trang moi de de tra cuu khi lam theo huong dan.
 if story:story.append(PageBreak())
 para(t,'title')
def eq(t):
 # Doi cach viet ngan thanh ky hieu ma bo ve cong thuc cua Matplotlib ho tro.
 for a,b in [('le','leq'),('ge','geq')]:t=re.sub(r'\\'+a+r'(?![A-Za-z])',lambda m:'\\'+b,t)
 # Bam noi dung cong thuc de dung lai anh, khong phai bam ma nguon thi nghiem.
 path=ASSETS/('eq_'+hashlib.sha1(t.encode()).hexdigest()[:12]+'.png')
 if not path.exists():math_to_image('$'+t+'$',path,dpi=300,format='png',prop=FontProperties(size=13.2,math_fontfamily='dejavuserif'),color='#18364A')
 with PILImage.open(path) as im:w,h=im.size
 # Quy doi pixel sang point va thu nho neu cong thuc vuot be rong trang.
 scale=min(72/300,WIDTH/w)
 story.extend([Spacer(1,1.5*mm),Image(str(path),width=w*scale,height=h*scale),Spacer(1,2.7*mm)])
def tab(head,rows,cols):
 # Escape noi dung de ten file va ky hieu khong bi hieu thanh the dinh dang.
 data=[[p(html.escape(str(x)),'head') for x in head]]+[[p(html.escape(str(x)),'cell') for x in row] for row in rows]
 # Lap lai hang tieu de neu mot bang phai di qua nhieu trang.
 t=Table(data,colWidths=[WIDTH*x for x in cols],repeatRows=1)
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),BLUE),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#EDF3F7'),colors.white]),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
 story.extend([t,Spacer(1,3*mm)])
def code(t):story.append(Preformatted(t,STYLE['code']))
def footer(c,doc):
 # Chan trang ngan gon; ten file va thu muc khong gan ngay thang.
 c.setFont('Sans',7.3);c.setFillColor(colors.HexColor('#52616A'))
 c.drawString(18*mm,10*mm,'Active RIS - NOMA | Đối chiếu covariance trên development')
 c.drawRightString(192*mm,10*mm,str(doc.page))


def plot():
 # Doc cac dong ket qua goc; khong tao du lieu mo phong de thay ket qua that.
 rows=list(csv.DictReader((ROOT/'results/comparison_rows.csv').open(encoding='utf-8-sig')))
 moments=list(csv.DictReader((ROOT/'results/bank_moments.csv').open(encoding='utf-8-sig')))
 byjob=defaultdict(list)
 # Moi bank lay do lon lon nhat cua hang covariance tren ca H0 va H1.
 for r in rows:byjob[r['job_id']].append(max(abs(float(r['h0_omitted_fraction_of_full'])),abs(float(r['h1_omitted_fraction_of_full']))))
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
 fig,axes=plt.subplots(1,2,figsize=(8.4,3.8),layout='constrained')
 for k in (2,3,4,5):
  group=[m for m in moments if int(m['n_public'])==k]
  # Nhan 10^6 de doi ty phan phuong sai sang don vi phan trieu (ppm).
  axes[0].scatter([float(m['XY_correlation']) for m in group],[max(byjob[m['job_id']])*1e6 for m in group],s=25,label=f'K={k}')
 axes[0].set(xlabel='Tương quan mẫu X và Y',ylabel='Tỷ phần variance bị bỏ lớn nhất (ppm)');axes[0].legend(fontsize=8);axes[0].grid(alpha=.2)
 # Histogram dem luot nghiem, khong coi cac luot nay la bo tri doc lap.
 changes=np.array([float(r['gamma_change']) for r in rows]);axes[1].hist(changes*1e6,bins=45,color='#4B829F',edgecolor='white',linewidth=.3)
 axes[1].axvline(0,color='#A34A43',linestyle='--');axes[1].set(xlabel='Thay đổi DEP Gamma (đơn vị 10^-6)',ylabel='Số lượt allocation');axes[1].grid(alpha=.15)
 # Luu ca PNG de xem va PDF vector de chen vao bao cao nghien cuu.
 fig.savefig(ASSETS/'covariance.png',dpi=220);fig.savefig(ASSETS/'covariance.pdf');plt.close(fig)


def build():
 # Cac con so deu lay tu summary.json, khong nhap lai bang ket qua bang tay.
 o=DATA['overall'];e=DATA['example_largest_gamma_change'];plot()
 page('Đối chiếu covariance: kết quả và cách chạy')
 para('Đã hoàn thành bước kiểm tra phương sai dùng để khớp Gamma trên tập development đã lưu. Phép so sánh chỉ bổ sung hạng hiệp phương sai; toàn bộ allocation, mô hình nhiễu scalar RIS, rate, QoS và outage giữ nguyên.')
 tab(['Nội dung','Kết quả'],[
  ['Phạm vi','16 bố trí; K = 2-5; 64 bank; 512 tình huống; 18.432 lượt nghiệm'],
  ['Mẫu fading','100.000 realization/bank; tổng 6.400.000 realization được tái tạo'],
  ['Thay đổi DEP Gamma lớn nhất',f"{o['gamma_change_abs_max']:.12e}"],
  ['Lượt đổi kết luận chỉ theo Gamma',o['gamma_only_decision_changes']],
  ['Lượt đổi kết luận kiểm định đầy đủ',o['full_decision_changes']],
  ['MAE Gamma cũ so với empirical',f"{o['mae_old']:.12f}"],
  ['MAE Gamma có covariance',f"{o['mae_with_covariance']:.12f}"],
  ['Chạy PSO / train mới / dùng final test','0 / 0 / không']],[.48,.52])
 para('<b>Kết luận trong phạm vi đã kiểm tra:</b> thêm covariance làm moment đầy đủ về công thức, nhưng tác động đến DEP Gamma ở cấu hình hiện tại rất nhỏ. Không có bằng chứng từ phép đối chiếu này để yêu cầu tạo lại toàn bộ nhãn hoặc train từ đầu. Đây chưa phải so sánh các thuật toán được tối ưu lại bằng Gamma mới.')
 para('Trang 2-3 giải thích cách tính và kiểm tra tái lập; trang 4-6 trình bày kết quả; trang 7-9 hướng dẫn PowerShell; trang 10 nêu cách xử lý tiếp. Các bảng CSV trong gói có đầy đủ từng lượt và từng bank.','small')

 page('1. Chính xác phần nào được thay đổi?')
 para('Gọi X và Y là hai độ lợi công suất chưa nhân hệ số khuếch đại ρ². Chúng được sinh thành cặp trên cùng một mẫu fading:')
 eq(r'X=|\widetilde H_w|^2,\qquad Y=|\widetilde G_w|^2')
 para('Sau khi bỏ hằng công suất nhiễu máy thu biết trước tại Willie, biến công suất cần xấp xỉ là:')
 eq(r'Z_i=\rho^2(a_iX+b_rY),\quad a_1=\frac{(1+\kappa^2)P_a}{L_{ar}L_{rw}},\quad a_0=(1-m_b)a_1,\quad b_r=\frac{\sigma_r^2}{L_{rw}}')
 para('Đặt A = X − E[X] và B = Y − E[Y]. Khai triển bình phương của tổng có trọng số rồi lấy kỳ vọng:')
 eq(r'\mathbb{E}[(a_iA+b_rB)^2]=a_i^2\mathbb{E}[A^2]+b_r^2\mathbb{E}[B^2]+2a_ib_r\mathbb{E}[AB]')
 para('Hai số hạng bình phương cho hai phương sai; số hạng chéo cho hiệp phương sai. Vì thế:')
 eq(r'v_i^{\mathrm{old}}=\rho^4[a_i^2\operatorname{Var}(X)+b_r^2\operatorname{Var}(Y)]')
 eq(r'v_i^{\mathrm{full}}=v_i^{\mathrm{old}}+2\rho^4a_ib_r\operatorname{Cov}(X,Y)')
 para('Trung bình μᵢ vẫn giữ nguyên. Cả hai cách tiếp tục khớp Gamma bằng cùng quy tắc và dùng cùng bộ tìm tất cả giao điểm mật độ trong miền logarit:')
 eq(r'\mu_i=\rho^2[a_i\mathbb{E}[X]+b_r\mathbb{E}[Y]]')
 eq(r'k_i=\frac{\mu_i^2}{v_i},\qquad\theta_i=\frac{v_i}{\mu_i}')
 para('Từ “full” chỉ việc có đủ các hạng trong công thức phương sai. Moment vẫn được ước lượng từ mẫu, và phân phối tổng chưa chắc Gamma. Không dùng từ này để tuyên bố DEP Gamma đã trở thành chính xác.')
 para('Script giữ đúng ddof của cấu hình gốc khi tính var và cov; không trộn ddof = 0 với ddof = 1, không xáo trộn lại các cặp X,Y, và không thay mô hình scalar RIS noise. Quy ước chia cho M-ddof được mô tả trong tài liệu NumPy [2].','small')

 page('2. Bank độc lập và các kiểm tra tái lập')
 para('Các allocation được đọc từ audit/*.json của bước 7h development. Mỗi file đã chứa nghiệm cố định trước khi sinh bank development_audit. Script tái tạo hình học và bank bằng đúng frozen_runtime, entropy và số mẫu trong metadata gốc.')
 tab(['Kiểm tra','Kết quả'],[
  ['Tái tính Gamma cũ cho toàn bộ lượt nghiệm',f"Sai khác tuyệt đối lớn nhất {DATA['max_old_gamma_reproduction_abs_error']:.3e}"],
  ['Tính lại empirical trực tiếp',f"{DATA['empirical_reference_checks']} kiểm tra; một nghiệm đã định trước/bank; sai khác lớn nhất {DATA['max_empirical_reference_reproduction_abs_error']:.1f}"],
  ['Phương sai đầy đủ so với var của tổng mẫu',f"Sai khác tương đối lớn nhất {DATA['max_variance_identity_relative_error']:.3e}"],
  ['Nội dung file nguồn trước/sau',f"{DATA['original_files_verified_unchanged']} file giữ nguyên"],
  ['Môi trường chạy báo cáo',f"Python {DATA['preflight']['python']}; NumPy {DATA['preflight']['numpy']}; SciPy {DATA['preflight']['scipy']}"]],[.52,.48])
 para('<b>DEP empirical trong các bảng:</b> dùng lại giá trị và cận dưới đã lưu cho mọi allocation. Không tính lại empirical cho cả 18.432 lượt. Có 64 phép tính empirical trực tiếp để xác minh việc tái tạo bank, và Gamma cũ được đối chiếu ở mọi lượt. Cách làm này tránh lặp lại toàn bộ các phép sắp xếp CDF tốn thời gian.')
 para('Tất cả phép tái tạo đều khớp trong dung sai đã khai báo. Nếu trên máy khác Gamma cũ hoặc empirical tham chiếu không khớp, script dừng; không tiếp tục bằng cách lặng lẽ nhận một bank khác. Source snapshot được import với chế độ không ghi bytecode để không sinh __pycache__ vào bản lưu.')
 para('18.432 lượt không phải 18.432 bố trí độc lập: một tình huống có nhiều phương pháp, ngân sách và seed, dùng chung bank. Báo cáo theo method/budget và theo case được xuất riêng để tránh diễn giải số lượt thành số dữ liệu độc lập.','small')

 page('3. Kết quả theo phương pháp và ngân sách')
 names={'full_pso':'Full PSO','random_short_pso':'Random short PSO','gnn_direct':'GNN trực tiếp','mlp_direct':'MLP trực tiếp','gnn_short_pso':'GNN + short PSO','mlp_short_pso':'MLP + short PSO'}
 tab(['Phương pháp','B','Số lượt','MAE cũ','MAE có cov','Max |đổi DEP|'],[
  [names[r['method']],r['budget'],r['rows'],f"{r['mae_old']:.8f}",f"{r['mae_with_covariance']:.8f}",f"{r['gamma_change_abs_max']:.2e}"] for r in DATA['by_method_budget']],[.26,.07,.10,.19,.19,.19])
 para(f"Trên toàn bộ lượt, MAE đổi từ {o['mae_old']:.12f} sang {o['mae_with_covariance']:.12f}, tăng {o['mae_with_covariance']-o['mae_old']:.3e}. RMSE đổi từ {o['rmse_old']:.12f} sang {o['rmse_with_covariance']:.12f}. Các giá trị cực gần nhau; CSV giữ độ chính xác đầy đủ.")
 para(f"Có {o['closer_to_empirical_rows']:,} lượt gần empirical hơn và {o['farther_from_empirical_rows']:,} lượt xa hơn. Đây là so sánh với một ước lượng mẫu, không phải một phép kiểm định cho rằng xấp xỉ cũ tốt hơn trên phân phối thật.")
 para(f"Số lượt qua bộ kiểm tra đầy đủ vẫn là {o['old_full_passes']:,}/{o['rows']:,} khi chỉ thay cách khớp Gamma. Con số này gộp mọi ngân sách development trong bảng; không thay cho tỷ lệ đạt của sáu phương pháp trên final test.")

 page('4. Vì sao tác động covariance nhỏ ở đây?')
 path=ASSETS/'covariance.png'
 with PILImage.open(path) as im:w,h=im.size
 story.append(Image(str(path),width=WIDTH,height=WIDTH*h/w));para('Hình 1. Tương quan và tác động của covariance.','small')
 corr=DATA['correlation_min_median_max'];frac=DATA['omitted_variance_fraction_min_median_max']
 para(f"Tương quan mẫu X,Y trên 64 bank nằm trong [{corr[0]:.6f}, {corr[2]:.6f}]. Tỷ phần hạng bị bỏ so với phương sai đầy đủ nằm trong [{frac[0]:.6e}, {frac[2]:.6e}]. Giá trị lớn nhất theo độ lớn chỉ cỡ vài phần triệu phương sai.")
 eq(r'\frac{b_r}{a_1}=\frac{\sigma_r^2L_{ar}}{(1+\kappa^2)P_a}')
 para('Hạng covariance còn bị nhân bởi a_i b_r. Trong chế độ công suất/nhiễu đang xét, hệ số b_r nhỏ so với a_i, nên tác động của hạng chéo có thể nhỏ ngay cả khi X,Y không độc lập. Đây là kết quả của chính cấu hình đã chạy, không phải lý do để giả định covariance luôn bằng 0.')
 para('Trục trái dùng ppm, tức một phần triệu. Trục phải dùng đơn vị 10^-6 cho thay đổi DEP; các thay đổi không bị làm tròn thành 0. Mỗi chấm ở hình trái là một bank, còn histogram bên phải đếm các lượt allocation có phụ thuộc qua bank chung.','small')

 page('5. Một ví dụ và ý nghĩa đối với đồ án')
 para(f"Lượt có |đổi DEP| lớn nhất thuộc {e['case_id']}, phương pháp {names[e['method']]}, B = {e['budget']}. Allocation của lượt này được giữ nguyên.")
 tab(['Đại lượng','Giá trị'],[
  ['Yêu cầu DEP xi',f"{e['xi']:.12f}"],['Gamma cũ',f"{e['gamma_old_recomputed']:.12f}"],
  ['Gamma có covariance',f"{e['gamma_with_covariance']:.12f}"],['Empirical đã lưu',f"{e['dep_empirical_saved']:.8f}"],
  ['Cận dưới empirical đã lưu',f"{e['dep_lower_saved']:.12f}"],['Đổi DEP Gamma',f"{e['gamma_change']:.12e}"]],[.53,.47])
 para('Trong ví dụ này, cả hai Gamma đều đạt xi; cận dưới empirical cũng đạt. Thay variance không làm Bob rate, public rate, outage hay allocation đổi. Nếu việc đổi Gamma làm một lượt đổi kết luận thì script sẽ ghi lại, nhưng dữ liệu hiện tại không có lượt như vậy.')
 para('Hai việc không được suy ra','sub')
 para('Thứ nhất, kết quả không chứng minh Gamma chính xác: sai khác Gamma-empirical còn chịu việc thay phân phối bằng Gamma và sai số empirical hữu hạn mẫu. Thứ hai, kết quả không chứng minh một lượt PSO mới sẽ đi đúng cùng quỹ đạo hoặc chọn đúng cùng nhãn; phép đối chiếu đang giữ proposal cố định. Các ứng viên gần ngưỡng tìm kiếm có thể nhạy với thay đổi nhỏ.')
 para('Hiện chưa có cơ sở để tạo lại toàn bộ nhãn hoặc huấn luyện lại chỉ vì covariance. Khi phát triển code mới, có thể giữ công thức phương sai đầy đủ và chạy một thí nghiệm PSO nhỏ trên development để kiểm tra tác động tới tìm kiếm. Việc này tách khỏi quyết định thêm trần công suất/gain, vì các trần đó thay đổi bài toán.')

 page('6. Chuẩn bị trên máy Windows của bạn')
 para('Lưu ZIP được gửi kèm tại G:\\Research\\covariance_audit.zip, rồi mở PowerShell và giải nén:')
 code(r'''Expand-Archive -LiteralPath "G:\Research\covariance_audit.zip" `
  -DestinationPath "G:\Research" -Force''')
 para('Sau giải nén cần có G:\\Research\\covariance_audit\\audit_covariance.py. Sau đó khai báo các đường dẫn:')
 code(r'''cd "G:\Research\Active-RIS-NOMA"
$py = "G:\Research\venvs\ris_noma_5b\Scripts\python.exe"
$tool = "G:\Research\covariance_audit\audit_covariance.py"
$dev = "G:\Research\Active-RIS-NOMA\results\step7h_development32"
$out = "G:\Research\Active-RIS-NOMA\results\covariance_audit"
Test-Path $py
Test-Path $tool
Test-Path "$dev\audit"
Test-Path "$dev\source_snapshot\step7h\frozen_runtime\ris_noma\dep.py"''')
 para('Bốn Test-Path phải trả True. Những dòng gán biến không in gì là bình thường. Nếu lưu dự án ở nơi khác, chỉ sửa các đường dẫn trên; không thay nội dung các file 7h.')
 para('Kiểm tra thư viện bằng đúng Python đang dùng:')
 code(r'''& $py -c "import sys,numpy,scipy; print(sys.executable); print(numpy.__version__); print(scipy.__version__)"''')
 para('Script audit chỉ cần NumPy và SciPy, không nạp checkpoint hay PyTorch. Nếu thiếu một trong hai thư viện, dùng &amp; $py -m pip install numpy scipy. Nếu đã import được thì không cần nâng cấp môi trường đang có. Các thư viện tạo PDF chỉ cần khi bạn muốn tự dựng lại tài liệu này.','small')

 page('7. Chạy kiểm tra, chạy nhanh và chạy đầy đủ')
 para('Bước A: kiểm tra đầu vào, chưa sinh lại bank.','sub')
 code(r'& $py $tool --development $dev --check')
 para('Mong đợi ready = true; 64 nhóm bank; 16 bố trí; K gồm 2,3,4,5; 18.432 lượt; 100.000 mẫu/bank. Nếu khác, kiểm tra đúng thư mục development đã lưu, không sửa số liệu để ép khớp.')
 para('Bước B: chạy nhanh một nhóm đầu tiên cho mỗi K.','sub')
 code(r'& $py $tool --development $dev --output $out --quick')
 para('Sẽ có các dòng [1/4] đến [4/4], rồi completed = true. Phạm vi là 4 bank, 32 tình huống, 1.152 lượt. Đây là kiểm tra nhanh để phát hiện lỗi đường dẫn/môi trường, không phải kết quả toàn bộ development.')
 para('Bước C: chạy đủ toàn bộ development.','sub')
 code(r'& $py $tool --development $dev --output $out --full')
 para('Theo dõi [1/64] đến [64/64]. Các nhóm đã tính ở bước quick được tái sử dụng từ cache nếu input và thư viện vẫn giống nhau. Các dòng cached là bình thường. Cuối lượt phải có completed = true, mode = full, groups = 64, cases = 512, rows = 18432.')
 para('Có thể chạy lại đúng lệnh --full nếu bị ngắt: các nhóm đã hoàn thành được đọc lại, chỉ nhóm đang làm dở cần tính lại. Không sửa cache bằng tay. Nếu đổi dữ liệu hoặc thư viện, hãy chọn output mới. Mỗi lần chạy đầy đủ kiểm tra nội dung file nguồn trước và sau.')
 para(f"Lượt full trong môi trường phân tích dùng khoảng {DATA['seconds']:.1f} giây, có dùng lại 4 nhóm quick. Đây không phải cam kết thời gian trên laptop và không phải số đo tốc độ PSO. Script dùng lần lượt từng bank để hạn chế bộ nhớ.",'small')

 page('8. Đọc kết quả và xử lý lỗi')
 code(r'''notepad "$out\summary.json"
Import-Csv "$out\by_method_budget.csv" |
  Format-Table method,budget,mae_old,mae_with_covariance,full_decision_changes -AutoSize''')
 tab(['File / trường','Cách đọc'],[
  ['summary.json','Tổng hợp phạm vi, độ lệch Gamma, số lượt đổi kết luận, kiểm tra tái lập.'],
  ['comparison_rows.csv','Mỗi lượt allocation: Gamma cũ/mới, empirical, cận dưới, variance và các cờ đạt.'],
  ['bank_moments.csv','Moment cặp X,Y, covariance, correlation và entropy từng bank.'],
  ['by_method_budget.csv','So sánh tách theo phương pháp và ngân sách, tránh gộp nhầm.'],
  ['by_case.csv','Tóm tắt theo mỗi tình huống, không coi mỗi seed là bố trí mới.'],
  ['full_decision_changes','Đổi kết luận khi chỉ thay Gamma; các kiểm tra còn lại giữ nguyên.']],[.34,.66])
 para('Nếu báo thiếu frozen_runtime, kiểm tra bộ development có source_snapshot. Chỉ dùng --runtime để chỉ tới đúng bản snapshot nếu nó nằm ở chỗ khác; không thay bằng source đang phát triển. Nếu receipt, Gamma cũ hoặc empirical tham chiếu không khớp, giữ thông báo lỗi và phiên bản thư viện; không bỏ kiểm tra hoặc tự tăng dung sai để chạy qua.')
 para('Các kết quả đóng gói nằm trong results/ cạnh script. Lệnh trên tạo một thư mục output riêng trong dự án trên máy bạn. Không chép đè results/ của gói vào development32/test40 gốc. Gói không chứa lại toàn bộ dữ liệu, source snapshot hoặc model weight, vì chúng đã có trong dự án.')

 page('9. Việc tiếp theo sau phép đối chiếu này')
 para('Kết luận có thể trình bày với giảng viên','sub')
 para('“Em đã đối chiếu phương sai Gamma có và không có covariance trên cùng các nghiệm development. Công thức đầy đủ tái lập đúng phương sai của tổng mẫu. Trong cấu hình đã khảo sát, DEP Gamma đổi tối đa khoảng 2,02 nhân 10 mũ -7, không lượt nào đổi kết luận kiểm định. Vì thế chưa cần tạo lại toàn bộ nhãn hay train từ đầu chỉ vì phần covariance này. Em sẽ kiểm tra tiếp tác động tới một lượt tìm kiếm PSO, vì thí nghiệm vừa rồi giữ nghiệm cố định.”')
 para('Trình tự triển khai','sub')
 para('Giữ bộ benchmark cũ làm mốc. Trong phiên bản nghiên cứu mới, bổ sung covariance bằng các moment cặp được cache một lần mỗi bank; không cần tính covariance lại cho từng particle. Chạy pilot PSO cũ/mới trên development với cùng bank và ngân sách để xem tác động tới tìm kiếm. Tích hợp cận m_b theo QoS như một thay đổi riêng có cơ sở toán học. Chỉ sau khi chốt có thay điều kiện công suất/gain hay không mới quyết định cập nhật nhãn và huấn luyện.')
 para('Giới hạn kết luận','sub')
 para('Kết quả áp dụng cho development K = 2-5 và cấu hình kênh/công suất/nhiễu đã lưu. Không suy rộng rằng covariance luôn không đáng kể ở chế độ nhiễu khác. Không dùng final test để chọn sửa đổi. Nếu sau này chốt thiết kế mới và báo cáo tổng quát hóa, cần một đánh giá cuối độc lập với các quyết định thiết kế đó.')
 para('Nguồn và kiểm tra','sub')
 para('[1] step7h_development32: audit/*.json, metadata bank_entropy, inputs và source_snapshot. Các hàm nguồn: channels.build_bank, continuous_data.geometry_from, dep.fit_gamma, dep.minimize_gamma_dep, dep.minimize_empirical_dep. Tất cả dữ liệu đọc đều giữ nguyên.','small')
 para('[2] Tài liệu chính thức NumPy: <link href="https://numpy.org/doc/stable/reference/generated/numpy.cov.html" color="#245A7A">numpy.cov</link> và <link href="https://numpy.org/doc/stable/reference/generated/numpy.var.html" color="#245A7A">numpy.var</link>. Quy ước ddof được giữ nhất quán với cấu hình gốc.','small')
 # Dung trang A4 va le co dinh; chi ghi PDF vao output/pdf trong goi cong cu.
 doc=SimpleDocTemplate(str(OUT/'covariance_report.pdf'),pagesize=(210*mm,297*mm),leftMargin=18*mm,rightMargin=18*mm,topMargin=18*mm,bottomMargin=18*mm,title='Đối chiếu covariance và hướng dẫn chạy Active RIS NOMA',author='Hoàng Trường Giang')
 doc.build(story,onFirstPage=footer,onLaterPages=footer)
 print(OUT/'covariance_report.pdf')


if __name__=='__main__':build()
