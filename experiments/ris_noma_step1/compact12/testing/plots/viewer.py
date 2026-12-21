"""Build offline HTML pages with links relative to the current report directory."""
from html import escape
from .tables import tables, write_tex
from .figures import TITLES, STEMS, NAMES, COLORS

CSS = """
* {box-sizing:border-box} body{margin:0;background:#f2f5f7;color:#18354a;
 font:16px/1.5 system-ui,'Segoe UI',sans-serif} main, .wrap{max-width:1180px;margin:auto;padding:0 24px}
header{background:#0f2b40;color:white;padding:30px 0 24px}
header p{color:#cee0ea;margin:3px 0}.eyebrow{letter-spacing:.13em;font-size:13px;font-weight:700;color:#83e2cf}
h1{font-size:clamp(26px,4vw,38px);line-height:1.2;margin:10px 0}
h2{font-weight:700;font-size:25px;margin:38px 0 12px;scroll-margin-top:64px}
h3{font-size:18px;margin:0 0 13px}h2 span{font-weight:500;color:#007465}
a{color:#066897;text-underline-offset:3px}
header a{float:right;color:white}nav{position:sticky;top:0;background:white;border-bottom:1px solid #cfdee6;z-index:1}
nav .wrap{display:flex;gap:22px;overflow:auto;padding-block:12px;white-space:nowrap;font-size:15px}
article,figure{background:white;border-radius:8px;padding:22px;margin:17px 0 24px;border:1px solid #d9e3eb;
 scroll-margin-top:66px} img{width:100%;max-width:930px;display:block;margin:6px auto}
.links{display:flex;gap:16px;flex-wrap:wrap;font-weight:600;font-size:14px}
figcaption,p.note{color:#445e72;margin:14px 0;font-size:15px;max-width:95ch}
.scroll{overflow-x:auto}table{width:100%;white-space:nowrap;border-collapse:collapse;font-size:14px;
 font-variant-numeric:tabular-nums}td,th{text-align:right;padding:6px 8px}
tr:nth-child(even){background:#f3f7fa}th{color:white;background:#1b455c}td.left,th.left{text-align:left}
tr.section td{border-top:2px solid #b5c8d2}tr:hover td{background:#e1f4f1}
td.fail{color:#992637;font-weight:700}td.missing{color:#6a7c87}
i.dot{display:inline-block;width:8px;height:8px;margin-right:6px;border-radius:50%}
.details{border-left:4px solid #0e8679;padding:8px 14px;background:#e2f1f0;margin:18px 0}
footer{padding:20px 0 50px;color:#526a79;font-size:14px}
code{font-size:14px}sub{line-height:0}p{max-width:96ch}
@media(max-width:700px){main,.wrap{padding:0 11px}article,figure{padding:12px}header a{float:none}}
@media print{body{background:white;color:black}header{background:white;color:black;padding:0}header p,.eyebrow{color:#123}
header a,nav,.links,footer{display:none}article,figure{break-inside:avoid;padding:5px;margin:8px 0;border:none}
th{color:#123;background:#eee}td,th{font-size:9px;padding:3px}h2,h3{break-after:avoid}
h2{margin-top:10px}figcaption,p.note{font-size:11px}.scroll{overflow:visible}main{padding:0}}
"""

CAPTION = {
'vi':[
    'Công suất 35 dBm. Mỗi cột dùng một giá trị K. So sánh sáu phương pháp tại cùng mức DEP yêu cầu. Hàng dưới dùng ngưỡng phát hiện tốt nhất của Willie cho từng nghiệm đạt. Đối chiếu số lượt ở Bảng 1(a) và 1(b).',
    'K = 2, DEP yêu cầu 0,85. Chỉ thay đổi tổng công suất. Điểm 35 dBm được dùng lại từ Hình 1. Bảng dưới hình cho biết số lượt đạt ở từng mức công suất.',
    'Công suất 35 dBm, DEP yêu cầu 0,85. Hàng dưới lấy tốc độ thấp nhất trong K luồng công khai của từng nghiệm trước khi tính trung bình qua các seed đạt. K = 6 nằm ngoài dải huấn luyện.',
    'Công suất 35 dBm. Hàng trên biểu diễn phần công suất của Bob tại Alice. Hàng dưới biểu diễn phần dành cho Active RIS. Bảng 1(a) và 1(b) cho biết số lượt đạt ở từng điểm. Các giá trị trung bình này không thay cho một nghiệm cụ thể.',
    'Công suất 35 dBm, DEP yêu cầu 0,85. PSO tìm theo DEP Gamma tối thiểu 0,86. Tại mỗi vòng, lấy tốc độ tốt nhất của từng seed đã có nghiệm đạt điều kiện tìm kiếm, rồi lấy trung bình các seed đó. Hàng dưới so sánh các phương pháp trong số vòng dành cho PSO ngắn. Kết quả kiểm định cuối dùng mẫu khác.',
    'K = 2, 35 dBm, DEP yêu cầu 0,85. Tại mỗi ngưỡng, cộng xác suất báo động giả và xác suất bỏ sót. Dấu tròn và dấu vuông chỉ cực tiểu của hai đường. Giá trị thực nghiệm quyết định điều kiện che giấu. Ngưỡng được tính bằng W rồi chuyển sang dBm.',
    'Mỗi nhóm cột ứng với một giá trị K. Tỷ lệ được tính trên tất cả các lượt của từng phương pháp tại K đó. Đối chiếu số đạt, số trượt và các điều kiện vi phạm trong Bảng 3.',
    'Trục đứng dùng thang logarit. Bảng ghi thời gian trung bình theo mili giây trên mỗi lượt. Phạm vi đo gồm tiền xử lý, suy luận và hiệu chỉnh khi dùng mạng, cùng thời gian PSO nếu có. Thời gian kiểm định cuối được tách riêng.'],
'en':[
    'Total power is 35 dBm. Compare the six methods at the same required DEP within one column. The lower panels use the minimizing detection threshold for each feasible allocation. See Tables 1(a) and 1(b) for the counts.',
    'K = 2, required DEP 0.85. Only total power changes. The 35 dBm point is shared with Figure 1. Pass counts are shown below.',
    'Total power is 35 dBm and required DEP is 0.85. The lower panel uses each allocation’s lowest public rate before averaging over feasible seeds. K = 6 is outside the training range.',
    'At 35 dBm, the upper row gives Bob’s share at Alice and the lower row gives the Active RIS share. See Tables 1(a) and 1(b) for the counts. A mean allocation need not be a feasible solution.',
    'At 35 dBm and required DEP 0.85, the Gamma DEP search target is 0.86. Each sweep averages the best feasible rate over seeds with a feasible candidate so far. The lower row uses the short PSO sweep budget. Final testing uses independent samples.',
    'K = 2, 35 dBm, required DEP 0.85. The total error is the sum of false alarm and missed detection probabilities. Circle and square markers denote the minima. The empirical minimum is used for the covertness constraint. Thresholds are converted from W to dBm.',
    'Each group corresponds to a single K. The denominator includes all attempts for the method at that K. Table 3 lists passes, failures and violations.',
    'The vertical axis is logarithmic. The table reports the arithmetic mean time per attempt in milliseconds. Timing includes network preprocessing, inference and calibration where applicable, plus PSO where used. Final assessment is timed separately.']}


def pretty(text):
    # Escape values before turning known math tokens into HTML superscripts and subscripts.
    out=escape(text)
    for token,sub in (('ξ_req','ξ<sub>req</sub>'),('P_FA','P<sub>FA</sub>'),('P_MD','P<sub>MD</sub>'),
                      ('m_b','m<sub>b</sub>'),('m_1','m<sub>1</sub>'),('m_2','m<sub>2</sub>'),
                      ('R_b','R<sub>b</sub>'),('R_C1','R<sub>C₁</sub>'),('R_C2','R<sub>C₂</sub>'),
                      ('P_a ','P<sub>a</sub> '),('P_r ','P<sub>r</sub> ')):
        out=out.replace(token,sub)
    return out


def page(d,folder,lang):
    en=lang=='en'
    def t(vi,eng):
        return eng if en else vi
    def links(*items):
        return '<div class="links">'+''.join(f'<a href="{url}">{escape(s)}</a>' for url,s in items)+'</div>'
    # HTML tables and LaTeX fragments use the same records and rounding rules.
    pack={v.name:v for v in tables(d,lang)}
    colors={s:COLORS[m] for m,s in NAMES[lang].items()}
    def table(name,source):
        a=pack[name]
        write_tex(a,folder/lang)
        out=[f'<article id="{name}"><h3>{escape(a.title)}</h3><div class="scroll"><table><thead>']
        for n,row in enumerate([a.heads,*a.rows]):
            tag='td' if n else 'th'
            if n==1:
                out.append('</thead><tbody>')
            out.append('<tr class="section">' if a.group and n>1 and (n-1)%a.group==0 else '<tr>')
            for i,value in enumerate(row):
                cls='left' if i in a.left else ('fail' if value in ('Trượt','Fail') else ('missing' if value=='—' else ''))
                dot=f'<i class="dot" style="background:{colors[value]}"></i>' if value in colors else ''
                out.append(f'<{tag} class="{cls}">{dot}{pretty(value)}</{tag}>')
            out.append('</tr>')
        out.append('</tbody></table></div><p class="note">'+pretty(a.note)+'</p>')
        out.append(links((lang+'/'+name+'.tex','LaTeX'),('tables/'+source+'.csv','CSV'))+'</article>')
        return ''.join(out)
    # Each preview links to a vector PDF and a high-resolution PNG of the same figure.
    def pic(i):
        f=lang+'/'+STEMS[i]
        title=(t('Hình ','Figure ')+str(i+1)+' · ' if i<5 else '')+TITLES[lang][i]
        return (f'<figure id="{STEMS[i]}"><h3>{title}</h3><a href="{f}.pdf"><img src="{f}.png" '
                f'alt="{title}"></a><figcaption>{CAPTION[lang][i]}</figcaption>'+
                links((f+'.pdf','PDF'),(f+'.png','PNG · 300 dpi'))+'</figure>')
    info=d.info
    env=d.plan['environment']
    workers=', '.join(map(str,info['workers']))
    main=t('Phân bổ công suất cho truyền thông ẩn','Covert communication power allocation')
    sections=[('case',t('Khảo sát theo tình huống','Controlled cases')),('ref',t('Nghiệm chi tiết','Allocations')),
              ('curves',t('Công suất và số người dùng','Power and users')),('search',t('Hội tụ','Convergence')),
              ('detector',t('Ngưỡng Willie','Willie’s threshold')),('many',t('Kiểm thử theo K','Testing by K'))]
    nav=''.join(f'<a href="#{anchor}">{label}</a>' for anchor,label in sections)
    def head(i):
        a,title=sections[i]
        return f'<h2 id="{a}"><span>0{i+1} &nbsp;</span>{title}</h2>'
    other=t('<a href="paper.html">English</a>','<a href="index.html">Tiếng Việt</a>')
    scope=t('Bố trí khảo sát ','Controlled layout ')+str(info['controlled_layout'])
    scope+=t(' · Số bố trí được nhận trên số đã xét ',' · Accepted / screened ')+str(info['layouts_accepted'])+'/'+str(info['layouts_screened'])
    scope+=t(' · PSO ngắn, số lần đánh giá ',' · Short PSO evaluations ')+str(info['budgets']['short'])
    text=[f'<!doctype html><html lang="{lang}"><head><meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f'<title>{main} · Active RIS–NOMA</title><style>{CSS}</style></head><body>',
        f'<header><div class="wrap">{other}<div class="eyebrow">ACTIVE RIS–NOMA &nbsp; / &nbsp; 12–12–2 &nbsp; / &nbsp; T14</div>',
        f'<h1>{main}</h1><p>{scope}</p></div></header><nav><div class="wrap">{nav}</div></nav><main>',
        '<p class="details">'+t('So sánh tốc độ trong cùng một tình huống. Một điểm dùng các lượt qua kiểm định của đúng phương pháp tại điểm đó. Nếu không có lượt đạt, đường bị ngắt. Các đường có thể trùng nhau. Xem số liệu trong bảng trước khi so sánh.',
        'Compare rates within the same case. Each point uses the feasible trials of the corresponding method at that point. Gaps indicate no feasible trial. Lines may overlap. The tables give the exact counts.')+'</p>',
        links(('tables/coordinates.csv',t('Tọa độ theo K (m)','Coordinates by K (m)'))),
        head(0),pic(0),table('B1a','B1a'),table('B1b','B1b'),pic(3),head(1),table('B2a','B2'),table('B2b','B2'),
        head(2),pic(1),table('N_F2','F2'),pic(2),table('N_F3','F3'),head(3),pic(4),table('N_F5','F5'),
        head(4),pic(5),table('Willie_min','Willie'),head(5)]
    count=info['totals']['sampled']['cases']
    text.append('<p>'+str(count)+t(' tình huống trên các bố trí kiểm thử. Mỗi K gồm ',' sampled cases. Each K contains ')+
                str(count//5)+t(' tình huống. Mỗi mạng trực tiếp có một lượt cho mỗi tình huống. Các phương pháp có PSO có ba lượt. K = 6 là ngoại suy.',
                ' cases. Each direct network uses one attempt per case and each PSO method uses three. K = 6 is extrapolation.')+'</p>')
    text.extend([pic(6),table('B3a','B3'),table('B3b','B3'),pic(7)])
    text.append('<p class="note">'+escape(env['system'])+' · Python '+escape(env['python'])+
                t(' · Số tiến trình khi đo ',' · Worker counts ')+escape(workers)+'. '+
                t('Khi báo cáo thời gian, bổ sung cấu hình máy đã chạy kiểm thử.','Specify the test hardware when reporting times.')+'</p>')
    # Flag changing worker counts because parallelism can affect the reported wall-clock times.
    if len(info['workers'])!=1:
        text.append('<p class="details">'+t('Số tiến trình thay đổi giữa các lượt. Cần kiểm tra điều kiện đo trước khi so sánh.',
                                           'Worker counts changed across runs. Check timing conditions before comparison.')+'</p>')
    text.append('<footer>'+t('Dùng bản PDF của hình khi viết báo cáo. Các bảng LaTeX cần gói graphicx. Ví dụ chèn bảng trong môi trường table bằng ',
                              'Use the PDF figures for typesetting. Table fragments require graphicx. Inside a table environment use ')+
                r'<code>\input{'+lang+'/B1a.tex}</code>. '+t('Thêm tiêu đề và chú thích theo nội dung trên trang.',
                     'Add a caption and the accompanying note from this page.')+'</footer></main></body></html>')
    (folder/t('index.html','paper.html')).write_text('\n'.join(text),encoding='utf-8')
