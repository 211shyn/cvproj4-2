"""SAMURAI 최종 발표(5분) PPTX 생성 스크립트.

실행: python docs/final/slides/build_deck.py  (python-pptx, Pillow 필요)
"""
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

DOCS = Path(__file__).resolve().parents[1]
FIG = DOCS / "figures"
AST = Path(__file__).resolve().parent
OUT = AST / "SAMURAI_final_presentation.pptx"

FONT = "맑은 고딕"
NAVY = RGBColor(0x14, 0x21, 0x3D)
INK = RGBColor(0x1F, 0x29, 0x37)
MUTED = RGBColor(0x5B, 0x65, 0x73)
BLUE = RGBColor(0x25, 0x7D, 0xE0)
ORANGE = RGBColor(0xF4, 0x72, 0x30)
TINT = RGBColor(0xF1, 0xF4, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
ICE = RGBColor(0xC9, 0xD6, 0xEA)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SW = 13.333


def _font(run, size, color, bold=False):
    f = run.font
    f.size, f.bold, f.color.rgb, f.name = Pt(size), bold, color, FONT
    rpr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rpr.find(qn(tag))
        if el is None:
            el = rpr.makeelement(qn(tag), {})
            rpr.append(el)
        el.set("typeface", FONT)


def text(slide, x, y, w, h, paras, size=16, color=INK, bold=False,
         align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, space=6, name=None):
    """paras: str | list[str | list[(text, opts)]]"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(space)
        runs = [(p, {})] if isinstance(p, str) else p
        for t, o in runs:
            r = para.add_run()
            r.text = t
            _font(r, o.get("size", size), o.get("color", color), o.get("bold", bold))
    return tb


def box(slide, x, y, w, h, fill, name=None, rounded=True):
    shp = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h))
    if rounded:
        shp.adjustments[0] = 0.08
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    shp.line.fill.background()
    shp.shadow.inherit = False
    if name:
        shp.name = name
    return shp


def image(slide, path, x, y, w=None, h=None, name=None, alt=""):
    iw, ih = Image.open(path).size
    if w and not h:
        h = w * ih / iw
    elif h and not w:
        w = h * iw / ih
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        pic.name = name
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic, w, h


def bg(slide, color):
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


PAGE = [0]


def content_slide(title, notes):
    s = prs.slides.add_slide(BLANK)
    bg(s, WHITE)
    PAGE[0] += 1
    text(s, 0.6, 0.42, 12.1, 0.8, title, size=28, color=NAVY, bold=True,
         anchor=MSO_ANCHOR.MIDDLE, name="Title")
    text(s, 12.2, 7.0, 0.6, 0.3, str(PAGE[0] + 1), size=10, color=MUTED,
         align=PP_ALIGN.RIGHT, name="Page number")
    s.notes_slide.notes_text_frame.text = notes
    return s


def stat(slide, x, y, w, big, label, color=NAVY, h=1.45, name=None):
    box(slide, x, y, w, h, TINT, name=name)
    text(slide, x + 0.3, y + 0.16, w - 0.6, 0.7, big, size=32, color=color, bold=True)
    text(slide, x + 0.3, y + 0.86, w - 0.6, h - 0.95, label, size=14, color=INK)


# ---------------------------------------------------------------- 0. 표지
s = prs.slides.add_slide(BLANK)
bg(s, NAVY)
text(s, 0.9, 2.2, 11.5, 0.5, "CV 프로젝트 최종 발표", size=18, color=ICE)
text(s, 0.9, 2.8, 11.5, 1.4, "SAMURAI의 ‘선택’은 더 나아질 수 있는가",
     size=40, color=WHITE, bold=True)
text(s, 0.9, 4.05, 11.5, 0.9,
     "메모리 선택과 마스크 후보 선택의 상한 측정, 그리고 실패 원인 진단",
     size=20, color=ICE)
text(s, 0.9, 6.3, 11.5, 0.4, "2026. 12. 21", size=14, color=ICE)
s.notes_slide.notes_text_frame.text = (
    "(5초) 안녕하세요. SAMURAI의 메모리 선택과 마스크 선택을 개선할 수 있는지, "
    "그리고 왜 잘 안 되는지를 분석한 결과를 발표하겠습니다.")

# ---------------------------------------------------------------- 1. 문제
s = content_slide(
    "SAMURAI는 매 프레임 두 번 ‘고르는’ 결정을 한다",
    "(40초) SAMURAI는 SAM 2에 칼만 필터를 붙인 추적기입니다. 매 프레임 두 번 고르는 결정을 합니다. "
    "첫째, 과거 프레임 중 어떤 것을 메모리로 쓸지. 둘째, 디코더가 내놓는 마스크 후보 3개 중 무엇을 출력할지. "
    "둘 다 손으로 정한 규칙과 고정 임계값으로 동작합니다. 그래서 질문은 이 규칙을 바꾸면 성능이 오르는가였습니다. "
    "방법은 먼저 정답을 보고 고르는 Oracle로 상한을 재고, 규칙과 학습으로 그 상한을 얼마나 회복하는지 본 뒤, "
    "안 되는 이유를 진단하는 순서였습니다.")
image(s, FIG / "fig01_pipeline.png", 0.6, 1.55, w=7.6, name="Pipeline figure",
      alt="SAMURAI 파이프라인과 두 결정 지점")
cards = [
    ("①  메모리 선택", "과거 프레임 중 무엇을 기억할지\n(예측 IoU > 0.5 등 고정 규칙)", BLUE),
    ("②  마스크 후보 선택", "후보 3개 중 무엇을 출력할지\n(0.25·KF + 0.75·예측 IoU)", ORANGE),
]
for i, (h, b, c) in enumerate(cards):
    y = 1.55 + i * 1.75
    box(s, 8.6, y, 4.13, 1.5, TINT, name=f"Decision card {i+1}")
    text(s, 8.9, y + 0.18, 3.6, 0.4, h, size=18, color=c, bold=True)
    text(s, 8.9, y + 0.65, 3.6, 0.8, b.split("\n"), size=14, color=INK, space=2)
text(s, 8.6, 5.15, 4.13, 0.9,
     [[("질문: ", {"bold": True, "color": NAVY}),
       ("이 규칙을 바꾸면 성능이 오르는가?", {})]], size=16)
text(s, 0.6, 6.3, 12.1, 0.6,
     "방법: Oracle(정답으로 고르기)로 상한 측정 → 규칙·학습으로 회복 시도 → 실패 진단   |   "
     "MOSE 150 · DAVIS 30 비디오, 원본 코드 무수정(출력 비트 동일 검증), 비디오 단위 paired 통계",
     size=12, color=MUTED)

# ---------------------------------------------------------------- 2. 상한
s = content_slide(
    "정답을 알고 고르면, 마스크 선택만으로 J&F +5점",
    "(50초) 먼저 상한입니다. 매 프레임 후보 3개 중 정답과 가장 겹치는 것을 고르게 하면, "
    "MOSE에서 J&F가 4.6에서 5.8점 오릅니다. 왼쪽 그림의 점 하나가 비디오 하나인데, 대각선 위가 좋아진 비디오입니다. "
    "150개 중 131개가 좋아지고 5개만 나빠졌습니다. 같은 방식으로 메모리 선택의 상한도 쟀는데 2.2에서 2.4점으로 "
    "절반 이하였습니다. 그래서 개선 여지가 큰 마스크 선택에 집중했습니다.")
image(s, AST / "fig12_oracle_panel.png", 0.8, 1.5, h=5.2, name="Mask oracle scatter",
      alt="비디오별 J&F: 기준 SAMURAI 대비 마스크 Oracle")
stat(s, 6.6, 1.55, 6.13, "+4.6 ~ +5.8", "마스크 Oracle의 J&F 향상 (MOSE)", color=ORANGE, name="Stat mask")
stat(s, 6.6, 3.2, 6.13, "131 / 150", "비디오가 좋아짐 (나빠진 비디오 5개, p < 0.001)", name="Stat videos")
stat(s, 6.6, 4.85, 6.13, "+2.2 ~ +2.4", "메모리 Oracle의 J&F 향상, 마스크의 절반 이하", color=BLUE, name="Stat memory")
text(s, 6.6, 6.45, 6.13, 0.4, "Oracle = 매 프레임 GT와 가장 잘 겹치는 후보를 고르는 상한",
     size=12, color=MUTED)

# ---------------------------------------------------------------- 3. 회복 실패
s = content_slide(
    "하지만 정답 없이 고르면 그 이득을 거의 되찾지 못했다",
    "(50초) 그럼 정답 없이 얼마나 되찾을 수 있을까요. 첫째, 두 점수의 가중치 알파를 프레임마다 최적으로 바꿔도 "
    "상한의 29%밖에 못 얻습니다. 둘째, 후보를 고르는 랭커를 MOSE와 DAVIS 학습 비디오 360개로 학습했습니다. "
    "학습 데이터 안에서는 격차의 46에서 55%를 회복했지만, 처음 보는 비디오에서는 3%로 떨어졌습니다. "
    "외형 특징을 추가해도 2.6%였고, 실제 J&F 변화도 통계적으로 유의하지 않았습니다. 외웠지 일반화하지 못한 것입니다.")
image(s, AST / "fig15_generalization_panel.png", 0.8, 1.5, h=5.2, name="Ranker generalization",
      alt="학습 데이터 안과 검증 비디오에서 랭커가 회복한 Oracle 격차 비율")
stat(s, 6.6, 1.55, 6.13, "29%", "프레임마다 최적 α를 써도 얻는 상한 몫", name="Stat alpha")
stat(s, 6.6, 3.2, 6.13, "46~55% → 3%", "학습 랭커: 학습 데이터 안 → 처음 보는 비디오", color=ORANGE, name="Stat ranker")
stat(s, 6.6, 4.85, 6.13, "−0.07 / +0.39", "실제 J&F 변화 (SAMURAI / SAM 2 기준), 모두 p > 0.25", name="Stat jf")
text(s, 6.6, 6.45, 6.13, 0.4, "메모리 쪽 규칙(게이트·임계값)도 +0.3점, 유의하지 않음",
     size=12, color=MUTED)

# ---------------------------------------------------------------- 4. 실패의 실체
s = content_slide(
    "왜? 결정적 순간에 ‘닮은 다른 개체’로 넘어간다",
    "(60초) 이득이 가장 큰 프레임을 실제로 다시 돌려 후보 3개를 그려 봤습니다. "
    "파란 테두리가 정답 후보, 주황 테두리가 모델이 고른 후보입니다. 첫 줄에서 모델은 따라가던 토끼 대신 옆의 다른 토끼를, "
    "아래 두 줄에서는 다른 판다를 골랐습니다. 중요한 건 점수입니다. 정답 후보의 예측 IoU는 0.000에서 0.001, "
    "모델이 고른 틀린 후보는 0.78에서 0.99입니다. 점수가 거의 확신하며 틀립니다. 통계로 보면 MOSE에서 "
    "큰 손해가 난 프레임의 43%가 이렇게 다른 물체를 고른 경우였습니다. 가중치나 순위 규칙을 바꿔서는 "
    "고칠 수 없는 문제입니다.")
_, w, h = image(s, FIG / "fig17_qualitative.png", 0, 1.45, h=5.15, name="Qualitative failures",
                alt="모델이 고른 후보와 GT 최선 후보 비교, 세 사례")
s.shapes[-1].left = Inches((SW - w) / 2)
text(s, 0.6, 6.72, 12.1, 0.5,
     [[("파랑", {"bold": True, "color": BLUE}), (" 정답 후보: 예측 IoU 0.000~0.001     ", {}),
       ("주황", {"bold": True, "color": ORANGE}), (" 모델 선택: 예측 IoU 0.78~0.99, 실제 IoU 0     ", {}),
       ("큰 손해 프레임의 43%가 이 유형", {"bold": True})]],
     size=14, align=PP_ALIGN.CENTER)

# ---------------------------------------------------------------- 5. 찾아낼 수 없음
s = content_slide(
    "그런 순간은 드물고, 미리 찾아낼 수도 없다",
    "(45초) 게다가 이런 순간은 드뭅니다. 왼쪽은 이득을 큰 프레임부터 누적한 그림인데, 상위 5% 프레임이 "
    "전체 이득의 66%를 차지합니다. 그럼 그 5%만 찾아서 바꾸면 되지 않을까요. 오른쪽은 그런 탐지기입니다. "
    "AUROC는 0.92로 좋아 보이지만, 양성이 3%밖에 안 되기 때문에, 틀렸다고 판정한 것 중 실제로 틀린 건 20%입니다. "
    "다섯 번 바꾸면 네 번은 멀쩡한 걸 망가뜨리는 셈입니다.")
image(s, FIG / "fig13_gain_concentration.png", 0.6, 1.5, h=3.95, name="Gain concentration",
      alt="마스크 Oracle 이득의 누적 분포")
image(s, FIG / "fig16_failure_detection.png", 6.6, 1.65, w=6.13, name="Failure detection",
      alt="실패 프레임 탐지기의 ROC와 PR 곡선")
for x, w, big, lab, c in [
        (0.6, 5.7, "상위 5% 프레임 = 이득의 66%", "선택이 실제로 중요한 프레임은 극소수", ORANGE),
        (6.6, 6.13, "AUROC 0.92, precision 20%", "양성 3%: 바꾸자고 한 5번 중 4번은 오탐", NAVY)]:
    box(s, x, 5.7, w, 1.15, TINT)
    text(s, x + 0.3, 5.8, w - 0.6, 0.5, big, size=20, color=c, bold=True)
    text(s, x + 0.3, 6.3, w - 0.6, 0.45, lab, size=14)

# ---------------------------------------------------------------- 6. 결론
s = prs.slides.add_slide(BLANK)
bg(s, NAVY)
PAGE[0] += 1
text(s, 0.6, 0.55, 12.1, 0.9, "병목은 선택 규칙이 아니라 ‘신호’다", size=34, color=WHITE, bold=True)
cols = [
    ("기회는 크다", ["마스크 Oracle +4.6~5.8 J&F", "150개 중 131개 비디오 개선", "메모리 Oracle +2.2~2.4"]),
    ("지금 점수로는 못 잡는다", ["정답 후보의 예측 IoU ≈ 0", "α 조정 29%, 학습 랭커 3%", "외형 특징 추가도 효과 없음"]),
    ("다음 단계", ["개체를 구별하는 신호", "(인스턴스 임베딩, 객체 포인터)", "닮은 개체를 hard negative로 IoU head 재학습"]),
]
for i, (h, items) in enumerate(cols):
    x = 0.6 + i * 4.13
    box(s, x, 1.9, 3.83, 2.95, RGBColor(0x22, 0x33, 0x55), name=f"Conclusion card {i+1}")
    text(s, x + 0.3, 2.15, 3.3, 0.5, h, size=20, color=ORANGE if i == 1 else WHITE, bold=True)
    text(s, x + 0.3, 2.85, 3.3, 1.9, items, size=16, color=ICE, space=10)
text(s, 0.6, 5.45, 12.1, 0.6,
     "기여: 두 결정 지점의 상한을 정량화하고, 실패가 ‘닮은 개체로의 전환’임을 규명",
     size=16, color=WHITE)
s.notes_slide.notes_text_frame.text = (
    "(40초) 정리하겠습니다. 마스크 선택에는 최대 5점 이상의 개선 여지가 분명히 있습니다. "
    "하지만 지금 모델이 주는 점수들은 닮은 다른 개체를 구별하지 못하기 때문에, 규칙을 바꾸든 학습을 하든 "
    "그 이득을 되찾지 못했습니다. 즉 병목은 고르는 방법이 아니라 고를 때 쓰는 신호입니다. "
    "다음 단계는 개체를 구별할 수 있는 신호를 넣거나, 닮은 개체를 어려운 음성 예제로 써서 IoU head를 다시 학습하는 것입니다. "
    "감사합니다.")

# ---------------------------------------------------------------- 예비 슬라이드
s = prs.slides.add_slide(BLANK)
bg(s, NAVY)
text(s, 0.9, 3.0, 11.5, 1.0, "예비 슬라이드", size=36, color=WHITE, bold=True)
text(s, 0.9, 3.9, 11.5, 0.6, "질의응답용 상세 결과", size=18, color=ICE)
PAGE[0] += 1

backup = [
    ("예비: 상한 대비 실제로 얻은 개선 전체 요약", "fig03_headroom_summary.png",
     "진한 색 = GT로 고른 상한, 연한 색 = GT 없이 실제로 얻은 개선. 객체 평균 J&F 기준이라 비디오 단위 수치와 조금 다름."),
    ("예비: 메모리 Oracle", "fig04_memory_oracle.png",
     "sam2 τ0.5 기준 +2.21점 (p < 0.001, 68개 개선 / 24개 악화). 이득의 상당 부분이 직전 프레임(q-1)에서 나옴."),
    ("예비: 메모리 선택 신호 분석 (Phase 0)", "fig06_phase0_signals.png",
     "예측 IoU는 나쁜 메모리 프레임을 거의 구별하지 못함. 최선 신호인 object score도 치명적 프레임의 34%만 잡음."),
    ("예비: object score 게이트 sweep", "fig07_objgate_sweep.png",
     "가장 좋은 게이트도 +0.48점 (p = 0.60). 오염 프레임은 줄지만 메모리가 오래된 프레임으로 채워져 상쇄됨."),
    ("예비: 적응형 α의 상한", "fig11_alpha_counterfactual.png",
     "프레임마다 최적 α를 골라도 MOSE Oracle 이득의 29%, DAVIS 45%. 가중치 조정만으로는 한계."),
    ("예비: IoU head 진단", "fig14_iou_head_diagnosis.png",
     "후보 간 차이가 0.3 이상이어도 예측 IoU 1위가 정답인 비율은 MOSE 67~68%, DAVIS 77%."),
    ("예비: 랭커 특징 중요도", "fig18_feature_importance.png",
     "예측 IoU 하나가 압도적(0.0046), 나머지 특징은 모두 0.0006 이하. 새로운 정보가 없음."),
]
for title, f, cap in backup:
    s = content_slide(title, cap)
    iw, ih = Image.open(FIG / f).size
    maxw, maxh = 12.1, 4.9
    w = min(maxw, maxh * iw / ih)
    h = w * ih / iw
    image(s, FIG / f, (SW - w) / 2, 1.45 + (maxh - h) / 2, w=w, name="Backup figure", alt=title)
    text(s, 0.6, 6.5, 12.1, 0.6, cap, size=14, color=INK)

prs.save(OUT)
print("saved", OUT)
