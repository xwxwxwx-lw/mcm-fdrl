"""Generate the weekly progress deck (8 slides, 16:9).

1 cover | 2 method overview | 3 system-model detail | 4 what got done
5 experiment setup | 6 result 1 | 7 result 2 | 8 next week
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
SCALE_FIG = ROOT / "figures" / "scale_experiment.png"
OUT = ROOT / "reports" / "MCM-FDRL_复现进展.pptx"

PRIMARY = RGBColor(0x1F, 0x38, 0x64)
ACCENT = RGBColor(0x2E, 0x74, 0xB5)
GRAY = RGBColor(0x59, 0x59, 0x59)
SOFT = RGBColor(0x7F, 0x7F, 0x7F)
LIGHT = RGBColor(0xF2, 0xF2, 0xF2)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "微软雅黑"


def textbox(slide, left, top, width, height, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.paragraphs[0].alignment = align
    return tf


def style_run(run, size, color=GRAY, bold=False):
    run.font.size = Pt(size)
    run.font.color.rgb = color
    run.font.bold = bold
    run.font.name = FONT


def add_header(slide, title, number):
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = PRIMARY
    bar.line.fill.background()

    tf = textbox(slide, 0.55, 0.16, 11.0, 0.65)
    run = tf.paragraphs[0].add_run()
    run.text = title
    style_run(run, 26, WHITE, bold=True)

    num = textbox(slide, 12.2, 0.25, 0.8, 0.5, align=PP_ALIGN.RIGHT)
    run = num.paragraphs[0].add_run()
    run.text = f"{number:02d}"
    style_run(run, 14, RGBColor(0xBD, 0xD7, 0xEE))


def add_bullets(slide, items, top=1.35, left=0.7, width=11.9, size=19, gap=10):
    tf = textbox(slide, left, top, width, 5.2)
    for index, (text, level, color) in enumerate(items):
        para = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        para.level = level
        prefix = "" if level == 0 else "　· "
        marker = "▪ " if level == 0 else ""
        run = para.add_run()
        run.text = prefix + marker + text
        style_run(run, size if level == 0 else size - 2, color)
        para.space_after = Pt(gap)
    return tf


def add_note(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def add_flow_box(slide, left, top, width, height, head, body):
    box = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    box.fill.solid()
    box.fill.fore_color.rgb = LIGHT
    box.line.color.rgb = ACCENT
    box.line.width = Pt(1.25)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.12)
    tf.margin_right = Inches(0.12)
    para = tf.paragraphs[0]
    para.alignment = PP_ALIGN.CENTER
    run = para.add_run()
    run.text = head
    style_run(run, 15, PRIMARY, bold=True)
    para.space_after = Pt(4)
    para = tf.add_paragraph()
    para.alignment = PP_ALIGN.CENTER
    run = para.add_run()
    run.text = body
    style_run(run, 11.5, GRAY)


def add_arrow(slide, left, top):
    arrow = slide.shapes.add_shape(
        MSO_SHAPE.RIGHT_ARROW, Inches(left), Inches(top), Inches(0.42), Inches(0.28)
    )
    arrow.fill.solid()
    arrow.fill.fore_color.rgb = ACCENT
    arrow.line.fill.background()


def build() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ---------------------------------------------------------------- slide 1
    slide = prs.slides.add_slide(blank)
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(13.333), Inches(2.6))
    band.fill.solid()
    band.fill.fore_color.rgb = PRIMARY
    band.line.fill.background()

    tf = textbox(slide, 0.9, 0.95, 11.5, 1.4)
    run = tf.paragraphs[0].add_run()
    run.text = "MCM-FDRL 论文复现进展"
    style_run(run, 42, WHITE, bold=True)

    sub = textbox(slide, 0.9, 2.95, 11.5, 0.6)
    run = sub.paragraphs[0].add_run()
    run.text = "Multi-Agent Collaboration for Vehicular Task Offloading Using Federated DRL · IEEE TMC 2025"
    style_run(run, 15, ACCENT)

    body = textbox(slide, 0.9, 3.9, 11.5, 2.0)
    for index, line in enumerate(
        [
            "环境、单机决策、联邦框架均已跑通，单机策略与穷举最优一致",
            "论文「联邦加速收敛」未复现：差距随车数收窄，但始终未追平",
            "已完成 4 / 8 / 12 车的规模实验，下一步改进聚合方式",
        ]
    ):
        para = body.paragraphs[0] if index == 0 else body.add_paragraph()
        run = para.add_run()
        run.text = "· " + line
        style_run(run, 17, GRAY)
        para.space_after = Pt(9)

    footer = textbox(slide, 0.9, 6.5, 11.5, 0.4)
    run = footer.paragraphs[0].add_run()
    run.text = "周报汇报  |  2026 年 12 月"
    style_run(run, 13, SOFT)
    add_note(slide, "开场先给三条结论，再展开。")

    # ---------------------------------------------------------------- slide 2
    slide = prs.slides.add_slide(blank)
    add_header(slide, "论文方法：一页看懂", 2)

    add_bullets(
        slide,
        [
            ("每辆车一个智能体，只依据本地信息决定「把多少任务、卸载到哪条边」", 0, GRAY),
            ("任务可按比例拆分并行执行（部分卸载），而不是全卸载或全本地", 0, GRAY),
            ("各车本地训练，中心定期用 FedAvg 聚合参数，只传参数不传数据", 0, GRAY),
        ],
        top=1.25,
        size=16,
        gap=8,
    )

    boxes = [
        ("局部状态", "18 维：算力、负载、\n网速、密度、当前方案"),
        ("DQN 打分", "给 6 个调整动作\n各输出一个 Q 值"),
        ("选择动作", "取 Q 最高的合法动作，\n任务量搬动 4%"),
        ("环境更新", "负载与时延重算，\n给出奖励"),
    ]
    left = 0.62
    for index, (head, body) in enumerate(boxes):
        add_flow_box(slide, left, 3.45, 2.75, 1.45, head, body)
        if index < len(boxes) - 1:
            add_arrow(slide, left + 2.82, 4.02)
        left += 3.2

    tf = textbox(slide, 0.62, 5.05, 12.1, 0.45, align=PP_ALIGN.CENTER)
    run = tf.paragraphs[0].add_run()
    run.text = "一个回合 25 步；奖励 = 这一步平均响应时间减少量"
    style_run(run, 14, GRAY)

    band2 = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.62), Inches(5.7), Inches(12.1), Inches(0.85)
    )
    band2.fill.solid()
    band2.fill.fore_color.rgb = PRIMARY
    band2.line.fill.background()
    tf = band2.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    run = tf.paragraphs[0].add_run()
    run.text = "每 10 个回合：各车把网络参数送到中心 → 取平均 → 发回覆盖本地模型（FedAvg）"
    style_run(run, 15, WHITE, bold=True)
    add_note(slide, "这一页把论文的方法压缩成一条链路：状态→打分→动作→环境→奖励，外面套一层参数聚合。")

    # ---------------------------------------------------------------- slide 3
    slide = prs.slides.add_slide(blank)
    add_header(slide, "系统模型：公式与实现要点", 3)

    tf = textbox(slide, 0.7, 1.25, 6.1, 3.9)
    lines = [
        ("传输速率", "rt = B · log₂(1 + P·d^(−α) / σ²)"),
        ("车辆排队 M/M/1", "t_v = 1 / (μ_v − w_v)"),
        ("基站排队 M/M/n", "t_e = C(n,ρ) / (nμ_e − w_e) + 1/μ_e"),
        ("系统指标", "T = (1/M) · Σ max(各份时延)"),
    ]
    for index, (head, formula) in enumerate(lines):
        para = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        run = para.add_run()
        run.text = head
        style_run(run, 13, ACCENT, bold=True)
        para.space_after = Pt(2)
        para = tf.add_paragraph()
        run = para.add_run()
        run.text = formula
        style_run(run, 16, PRIMARY, bold=True)
        para.space_after = Pt(12)

    tf = textbox(slide, 6.95, 1.25, 5.7, 4.9)
    items = [
        ("数值稳定", "ρ→1 时 1/(1−ρ) 发散，直接算会得到负数或 nan；改为对数域求解并做边界截断。"),
        ("量纲口径", "式(11) 的 o×t 量纲是任务数而非秒；本实现按比例加权，并保留原文直译开关。"),
        ("约束可行性", "按论文参数抽样会出现 μ_v < λ，全本地即违反 C3；改为拒绝采样，保证 ρ_v ≤ 0.95。"),
        ("工程实现", "一次动作只影响一辆车与一条边，队列状态增量更新；否则 80 车场景无法在可接受时间内训练。"),
    ]
    for index, (head, desc) in enumerate(items):
        para = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        run = para.add_run()
        run.text = "▪ " + head
        style_run(run, 15, PRIMARY, bold=True)
        para.space_after = Pt(2)
        para = tf.add_paragraph()
        run = para.add_run()
        run.text = desc
        style_run(run, 13.5, GRAY)
        para.space_after = Pt(11)
    band = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.7), Inches(6.05), Inches(11.9), Inches(0.8)
    )
    band.fill.solid()
    band.fill.fore_color.rgb = LIGHT
    band.line.fill.background()
    tf = band.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.paragraphs[0].alignment = PP_ALIGN.CENTER
    run = tf.paragraphs[0].add_run()
    run.text = "上述几点都不在论文里，但决定了算出来的数字是否可信——每一处都有对应的单元测试"
    style_run(run, 15, PRIMARY, bold=True)
    add_note(slide, "左边是四个核心式子，右边是论文没写、但实现时必须自己定的三个处理。")

    # ---------------------------------------------------------------- slide 4
    slide = prs.slides.add_slide(blank)
    add_header(slide, "这一周做了什么", 4)

    cards = [
        ("①", "系统模型", "通信、排队与计算三部分：传输速率、M/M/1 与 M/M/n 排队、Erlang-C 概率，均配套单元测试。"),
        ("②", "仿真环境", "区域内随机生成车辆与基站，每车连接最近的 3 条边；任务可按比例拆分，在本地与多条边并行执行。"),
        ("③", "算法与联邦", "每车一个 DQN 智能体，依据 18 维局部状态输出卸载动作；每 10 个回合用 FedAvg 聚合。"),
    ]
    for index, (mark, head, desc) in enumerate(cards):
        left = 0.6 + index * 4.12
        card = slide.shapes.add_shape(
            MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(1.5), Inches(3.9), Inches(3.6)
        )
        card.fill.solid()
        card.fill.fore_color.rgb = LIGHT
        card.line.fill.background()
        tf = card.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.TOP
        tf.margin_left = Inches(0.28)
        tf.margin_right = Inches(0.28)
        tf.margin_top = Inches(0.25)

        run = tf.paragraphs[0].add_run()
        run.text = mark
        style_run(run, 30, ACCENT, bold=True)
        tf.paragraphs[0].space_after = Pt(4)

        para = tf.add_paragraph()
        run = para.add_run()
        run.text = head
        style_run(run, 19, PRIMARY, bold=True)
        para.space_after = Pt(12)

        para = tf.add_paragraph()
        run = para.add_run()
        run.text = desc
        style_run(run, 14, GRAY)
        para.line_spacing = 1.35

    summary = textbox(slide, 0.6, 5.5, 12.1, 0.6, align=PP_ALIGN.CENTER)
    run = summary.paragraphs[0].add_run()
    run.text = "2130 行 Python 代码    ｜    77 项自动测试全部通过    ｜    7 次提交"
    style_run(run, 17, PRIMARY, bold=True)
    add_note(slide, "三块工作：系统模型、仿真环境、算法与联邦。每块都有单元测试。")

    # ---------------------------------------------------------------- slide 5
    slide = prs.slides.add_slide(blank)
    add_header(slide, "实验设置", 5)

    rows = [
        ("项目", "取值"),
        ("区域 / 车辆 / 基站", "1000² / 1500² / 2000² m²，18~22/4、43~47/9、78~82/16"),
        ("每车连接边数", "3（取最近的三条）"),
        ("任务到达率 λ", "0.7 个/秒，泊松到达"),
        ("任务大小 / 计算密度", "10~20 Mbit；100 周期/bit"),
        ("算力", "车辆 1~2 GHz；基站 4 核，每核 2.5~5 GHz"),
        ("信道", "30 dBm，α=4，B=1 MHz，σ²=−100 dBm"),
        ("训练", "25 步/回合；每 10 回合 FedAvg；阈值 τ=0.03"),
        ("网络结构", "18 → 128 → 128 → 6，ReLU，Adam，lr=5e-4"),
    ]
    table = slide.shapes.add_table(
        len(rows), 2, Inches(0.75), Inches(1.3), Inches(11.8), Inches(4.9)
    ).table
    table.columns[0].width = Inches(3.3)
    table.columns[1].width = Inches(8.5)
    for r, (key, value) in enumerate(rows):
        for c, text in enumerate((key, value)):
            cell = table.cell(r, c)
            cell.text = text
            para = cell.text_frame.paragraphs[0]
            style_run(para.runs[0], 13, WHITE if r == 0 else GRAY, bold=(r == 0))
            cell.fill.solid()
            cell.fill.fore_color.rgb = PRIMARY if r == 0 else (WHITE if r % 2 else LIGHT)
    add_note(slide, "这是论文 V-A 节的设置，除了数据集换成随机撒点，其余照抄。")

    # ---------------------------------------------------------------- slide 6
    slide = prs.slides.add_slide(blank)
    add_header(slide, "结果一：单机决策已达到理论最优", 6)

    table = slide.shapes.add_table(4, 3, Inches(0.9), Inches(1.5), Inches(11.5), Inches(2.3)).table
    table.columns[0].width = Inches(3.3)
    table.columns[1].width = Inches(3.0)
    table.columns[2].width = Inches(5.2)
    data = [
        ("做法", "平均响应时间", "说明"),
        ("全部本地执行", "3.71 s", "基线，任务一个都不卸载"),
        ("穷举所有可能", "1.33 s", "17576 种分配方案全部算一遍"),
        ("神经网络策略", "1.33 s", "与理论最优的差距 0.00%"),
    ]
    for r, row in enumerate(data):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = value
            para = cell.text_frame.paragraphs[0]
            style_run(para.runs[0], 15, WHITE if r == 0 else GRAY, bold=(r == 0))
            cell.fill.solid()
            cell.fill.fore_color.rgb = PRIMARY if r == 0 else (WHITE if r % 2 else LIGHT)

    tf = textbox(slide, 0.9, 4.2, 11.6, 2.5)
    for index, line in enumerate(
        [
            "场景：3 辆车、1 个基站，每车 26 种卸载比例，共 17576 种组合",
            "策略在第 200 轮训练后收敛，之后保持稳定",
            "对照：贪心策略在 20 车 4 基站场景把 T 从 4.83 s 降到 0.80 s（−83%）",
        ]
    ):
        para = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        run = para.add_run()
        run.text = "· " + line
        style_run(run, 16, GRAY)
        para.space_after = Pt(9)
    add_note(slide, "关键：如果公式或奖励写错，不可能刚好打到穷举最优。")

    # ---------------------------------------------------------------- slide 7
    slide = prs.slides.add_slide(blank)
    add_header(slide, "结果二：联邦「加速收敛」没有复现", 7)

    if SCALE_FIG.is_file():
        slide.shapes.add_picture(str(SCALE_FIG), Inches(0.65), Inches(1.5), width=Inches(6.8))

    tf = textbox(slide, 7.75, 1.4, 5.0, 5.0)
    lines = [
        ("论文 Fig.8：用了联邦应该收敛得更快", True, ACCENT),
        ("实际：联邦一直更差，而且越训越差（4 车 1.76 → 2.27 s）", False, GRAY),
        ("差距随车数收窄，但没追平：4/8/12 车 → +214% / +168% / +152%", False, GRAY),
        ("4 车：0.61 对 0.54 s；12 车：1.63 对 0.64 s", False, PRIMARY),
        ("判断：不只是车太少，把多个模型直接平均本身在破坏策略", False, GRAY),
    ]
    for index, (text, bold, color) in enumerate(lines):
        para = tf.paragraphs[0] if index == 0 else tf.add_paragraph()
        run = para.add_run()
        run.text = "▪ " + text
        style_run(run, 14.5, color, bold=bold)
        para.space_after = Pt(10)
    add_note(slide, "如实汇报：规模实验显示差距随车数收窄但远未追平，且联邦越训越差。")

    # ---------------------------------------------------------------- slide 8
    slide = prs.slides.add_slide(blank)
    add_header(slide, "下周计划", 8)

    items = [
        ("1", "改进聚合方式", "降低聚合后的学习率、或只合并部分层，目标是不再越训越差"),
        ("2", "补齐六个对比方法", "随机、贪心、PSO-GA、集中式 DQN、两个二值卸载版本"),
        ("3", "跑 15 个场景", "三种区域规模，复现论文的 Fig.5~7 和对比表"),
        ("4", "风险", "论文两个数据集链接已失效，暂用区域内随机撒点替代"),
    ]
    for index, (num, head, desc) in enumerate(items):
        top = 1.3 + index * 1.25
        circle = slide.shapes.add_shape(
            MSO_SHAPE.OVAL, Inches(0.85), Inches(top + 0.12), Inches(0.5), Inches(0.5)
        )
        circle.fill.solid()
        circle.fill.fore_color.rgb = ACCENT
        circle.line.fill.background()
        tf = circle.text_frame
        tf.paragraphs[0].alignment = PP_ALIGN.CENTER
        run = tf.paragraphs[0].add_run()
        run.text = num
        style_run(run, 16, WHITE, bold=True)

        tf = textbox(slide, 1.55, top, 10.9, 1.0)
        para = tf.paragraphs[0]
        run = para.add_run()
        run.text = head + "　"
        style_run(run, 18, PRIMARY, bold=True)
        run = para.add_run()
        run.text = desc
        style_run(run, 15, GRAY)
    add_note(slide, "规模实验已完成，不再列入计划；重点是改进聚合方式和补基线。")

    OUT.parent.mkdir(exist_ok=True)
    prs.save(OUT)
    return OUT


if __name__ == "__main__":
    path = build()
    print(f"saved {path}")
