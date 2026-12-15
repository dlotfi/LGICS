"""Render Step 05 tables and original CLEVR inputs as PNGs and a static gallery."""

from functools import lru_cache
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter

from data_preparation.prepare_clevr import load_png, require
from evaluation.evaluate_cosine_baseline import write_csv
from evaluation.evaluate_instruction_switching import BANKS, CONDITIONS, SWITCHES, TRANSITIONS
from feature_extraction.extract_cluster_clip_features import crops
from visualization.step04_qualitative import edge_segments

INK, MUTED, PAPER = "#14263a", "#44576a", "#f2f6fa"
NEUTRAL = "#9ca2a8"
COSINE = "#4da7ff"
CLASSES = {"tp": "#2cde77", "fp": "#ff5b56", "fn": "#ffbf45", "tn": NEUTRAL, "ambiguous": "#bc88ee"}
DISPLAY = ("Deselect", "Select", "Retain", "Reject")
SCALE = 2


@lru_cache
def font(size):
    return ImageFont.load_default(size=size)


def percent(value):
    return "Undefined" if value is None else f"{100 * value:.1f}%"


def resize(image, size):
    return image.resize(size, Image.Resampling.NEAREST)


def stroke_mask(image, mask, scale, color, width=2):
    draw = ImageDraw.Draw(image)
    for segment in edge_segments(mask):
        draw.line(tuple(c * scale for c in segment), fill=color, width=width)


def rgb_canvas(rgb, scale):
    return resize(Image.fromarray(rgb), (rgb.shape[1] * scale, rgb.shape[0] * scale))


def reference_image(rgb, mask, scale=SCALE):
    image = rgb_canvas(rgb, scale)
    stroke_mask(image, mask, scale, "#152538", 3)
    stroke_mask(image, mask, scale, "#a9f6fc", 1)
    return image


class ClusterContours:
    def __init__(self, rgb, labels):
        self.rgb = np.asarray(rgb_canvas(rgb, SCALE))
        self.ids = labels.repeat(SCALE, axis=0).repeat(SCALE, axis=1) - 1
        # A stroke sits on its own side of a shared edge, so adjacent statuses
        # remain visible. The filters also trace holes and disconnected regions.
        scaled = self.ids.astype(np.int32)
        self.neutral_edge = self.inner_edge(scaled, 1)
        self.color_edge = self.inner_edge(scaled, 3)
        self.outline_edge = self.inner_edge(scaled, 4)

    @staticmethod
    def inner_edge(labels, width):
        size = 2 * width + 1
        lower = minimum_filter(labels, size=size, mode="constant", cval=-1)
        upper = maximum_filter(labels, size=size, mode="constant", cval=-1)
        return lower != upper

    def draw(self, colors):
        palette = np.asarray([ImageColor.getrgb(color) for color in colors], dtype=np.uint8)
        highlighted = np.asarray([color != NEUTRAL for color in colors])[self.ids]
        colored_edge = (highlighted & self.color_edge) | (~highlighted & self.neutral_edge)
        image = self.rgb.copy()
        image[highlighted & self.outline_edge] = ImageColor.getrgb("#24292e")
        image[colored_edge] = palette[self.ids[colored_edge]]
        return Image.fromarray(image)


def label_positions(labels):
    n = int(labels.max())
    anchors = {}
    positions = {}
    height, width = (side * SCALE for side in labels.shape)
    order = np.argsort(np.bincount(labels.ravel())[1:]) + 1
    for cid in order:
        distances = distance_transform_edt(np.pad(labels == cid, 1))[1:-1, 1:-1]
        y, x = np.unravel_index(distances.argmax(), labels.shape)
        anchors[int(cid)] = (int(x), int(y))
        tx, ty = int(x * SCALE), int(y * SCALE)
        # Move colliding labels to a nearby callout and keep the original anchor visible.
        offsets = [(0, 0)] + [(dx * r, dy * r) for r in (18, 30, 44, 60, 84)
                              for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, -1))]
        for ox, oy in offsets:
            lx, ly = tx + ox, ty + oy
            if (12 <= lx < width - 12 and 9 <= ly < height - 9
                    and all(abs(lx - px) >= 22 or abs(ly - py) >= 17 for px, py in positions.values())):
                break
        else:
            free = ((x, y) for x in range(12, width - 12, 12) for y in range(9, height - 9, 9)
                    if all(abs(x - px) >= 22 or abs(y - py) >= 17 for px, py in positions.values()))
            lx, ly = min(free, key=lambda point: (point[0] - tx) ** 2 + (point[1] - ty) ** 2)
        positions[int(cid)] = (lx, ly)
    require(len(anchors) == n, "A cluster is missing its label position")
    return anchors, positions


def draw_ids(image, anchors, positions):
    draw = ImageDraw.Draw(image)
    for cid, (x, y) in anchors.items():
        tx, ty = x * SCALE, y * SCALE
        lx, ly = positions[cid]
        if (lx, ly) != (tx, ty):
            draw.line((tx, ty, lx, ly), fill="white", width=1)
            draw.ellipse((tx - 2, ty - 2, tx + 2, ty + 2), fill="white")
    for cid, (lx, ly) in positions.items():
        draw.rounded_rectangle((lx - 10, ly - 8, lx + 10, ly + 8), 3, fill="#282b2e", outline="#eee")
        draw.text((lx, ly), str(cid), font=font(13), anchor="mm", fill="white")
    return image


def titled_grid(path, title, rows, footer="", tile_scale=1):
    width, height = rows[0][0][1].size
    width, height = round(width * tile_scale), round(height * tile_scale)
    gap, head, label = 14, 53, 32
    cols = max(map(len, rows))
    image = Image.new("RGB", (gap + cols * (width + gap), head + len(rows) * (height + label + gap) + 32), PAPER)
    draw = ImageDraw.Draw(image)
    draw.text((gap, 13), title, font=font(24), fill=INK)
    for r, row in enumerate(rows):
        for c, (caption, tile) in enumerate(row):
            x, y = gap + c * (width + gap), head + r * (height + label + gap)
            draw.text((x, y), caption, font=font(16), fill=INK)
            image.paste(resize(tile, (width, height)), (x, y + label))
    draw.text((gap, image.height - 30), footer, font=font(14), fill=MUTED)
    image.save(path, compress_level=3)
    return image


def crop_sheet(path, pid, candidate_crops):
    size, gap, text_height, columns = 112, 14, 26, 7
    rows = (len(candidate_crops) + columns - 1) // columns
    image = Image.new("RGB", (gap + columns * (size + gap), 66 + rows * (size + gap + text_height)), PAPER)
    draw = ImageDraw.Draw(image)
    draw.text((gap, 10), f"{pid}  |  Masked crops supplied to CLIP", font=font(24), fill=INK)
    draw.text((gap, 42), "Gray fill and square padding match Step 04. Cluster metadata is in the pair report.",
              font=font(15), fill=MUTED)
    for i, (name, crop) in enumerate(candidate_crops):
        x = gap + i % columns * (size + gap)
        y = 66 + i // columns * (size + gap + text_height)
        image.paste(resize(crop, (size, size)), (x, y))
        draw.text((x, y + size + 5), name, font=font(16), fill=INK)
    image.save(path, compress_level=3)


def mask_image(mask):
    return rgb_canvas(np.repeat((mask.astype(np.uint8) * 255)[:, :, None], 3, axis=2), SCALE)


def pair_figures(folder, pair, labels, masks, truths, rows):
    pid = pair["pair_id"]
    rgb = load_png(Path(pair["target_image"]), "RGB")
    reference = reference_image(load_png(Path(pair["reference_image"]), "RGB"),
                                load_png(Path(pair["reference_mask"]), "L") > 0)
    target = rgb_canvas(rgb, SCALE)
    anchors, positions = label_positions(labels)
    contours = ClusterContours(rgb, labels)
    numbered = contours.draw([NEUTRAL] * int(labels.max()))
    for truth, color in zip(truths.values(), ("#ffffff", "#87eaff", "#f6baff"), strict=True):
        stroke_mask(numbered, truth, SCALE, color, 1)
    draw_ids(numbered, anchors, positions)
    titled_grid(folder / "partition.png", f"{pid}  |  Fixed candidate partition",
                [[("Annotated reference", reference), ("Original target", target), ("Numbered clusters", numbered)]],
                "Gray contours mark cluster boundaries. Ground-truth contours use white for color, cyan for shape and pink for material.")
    scores = {(r["criterion"], r["conditioning"]): r for r in rows[1] if r["scheme"] == "majority"}
    pixels = {(r["criterion"], r["conditioning"]): r for r in rows[3]}
    diagnostics = rows[0]
    cosine = contours.draw([COSINE if r["selected_none"] else NEUTRAL for r in diagnostics])
    selected_tiles = [("Cosine selection", draw_ids(cosine, anchors, positions))]
    for bank in CONDITIONS:
        colors = [CLASSES[r[f"class_{bank}_{bank}_majority"]] for r in diagnostics]
        selected_tiles.append((f"{bank.title()} selection", draw_ids(contours.draw(colors), anchors, positions)))
    titled_grid(folder / "predictions.png", f"{pid}  |  Four frozen predictions", [
        selected_tiles,
        [(f"{bank.title()} binary mask", mask_image(masks[:, :, j])) for j, bank in enumerate(BANKS)],
    ], "Blue marks cosine selections. Conditioned contours use green for true positives, red for false positives, "
       "amber for false negatives and gray for true negatives. Gray also marks clusters rejected by cosine.")
    own_overlays = []
    for criterion in CONDITIONS:
        truth = truths[criterion]
        relevant = [CLASSES["tp"] if r[f"relevance_{criterion}_majority"] else NEUTRAL for r in diagnostics]
        truth_row = [("Ground-truth mask", mask_image(truth)),
                     ("Relevant clusters in green", draw_ids(contours.draw(relevant), anchors, positions))]
        overlay_row = []
        for bank in BANKS:
            colors = [CLASSES[r[f"class_{criterion}_{bank}_majority"]] for r in diagnostics]
            tile = contours.draw(colors)
            stroke_mask(tile, truth, SCALE, "#ffffff", 1)
            iou = percent(pixels[criterion, bank]["iou"])
            f1 = percent(scores[criterion, bank]["f1"])
            caption = f"{bank.title()}   IoU {iou}   F1 {f1}"
            overlay_row.append((caption, draw_ids(tile, anchors, positions)))
            if criterion == bank:
                own_overlays.append(overlay_row[-1])
        titled_grid(folder / f"{criterion}.png", f"{pid}  |  {criterion.title()} ground truth and selection errors",
                    [truth_row, overlay_row],
                    "Selection contours use green for true positives, red for false positives, amber for false negatives and gray for true negatives. "
                    "White marks ground truth. Aggregate cluster F1 excludes episodes with no eligible positives.")
    preview_row = [(f"{pid} {label}", tile) for label, tile in zip(
        ("reference", "target", "candidate partition"), (reference, target, numbered), strict=True)]
    return [*preview_row, selected_tiles[0], *own_overlays], anchors


def html_table(headers, rows):
    return ("<table><thead><tr>" + "".join(f"<th>{escape(str(h))}</th>" for h in headers) +
            "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) +
                                             "</tr>" for row in rows) + "</tbody></table>")


def page(path, title, body):
    style = ("body{font-family:system-ui;margin:2rem;color:#14263a} a{color:#175882} "
             "table{border-collapse:collapse;font-variant-numeric:tabular-nums} "
             "th,td{text-align:left;padding:.35rem .65rem;border-bottom:1px solid #d5dfe8} "
             "th{background:#edf3f7} img{max-width:100%;height:auto} h2{margin-top:2rem}")
    path.write_text(f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{escape(title)}</title>'
                    f'<style>{style}</style><main><h1>{escape(title)}</h1>{body}</main></html>\n', encoding="utf-8")


def pair_html(folder, pid, diagnostics, figure_files):
    body = '<p><a href="../index.html">All pairs</a> · <a href="clusters.csv">Exact cluster metadata and transitions</a></p>'
    for title, filename in figure_files:
        body += f'<h2>{title}</h2><a href="{filename}"><img src="{filename}" alt="{title}"></a>'
    for bank in BANKS:
        sorted_rows = sorted(diagnostics, key=lambda row: row[f"rank_{bank}"])
        rows = [(r[f"rank_{bank}"], r["cluster_id"], f'{r[f"score_{bank}"]:.10f}',
                 "Accepted" if r[f"selected_{bank}"] else "Rejected",
                 *[f'{percent(r[f"purity_{c}"])} / {"yes" if r[f"relevance_{c}_majority"] else "no"}'
                   for c in CONDITIONS]) for r in sorted_rows]
        body += f"<h2>{bank.title()} ranking</h2>" + html_table(
            ("Rank", "Original ID", "Raw score", "Selection", "Color purity / relevant",
             "Shape purity / relevant", "Material purity / relevant"), rows)
    transitions = [(r["cluster_id"], *[f'{r[f"expected_{a}_to_{b}_majority"]} / {r[f"observed_{a}_to_{b}_clay"]}'
                                        for a, b in SWITCHES]) for r in diagnostics]
    body += "<h2>Expected / observed CLAY transitions</h2>" + html_table(
        ("Original ID", *(f"{a} → {b}" for a, b in SWITCHES)), transitions)
    page(folder / "index.html", pid, body)


def pair_metrics(rows):
    correct_cluster = [r for r in rows[1] if r["scheme"] == "majority" and r["conditioning"] == r["criterion"]]
    correct_pixel = [r for r in rows[3] if r["conditioning"] == r["criterion"]]
    switches = [r for r in rows[2] if r["scheme"] == "majority" and r["method"] == "clay"]
    ap = [r["ap"] for r in correct_cluster if r["ap"] is not None]
    f1 = [r["f1"] for r in correct_cluster if r["positive"]]
    change = [r[f"{d}_f1"] for r in switches for d in ("addition", "removal") if r[f"{d}_f1"] is not None]
    def average(values):
        return float(np.mean(values)) if values else None
    return {"ap": average(ap), "f1": average(f1), "change_f1": average(change),
            "iou": average([r["iou"] for r in correct_pixel])}


def examples(metrics):
    eligible = {pid: values["change_f1"] for pid, values in metrics.items() if values["change_f1"] is not None}
    median = float(np.median(list(eligible.values()))) if eligible else None
    picks = {}
    if "pair_021" in metrics:
        picks["research_note"] = "pair_021"
    if eligible:
        for role, key in (("median", lambda pid: (abs(eligible[pid] - median), pid)),
                          ("lowest", lambda pid: (eligible[pid], pid))):
            available = set(eligible) - set(picks.values())
            if available:
                picks[role] = min(available, key=key)
    return picks, len(metrics) - len(eligible)


def cases_for_examples(picks, inputs):
    correct, failure = None, None
    for pid in picks.values():
        diagnostics = inputs[pid][4][0]
        for a, b in SWITCHES:
            for row in diagnostics:
                expected = row[f"expected_{a}_to_{b}_majority"]
                observed = row[f"observed_{a}_to_{b}_clay"]
                if expected not in ("select", "deselect"):
                    continue
                case = {"pair_id": pid, "cluster_id": row["cluster_id"], "from": a, "to": b,
                        "expected": expected, "observed": observed,
                        "purities": [row[f"purity_{k}"] for k in (a, b)],
                        "ranks": [row[f"rank_{k}"] for k in (a, b)],
                        "selected": [row[f"selected_{k}"] for k in (a, b)]}
                if expected == observed and correct is None:
                    correct = case
                elif expected != observed and failure is None:
                    failure = case
    return {"correct": correct, "failure": failure}


def render_preview(output, preview_rows):
    if not preview_rows:
        folder = min((output / "qualitative").glob("pair_*"))
        with Image.open(folder / "partition.png") as image:
            image.save(output / "preview.png")
        return
    titled_grid(output / "preview.png", "CLEVR instruction switching  |  Fixed candidate clusters", preview_rows,
                "Blue marks cosine selections. Green marks true positives, red false positives, amber false negatives and gray true negatives.",
                tile_scale=0.55)


def render_gallery(output, source, index, gallery_inputs):
    gallery = output / "qualitative"
    gallery.mkdir(exist_ok=True)
    inputs = {item[0]["pair_id"]: item for item in gallery_inputs}
    metrics = {pid: pair_metrics(data[4]) for pid, data in inputs.items()}
    picks, undefined = examples(metrics)
    cases = cases_for_examples(picks, inputs)
    cards, preview_rows = [], {}
    crop_ledger = []
    figure_files = [("Fixed partition", "partition.png"), ("Candidate crops", "crops.png"),
                    ("Frozen selections and masks", "predictions.png"),
                    *((f"{c.title()} selection diagnostics", f"{c}.png") for c in CONDITIONS)]
    for pid, (pair, labels, masks, truths, rows) in inputs.items():
        folder = gallery / pid
        folder.mkdir(exist_ok=True)
        preview_row, anchors = pair_figures(folder, pair, labels, masks, truths, rows)
        candidate_crops = []
        for position, ((role, scene, cid), crop) in enumerate(crops([pair], source, index), 1):
            candidate_crops.append(("Reference" if role == "reference" else f"Cluster {cid}", crop))
            if role == "cluster":
                x, y = anchors[cid]
                require(labels[y, x] == cid, f"Label anchor outside its cluster for {pid}/{cid}")
                crop_ledger.append({"pair_id": pid, "target_scene_id": scene, "cluster_id": cid,
                                    "sheet_position": position, "crop_width": crop.width, "crop_height": crop.height,
                                    "label_x": x, "label_y": y, "crop_sheet": f"{pid}/crops.png"})
        require(len(candidate_crops) == len(rows[0]) + 1, f"Missing crops for {pid}")
        crop_sheet(folder / "crops.png", pid, candidate_crops)
        write_csv(folder / "clusters.csv", rows[0])
        pair_html(folder, pid, rows[0], figure_files)
        links = [("Report", "index.html"), ("Partition", "partition.png"), ("Crops", "crops.png"),
                 ("Selections", "predictions.png"), ("Color", "color.png"), ("Shape", "shape.png"),
                 ("Material", "material.png")]
        link_text = " · ".join(f'<a href="{pid}/{file}">{label}</a>' for label, file in links)
        vals = " · ".join(f"{k.upper() if k != 'change_f1' else 'Change F1'} {percent(v)}" for k, v in metrics[pid].items())
        cards.append(f"<li><strong>{pid}</strong> · {vals}<br>{link_text}</li>")
        if pid in picks.values():
            preview_rows[pid] = preview_row

    render_preview(output, [preview_rows[pid] for pid in picks.values()])
    write_csv(gallery / "crop_index.csv", crop_ledger)
    featured = "".join(f'<li>{role.replace("_", " ").title()} · <a href="{pid}/index.html">{pid}</a></li>'
                       for role, pid in picks.items())
    page(gallery / "index.html", "CLEVR instruction-switching gallery",
         f'<p>{len(inputs)} evaluation pairs. Metrics use the majority overlap scheme.</p>'
         f'<h2>Compact examples</h2><ul>{featured}</ul><h2>All pairs</h2><ul>{"".join(cards)}</ul>')
    return {"examples": picks, "undefined_pair_change_f1": undefined, "verified_switch_examples": cases,
            "gallery_pairs": len(cards), "gallery_candidate_crops": len(crop_ledger), "pair_metrics": metrics}


def heatmap(path, title, values, numerators, rows, cols, note):
    w, h, left, top = 143, 63, 117, 80
    image = Image.new("RGB", (left + w * len(cols) + 16, top + h * len(rows) + 53), PAPER)
    draw = ImageDraw.Draw(image)
    draw.text((15, 11), title, font=font(22), fill=INK)
    draw.text((15, 42), note, font=font(13), fill=MUTED)
    low = np.array([224, 239, 247])
    high = np.array([19, 83, 132])
    for j, label in enumerate(cols):
        draw.text((left + (j + 0.5) * w, top - 13), label, anchor="mm", font=font(15), fill=INK)
    for i, label in enumerate(rows):
        draw.text((14, top + (i + 0.5) * h), label, anchor="lm", font=font(15), fill=INK)
        for j, value in enumerate(values[i]):
            x, y = left + j * w, top + i * h
            color = "#dfe3e8" if value is None else tuple((low + value / 100 * (high - low)).astype(int))
            draw.rectangle((x, y, x + w - 3, y + h - 3), fill=color)
            ink = "white" if value is not None and value > 62 else INK
            text = "Undefined" if value is None else f"{value:.2f}%"
            draw.text((x + w / 2, y + 23), text, anchor="mm", font=font(19), fill=ink)
            draw.text((x + w / 2, y + 44), numerators[i][j], anchor="mm", font=font(13), fill=ink)
    image.save(path, compress_level=3)


def render_heatmaps(output, summary):
    folder = output / "heatmaps"
    folder.mkdir(exist_ok=True)
    cluster = summary["cluster"]["majority"]["matrix"]
    pixel = summary["pixel"]["matrix"]
    for scope, matrix, metrics in (("cluster", cluster, ("ap", "f1")), ("pixel", pixel, ("pixel_ap", "iou", "dice"))):
        for metric in metrics:
            rows = [[matrix[c][b][metric] for b in BANKS] for c in CONDITIONS]
            values = [[100 * v["mean"] if v["mean"] is not None else None for v in row] for row in rows]
            counts = [[f'n = {v["valid"]}' for v in row] for row in rows]
            heatmap(folder / f"{scope}_{metric}.png", f"{scope.title()} {metric.replace('pixel_', '').upper()} by conditioning",
                    values, counts, tuple(c.title() for c in CONDITIONS), tuple(b.title() for b in BANKS),
                    "Rows: intended criterion   Columns: applied conditioning   Units: percent")
    for method in ("clay", "none"):
        data = summary["switch"]["majority"]["overall"][method]["transition"]
        heatmap(folder / f"transition_{method}.png", f"{'CLAY' if method == 'clay' else 'Cosine'} cluster transitions",
                data["row_percentages"], [[f"n = {v}" for v in row] for row in data["counts"]], DISPLAY, DISPLAY,
                "Rows: expected transition   Columns: observed transition   Units: row percent")
