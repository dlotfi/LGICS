"""Retrospective Step 04 visualizations; reads saved masks and never runs models."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'datasets/CLEVR/pilot'
RESULT = ROOT / 'results/conditional_segmentation'
EVAL = RESULT / 'evaluation'
OUT = RESULT / 'qualitative'
CONDITIONS = ('color', 'shape', 'material')
METHODS = ('cosine', 'clay')
FONT = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
PALETTE = np.random.default_rng(4).integers(35, 241, (65536, 3), dtype=np.uint8)


def font(size):
    return ImageFont.truetype(FONT, size)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def read_csv(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def image(path, mode='L'):
    with Image.open(path) as im:
        return np.array(im.convert(mode))


def mask(path):
    a = image(path)
    assert np.isin(a, [0, 1, 255]).all(), path
    return a > 0


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def edge_segments(mask_array):
    """Pixel-grid boundaries, including outer edges and holes, without changing masks."""
    m = np.pad(mask_array, 1)
    h = m[1:, 1:-1] != m[:-1, 1:-1]
    v = m[1:-1, 1:] != m[1:-1, :-1]
    segments = []
    for y, row in enumerate(h):
        x = np.flatnonzero(np.diff(np.r_[False, row, False].astype(np.int8)))
        segments.extend((int(a), y, int(b), y) for a, b in zip(x[::2], x[1::2]))
    for x, col in enumerate(v.T):
        y = np.flatnonzero(np.diff(np.r_[False, col, False].astype(np.int8)))
        segments.extend((x, int(a), x, int(b)) for a, b in zip(y[::2], y[1::2]))
    return segments


def outlined(rgb, m, scale=1):
    im = Image.fromarray(rgb).resize((rgb.shape[1]*scale, rgb.shape[0]*scale), Image.Resampling.NEAREST)
    segments = edge_segments(m)
    d = ImageDraw.Draw(im)
    for color, width in [('black', 3*scale), ('white', scale)]:
        for seg in segments:
            d.line(tuple(c*scale for c in seg), fill=color, width=width)
    return im


def oracle(labels, truth, saved):
    n = int(labels.max()) + 1
    area = np.bincount(labels.ravel(), minlength=n)
    tp = np.bincount(labels[truth], minlength=n)
    ids = np.flatnonzero(area)
    order = ids[np.argsort(-(tp[ids] / area[ids]), kind='stable')]
    ctp = np.cumsum(tp[order]); ca = np.cumsum(area[order])
    vals = ctp / (truth.sum() + ca - ctp)
    i = int(np.argmax(vals)); result = np.isin(labels, order[:i+1])
    assert abs(float(vals[i]) - float(saved)) < 1e-12
    assert abs((result & truth).sum() / (result | truth).sum() - float(saved)) < 1e-12
    return result


def describe(pred, truth, instances, positives, candidates):
    tp = int((pred & truth).sum()); fp = int((pred & ~truth).sum()); fn = int((~pred & truth).sum())
    gt = int(truth.sum()); area = int(pred.sum()); assert gt
    nonmatching = np.isin(instances, [i for i in candidates if i not in positives])
    bg = instances == 0
    non = int((pred & nonmatching).sum()); background = int((pred & bg).sum())
    assert non + background == fp
    coverage = {i: float((pred & (instances == i)).sum() / (instances == i).sum()) for i in candidates}
    match = [coverage[i] for i in candidates if i in positives]
    wrong = [coverage[i] for i in candidates if i not in positives]
    assert match and wrong
    return dict(tp=tp, fp=fp, fn=fn, predicted_area=area, ground_truth_area=gt,
                precision=tp/area if area else None, recall=tp/gt, fp_gt=fp/gt,
                nonmatching_pixels=non, background_pixels=background,
                nonmatching_pred=non/area if area else None, background_pred=background/area if area else None,
                nonmatching_gt=non/gt, background_gt=background/gt,
                matching_coverage_mean=float(np.mean(match)), matching_coverage_min=min(match),
                nonmatching_coverage_mean=float(np.mean(wrong)), nonmatching_coverage_max=max(wrong),
                matching_coverage_ge50=float(np.mean(np.array(match)>=.5)),
                nonmatching_coverage_ge50=float(np.mean(np.array(wrong)>=.5),),
                object_coverage=json.dumps(coverage, sort_keys=True))


def fmt(v, digits=3):
    return 'undefined' if v is None or v == '' else f'{float(v):.{digits}f}'


def main():
    pairs = sorted(read_jsonl(RESULT / 'evaluation_inference.jsonl'), key=lambda p:p['pair_id'])
    episodes = {e['episode_id']:e for e in read_jsonl(DATA / 'episodes.jsonl')}
    scenes = {s['scene_id']:s for s in read_jsonl(DATA / 'scenes.jsonl')}
    metrics = {m['episode_id']:m for m in read_csv(EVAL / 'episode_metrics.csv')}
    index = json.loads((EVAL / 'cluster_index.json').read_text())['targets']
    assert len(pairs) == 100 and len(metrics) == 300 and len({p['pair_id'] for p in pairs}) == 100
    for directory in ('gallery', 'selected_examples', 'structural_diagnostics'):
        (OUT / directory).mkdir(parents=True, exist_ok=True)
    episode_rows, pair_rows, cached = [], [], {}
    for p in pairs:
        pid=p['pair_id']; target=scenes[p['target_scene_id']]; reference=scenes[p['reference_scene_id']]
        ref_rgb=image(DATA / reference['image_path'], 'RGB'); target_rgb=image(DATA / target['image_path'], 'RGB')
        instance=image(DATA / target['instance_path']); ref_instance=image(DATA / reference['instance_path'])
        refmask=ref_instance == p['reference_object_id']
        assert np.array_equal(refmask, mask(RESULT / 'reference_masks' / f'{pid}.png'))
        ids = [o['object_id'] for o in target['objects']]
        assert set(np.unique(instance)) == set(ids) | {0}
        entry=index[p['target_scene_id']]; partpath=EVAL / entry['map']; assert sha(partpath)==entry['map_sha256']
        labels=np.load(partpath, allow_pickle=False); assert labels.shape == instance.shape
        result={'pair':p, 'ref':ref_rgb, 'refmask':refmask, 'target':target_rgb, 'labels':labels, 'episodes':{}}
        for cond in CONDITIONS:
            ep=episodes[p['episodes'][cond]]; row=metrics[ep['episode_id']]
            assert ep['pair_id']==pid and ep['condition']==cond and set(ep['candidate_object_ids'])==set(ids)
            truth=mask(DATA / ep['ground_truth_mask_path']); positives=ep['positive_object_ids']
            assert np.array_equal(truth, np.isin(instance, positives))
            refobj=next(o for o in reference['objects'] if o['object_id']==p['reference_object_id'])
            assert set(positives)=={o['object_id'] for o in target['objects'] if o[cond]==refobj[cond]}
            rr={'pair_id':pid, 'episode_id':ep['episode_id'], 'condition':cond, 'oracle_iou':float(row['oracle_iou'])}
            mixing_nonmatching = mixing_background = 0
            for cluster_id in np.unique(labels):
                region = labels == cluster_id
                if (region & truth).any():
                    mixing_nonmatching += int((region & np.isin(instance, [i for i in ids if i not in positives])).any())
                    mixing_background += int((region & (instance == 0)).any())
            rr['regions_mixing_positive_and_nonmatching'] = mixing_nonmatching
            rr['regions_mixing_positive_and_background'] = mixing_background
            masks={'gt':truth, 'oracle':oracle(labels, truth, row['oracle_iou'])}
            for method in METHODS:
                pred=mask(EVAL / 'predictions' / method / f"{ep['episode_id']}.png"); masks[method]=pred
                stats=describe(pred, truth, instance, positives, ids)
                iou=stats['tp']/(stats['tp']+stats['fp']+stats['fn'])
                assert abs(iou-float(row[method+'_iou']))<1e-12
                rr.update({method+'_'+k:v for k,v in stats.items()})
                rr[method+'_iou']=iou; rr[method+'_pixel_ap']=float(row[method+'_pixel_ap'])
            result['episodes'][cond]={'masks':masks, 'row':rr, 'positives':positives}
            episode_rows.append(rr)
        cached[pid]=result
        rows=[result['episodes'][c]['row'] for c in CONDITIONS]; pr={'pair_id':pid}
        for method in METHODS:
            for key in ('precision','recall','iou','pixel_ap','fp_gt','nonmatching_gt','background_gt','nonmatching_pred','background_pred','matching_coverage_mean','matching_coverage_min','nonmatching_coverage_mean','nonmatching_coverage_max','matching_coverage_ge50','nonmatching_coverage_ge50'):
                vals=[r[method+'_'+key] for r in rows]
                # Undefined precision/contamination propagates into pair statistics.
                pr[method+'_mean_'+key]=None if any(v is None for v in vals) else float(np.mean(vals))
                if key in ('precision','recall'):
                    pr[method+'_min_'+key]=None if any(v is None for v in vals) else min(vals)
                if key in ('fp_gt','nonmatching_gt','nonmatching_pred'):
                    pr[method+'_max_'+key]=None if any(v is None for v in vals) else max(vals)
        pr['mean_oracle_iou']=float(np.mean([r['oracle_iou'] for r in rows]))
        pr['mean_iou_improvement']=pr['clay_mean_iou']-pr['cosine_mean_iou']
        pr['mean_oracle_gap']=pr['mean_oracle_iou']-pr['clay_mean_iou']
        pair_rows.append(pr)
    save_csv(OUT/'episode_diagnostics.csv', episode_rows); save_csv(OUT/'pair_diagnostics.csv', pair_rows)
    selections={}; counts={}; rules={}
    for name,precision,recall in [('original',.85,.5),('fallback 1',.75,.5),('fallback 2',.75,.4)]:
        eligible=[r for r in pair_rows if r['clay_min_precision'] is not None and r['clay_min_precision']>=precision and r['clay_min_recall']>=recall and r['mean_iou_improvement']>0]
        counts['A '+name]=len(eligible)
        if eligible:
            selections['A']=sorted(eligible,key=lambda r:(-r['clay_mean_iou'],-r['clay_mean_matching_coverage_mean'],r['clay_mean_nonmatching_pred'],r['pair_id']))[0]; rules['A']=f'{name}: all precision ≥ {precision}, recall ≥ {recall}, positive mean improvement; highest mean CLAY IoU, tie-break mean matching coverage, lower nonmatching/predicted, ID'; break
    if 'A' not in selections:
        eligible=[r for r in pair_rows if r['clay_min_precision'] is not None and r['clay_min_recall']>=.25 and r['mean_iou_improvement']>0]
        counts['A fallback 3']=len(eligible); rules['A']='fallback 3: nonempty, positive mean improvement, recall ≥ 0.25, highest minimum precision, then ID'
        if eligible: selections['A']=sorted(eligible,key=lambda r:(-r['clay_min_precision'],r['pair_id']))[0]
    selections['B']=sorted(pair_rows,key=lambda r:(-r['mean_iou_improvement'],r['pair_id']))[0]; counts['B']=len(pair_rows); rules['B']='largest mean CLAY-minus-cosine IoU'
    median=float(np.median([r['clay_mean_iou'] for r in pair_rows])); selections['C']=sorted(pair_rows,key=lambda r:(abs(r['clay_mean_iou']-median),r['pair_id']))[0]; counts['C']=len(pair_rows); rules['C']=f'closest mean CLAY IoU to median {median:.17g}'
    eligible=[r for r in pair_rows if r['clay_min_precision'] is not None and r['clay_min_precision']>=.8 and r['clay_min_recall']>=.25 and r['clay_mean_recall']<.7]
    counts['D']=len(eligible); rules['D']='nonempty, all precision ≥ 0.80, all recall ≥ 0.25, mean recall < 0.70; lowest mean nonmatching/predicted, then highest minimum precision, highest mean recall, ID'
    if eligible: selections['D']=sorted(eligible,key=lambda r:(r['clay_mean_nonmatching_pred'],-r['clay_min_precision'],-r['clay_mean_recall'],r['pair_id']))[0]
    selections['E']=sorted(pair_rows,key=lambda r:(r['mean_oracle_iou'],r['pair_id']))[0]; counts['E']=len(pair_rows); rules['E']='lowest mean oracle cluster-union IoU'
    eligible=[r for r in pair_rows if r['clay_min_precision'] is not None and r['clay_mean_recall']>=.25]
    counts['F']=len(eligible); rules['F']='nonempty for all conditions and mean recall ≥ 0.25; highest mean nonmatching/GT, then largest oracle-minus-CLAY gap, ID'
    if eligible: selections['F']=sorted(eligible,key=lambda r:(-r['clay_mean_nonmatching_gt'],-r['mean_oracle_gap'],r['pair_id']))[0]
    print('Selection:', {k:v['pair_id'] for k,v in selections.items()}, 'counts:', counts, flush=True)
    render_all(pairs,cached,selections)
    write_summary(selections, counts, rules, cached, scenes)
    zip_path=RESULT/'step04_qualitative_report.zip'
    with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUT.rglob('*')):
            if path.is_file(): z.write(path,path.relative_to(RESULT))
    print('Saved',OUT,'and',zip_path,flush=True)


def center(draw, x, y, text, f, fill='black'):
    draw.text((x, y), text, font=f, fill=fill, anchor='mt')


def render_all(pairs, cached, selections):
    # Gallery panels are original-resolution RGB; text and mask edges remain crisp on zoom.
    w,h=320,240; gap=12; header=65; rowheight=h+45
    for start in range(0,len(pairs),10):
        page=Image.new('RGB',(12*(w+gap)+gap,header+10*rowheight),'white'); d=ImageDraw.Draw(page)
        names=['Reference','Target','DINOv3 regions']+['Ground truth','Cosine','CLAY']*3
        for i,name in enumerate(names): center(d,gap+i*(w+gap)+w//2,32,name,font(19))
        for j,c in enumerate(CONDITIONS): center(d,gap+(3+j*3)*(w+gap)+(3*w+2*gap)//2,5,c.title(),font(22))
        for j,p in enumerate(pairs[start:start+10]):
            q=cached[p['pair_id']]; y=header+j*rowheight
            panels=[outlined(q['ref'],q['refmask']),Image.fromarray(q['target']),Image.fromarray(PALETTE[q['labels']])]
            for c in CONDITIONS:
                for method in ('gt','cosine','clay'):
                    panels.append(outlined(q['target'],q['episodes'][c]['masks'][method]))
            for i,im in enumerate(panels):
                x=gap+i*(w+gap); page.paste(im,(x,y))
                if i>=3 and (i-3)%3 in (1,2):
                    c=CONDITIONS[(i-3)//3]; method=('cosine','clay')[(i-3)%3-1]; r=q['episodes'][c]['row']
                    center(d,x+w//2,y+h+3,'IoU '+fmt(r[method+'_iou']),font(18))
            d.text((gap,y+h+3),p['pair_id'],font=font(19),fill='black')
        path=OUT/'gallery'/f'gallery_{start:03d}_{start+9:03d}.png'; page.save(path,optimize=True)
        print('Saved',path.name,flush=True)
    # One publication figure per unique pair; filenames encode all categories sharing it.
    unique=defaultdict(list)
    for category,row in selections.items(): unique[row['pair_id']].append(category)
    for pid,categories in unique.items():
        name='_'.join(categories)+'_'+pid
        q=cached[pid]; publication(q,OUT/'selected_examples'/name)
    diagnostic=defaultdict(list)
    for category in ('D','E','F'):
        if category in selections: diagnostic[selections[category]['pair_id']].append(category)
    for pid,categories in diagnostic.items(): structural(cached[pid],OUT/'structural_diagnostics'/('_'.join(categories)+'_'+pid))


def export(im, path):
    im.save(path.with_suffix('.png'),dpi=(300,300),optimize=True)
    im.save(path.with_suffix('.pdf'),resolution=300.0)


def publication(q,path):
    scale=2; w,h=640,480; left=320; gap=28; row_h=h+83; top=100
    canvas=Image.new('RGB',(left+3*w+4*gap,top+4*row_h+30),'white'); d=ImageDraw.Draw(canvas)
    x1=left+(w+gap)//2; x2=x1+w+gap
    center(d,x1+w//2,25,'Reference object',font(32)); center(d,x2+w//2,25,'Target image',font(32))
    canvas.paste(outlined(q['ref'],q['refmask'],scale),(x1,top)); canvas.paste(Image.fromarray(q['target']).resize((w,h),Image.Resampling.NEAREST),(x2,top))
    y=top+row_h
    for i,title in enumerate(('Ground truth','Unconditional cosine','CLAY')): center(d,left+i*(w+gap)+w//2,y-32,title,font(29))
    for j,c in enumerate(CONDITIONS):
        y=top+(j+1)*row_h+15
        d.multiline_text((20,y+h//2-36),f'Same {c}\nas reference',font=font(28),fill='black',spacing=8)
        for i,method in enumerate(('gt','cosine','clay')):
            x=left+i*(w+gap); episode=q['episodes'][c]; canvas.paste(outlined(q['target'],episode['masks'][method],scale),(x,y))
            if method!='gt': center(d,x+w//2,y+h+4,'IoU '+fmt(episode['row'][method+'_iou']),font(25))
    export(canvas,path)


def structural(q,path):
    w,h=480,360; scale=1; gap=20; left=240; row_h=h+70; top=85
    canvas=Image.new('RGB',(left+4*w+5*gap,top+4*row_h+35),'white'); d=ImageDraw.Draw(canvas)
    visuals=[outlined(q['ref'],q['refmask']),Image.fromarray(q['target']),Image.fromarray(PALETTE[q['labels']])]
    for i,(name,im) in enumerate(zip(('Reference object','Target image','DINOv3 regions'),visuals)):
        x=left+i*(w+gap); center(d,x+w//2,20,name,font(26)); canvas.paste(im.resize((w,h),Image.Resampling.NEAREST),(x,top))
    y=top+row_h
    for i,title in enumerate(('Ground truth','Cosine','CLAY','Oracle (GT diagnostic)')): center(d,left+i*(w+gap)+w//2,y-25,title,font(22))
    for j,c in enumerate(CONDITIONS):
        y=top+(j+1)*row_h+10; d.text((20,y+h//2),c.title(),font=font(27),fill='black')
        ep=q['episodes'][c]
        for i,method in enumerate(('gt','cosine','clay','oracle')):
            x=left+i*(w+gap); im=outlined(q['target'],ep['masks'][method],scale).resize((w,h),Image.Resampling.NEAREST); canvas.paste(im,(x,y))
            if method!='gt': center(d,x+w//2,y+h+3,'IoU '+fmt(ep['row']['oracle_iou' if method=='oracle' else method+'_iou']),font(22))
    export(canvas,path)


def write_summary(selections, counts, rules, cached, scenes):
    names={'A':'Clean instruction-dependent segmentation','B':'Largest conditional improvement','C':'Typical conditional performance','D':'Correct correspondence but incomplete segmentation','E':'Structural partition limitation','F':'False-positive correspondence failure'}
    cats=defaultdict(list)
    for k,r in selections.items(): cats[r['pair_id']].append(k)
    lines=['# Step 04 qualitative examples and retrospective diagnostics','',
           'This report uses the 100 saved evaluation pairs and their original predictions, masks, partitions and pixel AP values. Selection is retrospective and does not change the experimental protocol, prediction masks, thresholds or results. The gallery shows every pair once in identifier order. The region partition uses categorical colors; all object and segmentation boundaries use the same white pixel-grid contour with a dark outline on the original RGB images.','',
           'IoU alone does not distinguish omission of matching objects from selection of nonmatching objects or background. For each episode, precision = TP/(TP+FP), recall = TP/(TP+FN), FP/GT = FP/(TP+FN); nonmatching and background contamination are reported both relative to predicted area and to ground-truth area. Coverage is the fraction of each visible instance selected; the 50% coverage indicator is descriptive. Empty-prediction precision and predicted-area ratios are undefined; these propagate to pair means and cannot meet precision eligibility. Pair means average the three conditions, not pooled pixels. Exact object coverage and all components are in the CSV files.','',
           'Instance masks cover visible objects, are disjoint by construction, and ground truth equals the union of positive instance IDs. Every episode was checked to satisfy nonmatching-object FP + background FP = total FP. Oracle masks use ground-truth information only for diagnostics: they are the exact maximizing union of saved clusters, reconstructed with the original stable-sort procedure and checked against the saved oracle IoUs. They are not model predictions.','',
           'A originally requires nonempty predictions, precision ≥ 0.85 and recall ≥ 0.50 in every condition and positive mean improvement. If none qualify, fallback 1 lowers precision to 0.75, fallback 2 also lowers recall to 0.40, and fallback 3 requires nonempty predictions, positive improvement and minimum recall 0.25, then maximizes minimum precision. No clean example is selected if all four rules fail. The applied rule and counts appear below.','',
           'Selection ties use the lowest pair identifier after the documented tie-breaks. The nonmatching contamination used in A and D tie-breaks is nonmatching pixels divided by predicted foreground. All thresholds below are retrospective display criteria, not tuning settings.','',
           'Eligibility counts: '+', '.join(f'{k}: {v}' for k,v in counts.items())+'.','',
           '## Comparison','',
           '| Category | Pair | CLAY IoU | Cosine IoU | Δ IoU | CLAY precision | CLAY recall | Nonmatching/GT | Background/GT | Oracle IoU | Oracle − CLAY |',
           '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k in names:
        if k not in selections:
            lines.append(f'| {k} | No eligible pair | — | — | — | — | — | — | — | — | — |'); continue
        r=selections[k]; lines.append('| '+ ' | '.join([k,r['pair_id']]+[fmt(r[x]) for x in ('clay_mean_iou','cosine_mean_iou','mean_iou_improvement','clay_mean_precision','clay_mean_recall','clay_mean_nonmatching_gt','clay_mean_background_gt','mean_oracle_iou','mean_oracle_gap')])+' |')
    for k,name in names.items():
        eligible_count = next((v for key,v in reversed(list(counts.items())) if key.startswith('A ')), 0) if k == 'A' else counts.get(k, 0)
        lines += ['',f'## {k} — {name}','',f"Selection: {rules.get(k,'No selection')}. Eligible pairs under the applied rule: {eligible_count}."]
        if k not in selections: lines += ['', 'No eligible pair was identified.']; continue
        r=selections[k]; pid=r['pair_id']; q=cached[pid]; p=q['pair']; ref=next(o for o in scenes[p['reference_scene_id']]['objects'] if o['object_id']==p['reference_object_id'])
        pub='_'.join(cats[pid])+'_'+pid
        lines += ['',f"Pair **{pid}**; reference object ID {p['reference_object_id']}; attribute codes: color {ref['color']}, shape {ref['shape']}, material {ref['material']}. The dataset files provide integer codes; an authoritative code-to-name mapping was not present in the saved artifacts, so names are not asserted here.",f"Publication figures: `selected_examples/{pub}.png`, `selected_examples/{pub}.pdf`. Categories sharing this pair: {', '.join(cats[pid])}."]
        diagnostic=[x for x in ('D','E','F') if x in selections and selections[x]['pair_id']==pid]
        if diagnostic:
            diag='_'.join(diagnostic)+'_'+pid; lines += [f'Structural figures: `structural_diagnostics/{diag}.png`, `structural_diagnostics/{diag}.pdf`.']
        lines += ['', '| Condition | Cos AP | Cos IoU | CLAY AP | CLAY IoU | Cos precision | CLAY precision | Cos recall | CLAY recall | Cos FP/GT | CLAY FP/GT | Cos nonmatch/GT | CLAY nonmatch/GT | Cos background/GT | CLAY background/GT | Cos match coverage | CLAY match coverage | Oracle IoU |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        cols=('cosine_pixel_ap','cosine_iou','clay_pixel_ap','clay_iou','cosine_precision','clay_precision','cosine_recall','clay_recall','cosine_fp_gt','clay_fp_gt','cosine_nonmatching_gt','clay_nonmatching_gt','cosine_background_gt','clay_background_gt','cosine_matching_coverage_mean','clay_matching_coverage_mean','oracle_iou')
        for cond in CONDITIONS:
            er=q['episodes'][cond]['row']; lines.append('| '+cond+' | '+' | '.join(fmt(er[x],6) for x in cols)+' |')
        lines += ['', 'Object IDs below use ≥50% visible-object coverage as a descriptive indicator (not a benchmark).']
        for cond in CONDITIONS:
            ep=q['episodes'][cond]; er=ep['row']; coverage=json.loads(er['clay_object_coverage']); positive=set(ep['positives'])
            covered=[int(i) for i,v in coverage.items() if int(i) in positive and v>=.5]
            missed=[int(i) for i,v in coverage.items() if int(i) in positive and v<.5]
            wrong=[int(i) for i,v in coverage.items() if int(i) not in positive and v>=.5]
            lines.append(f"- {cond}: matching IDs {sorted(positive)}; CLAY ≥50% coverage {covered}, below 50% {missed}; nonmatching IDs with ≥50% coverage {wrong}. Regions mixing positive pixels with nonmatching pixels: {er['regions_mixing_positive_and_nonmatching']}; with background: {er['regions_mixing_positive_and_background']}.")
        lines += ['', 'Pair-level means (six decimal places): '+ '; '.join(f'{key}={fmt(value,6)}' for key,value in r.items() if key!='pair_id')+'.', '',
                  f"Observed: mean CLAY recall {fmt(r['clay_mean_recall'])}, matching-object coverage {fmt(r['clay_mean_matching_coverage_mean'])}, nonmatching-object FP/GT {fmt(r['clay_mean_nonmatching_gt'])}, background FP/GT {fmt(r['clay_mean_background_gt'])}; mean oracle IoU {fmt(r['mean_oracle_iou'])} versus CLAY {fmt(r['clay_mean_iou'])}. Mean CLAY minus cosine IoU is {fmt(r['mean_iou_improvement'])}. Per-condition coverage and object-level values in the CSV identify missed and incorrectly selected objects. The gap to oracle does not isolate region ranking from threshold calibration; incomplete coverage is not assigned to partition quality without further evidence."]
    lines += ['', '## Interpretation and limitations','',
              ('Example A is the principal candidate for the note under the explicitly stated fallback rule; it must not be described as satisfying the original clean-success rule unless it actually does.' if 'A' in selections else 'No clean-success candidate met the stated A rules; no success example is recommended as meeting them.'),
              'Examples with different positive object IDs across conditions illustrate the ambiguity of an unconditioned visual demonstration and instruction-dependent segmentation. B illustrates the largest conditional IoU benefit, C provides median-performance context, E illustrates the weakest fixed-partition oracle, and F illustrates incorrect-object selection. D, if eligible, illustrates high-precision but incomplete coverage. These are deliberately selected examples, not random or representative samples.','',
              'The oracle ceiling describes the best union under the fixed partition; it does not by itself establish the cause of the gap to CLAY. A low ceiling can arise when regions mix matching foreground with background or nonmatching objects; a high ceiling does not separate correspondence, scoring and acceptance-threshold effects.','']
    (OUT/'qualitative_examples_summary.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    main()
